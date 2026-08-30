#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate V15 balanced Simple/Complex resume script from:
  train_heart_sci_level_v14_simple_recall_resume.py

Run on the server inside:
  /home/guozhong/mydirectory/USFM-master

Output:
  train_heart_sci_level_v15_balanced_sc_resume.py

V15 intent:
  - keep V14 resume/checkpoint/hard-case machinery
  - undo Simple-only overcorrection
  - select ensemble models with Simple and Complex dual constraints
  - force ConvNeXt-B into the primary ensemble by default
  - narrow Simple bias search so calibration cannot collapse Complex recall
"""

from __future__ import annotations

from pathlib import Path


SRC = Path("train_heart_sci_level_v14_simple_recall_resume.py")
DST = Path("train_heart_sci_level_v15_balanced_sc_resume.py")


def replace_once(text: str, old: str, new: str) -> str:
    if old not in text:
        raise RuntimeError(f"Pattern not found:\n{old[:1000]}")
    return text.replace(old, new, 1)


def insert_before(text: str, marker: str, block: str) -> str:
    if marker not in text:
        raise RuntimeError(f"Marker not found: {marker}")
    return text.replace(marker, block + "\n\n" + marker, 1)


def main() -> None:
    if not SRC.exists():
        raise FileNotFoundError(f"Cannot find source script: {SRC}")

    text = SRC.read_text(encoding="utf-8")

    text = text.replace("V14 simple-recall resume protocol", "V15 balanced Simple-Complex resume protocol")
    text = text.replace("V14-SIMPLE-RECALL-RESUME", "V15-BALANCED-SC-RESUME")
    text = text.replace("v14_simple_recall", "v15_balanced_sc")
    text = text.replace("heart_3class_v14_simple_recall_", "heart_3class_v15_balanced_sc_")
    text = text.replace("train_log_3class_v14_simple_recall_", "train_log_3class_v15_balanced_sc_")

    replacements = {
        'parser.add_argument("--class_weights", type=str, default="1.0,1.75,1.25")':
            'parser.add_argument("--class_weights", type=str, default="1.0,1.50,1.40")',
        'parser.add_argument("--focal_gamma", type=float, default=1.4)':
            'parser.add_argument("--focal_gamma", type=float, default=1.3)',
        'parser.add_argument("--simple_metric_beta", type=float, default=1.5,':
            'parser.add_argument("--simple_metric_beta", type=float, default=1.0,',
        'parser.add_argument("--simple_min_recall", type=float, default=0.68,':
            'parser.add_argument("--simple_min_recall", type=float, default=0.70,',
        'parser.add_argument("--top_k_models", type=int, default=3,':
            'parser.add_argument("--top_k_models", type=int, default=4,',
        'parser.add_argument("--ensemble_temperature", type=float, default=0.08,':
            'parser.add_argument("--ensemble_temperature", type=float, default=0.12,',
        'parser.add_argument("--simple_bias_grid", type=str, default="-0.05,0.0,0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40",':
            'parser.add_argument("--simple_bias_grid", type=str, default="-0.05,-0.025,0.0,0.025,0.05",',
    }
    for old, new in replacements.items():
        text = replace_once(text, old, new)

    extra_args = '''
    parser.add_argument("--complex_min_recall", type=float, default=0.78,
                        help="Target Complex recall used by balanced model selection/calibration.")
    parser.add_argument("--force_convnext", action="store_true", default=True,
                        help="Force ConvNeXt-Base into the final ensemble when available.")
    parser.add_argument("--convnext_min_weight", type=float, default=0.35,
                        help="Minimum final ensemble weight assigned to ConvNeXt-Base when forced.")
    parser.add_argument("--balanced_select_alpha", type=float, default=0.08,
                        help="Small reward for Simple and Complex recall in model selection.")
    parser.add_argument("--simple_penalty", type=float, default=0.60,
                        help="Penalty strength when validation Simple recall is below target.")
    parser.add_argument("--complex_penalty", type=float, default=0.85,
                        help="Penalty strength when validation Complex recall is below target.")
'''
    text = insert_before(text, "    parser.add_argument(\"--resume_dir\"", extra_args)

    config_insert = '''
        "complex_min_recall": args.complex_min_recall,
        "force_convnext": bool(args.force_convnext),
        "convnext_min_weight": args.convnext_min_weight,
        "balanced_select_alpha": args.balanced_select_alpha,
        "simple_penalty": args.simple_penalty,
        "complex_penalty": args.complex_penalty,
'''
    text = insert_before(text, '        "resume_dir": args.resume_dir,', config_insert.rstrip())

    old_score_fn = '''def simple_recall_priority_score(metrics, beta=1.5, min_simple_recall=0.68):
    """Validation score for checkpoint/model selection.

    The term keeps macro-F1 as the anchor but rewards Simple recall because the
    V13 bottleneck was Simple CHD sensitivity. A small penalty discourages runs
    that obtain higher macro-F1 while leaving Simple recall clinically weak.
    """
    macro_f1 = float(metrics.get("f1", 0.0))
    recalls = metrics.get("per_class_recall", [0.0, 0.0, 0.0])
    simple_recall = float(recalls[1])
    complex_recall = float(recalls[2])
    penalty = max(0.0, float(min_simple_recall) - simple_recall)
    return macro_f1 + 0.20 * beta * simple_recall + 0.05 * complex_recall - 0.30 * penalty'''
    new_score_fn = '''def simple_recall_priority_score(metrics, beta=1.0, min_simple_recall=0.70,
                                 min_complex_recall=0.78, alpha=0.08,
                                 simple_penalty=0.60, complex_penalty=0.85):
    """Balanced validation score for checkpoint/model selection.

    V14 proved that Simple recall can be raised, but Complex recall collapsed.
    V15 therefore treats Simple and Complex as dual constraints instead of
    optimizing Simple alone.
    """
    macro_f1 = float(metrics.get("f1", 0.0))
    recalls = metrics.get("per_class_recall", [0.0, 0.0, 0.0])
    simple_recall = float(recalls[1])
    complex_recall = float(recalls[2])
    simple_gap = max(0.0, float(min_simple_recall) - simple_recall)
    complex_gap = max(0.0, float(min_complex_recall) - complex_recall)
    return (
        macro_f1
        + float(alpha) * simple_recall
        + float(alpha) * complex_recall
        - float(simple_penalty) * simple_gap
        - float(complex_penalty) * complex_gap
    )'''
    text = replace_once(text, old_score_fn, new_score_fn)

    old_val_score_call = '''        val_score = simple_recall_priority_score(
            val_m,
            beta=config.get("simple_metric_beta", 1.5),
            min_simple_recall=config.get("simple_min_recall", 0.68),
        )'''
    new_val_score_call = '''        val_score = simple_recall_priority_score(
            val_m,
            beta=config.get("simple_metric_beta", 1.0),
            min_simple_recall=config.get("simple_min_recall", 0.70),
            min_complex_recall=config.get("complex_min_recall", 0.78),
            alpha=config.get("balanced_select_alpha", 0.08),
            simple_penalty=config.get("simple_penalty", 0.60),
            complex_penalty=config.get("complex_penalty", 0.85),
        )'''
    text = replace_once(text, old_val_score_call, new_val_score_call)

    old_bias_fn = '''def search_simple_bias_on_validation(labels, probs, patient_ids, bias_grid, min_simple_recall=0.68, log_fn=print):
    """Choose Simple bias using validation set only."""
    best = None
    rows = []
    for bias in bias_grid:
        biased = apply_simple_bias_to_probs(probs, bias)
        m = compute_patient_metrics_from_probs(labels, biased, patient_ids)
        simple_recall = float(m["per_class_recall"][1])
        complex_recall = float(m["per_class_recall"][2])
        macro_f1 = float(m["f1"])
        # Clinical preference: reach Simple recall target first, then maximize F1.
        target_gap = max(0.0, float(min_simple_recall) - simple_recall)
        score = macro_f1 - 0.40 * target_gap + 0.05 * complex_recall
        rows.append((score, bias, macro_f1, simple_recall, complex_recall, m))
        log_fn(f"    Simple bias={bias:+.2f}: PatF1={macro_f1:.4f}, S_recall={simple_recall:.3f}, C_recall={complex_recall:.3f}, score={score:.4f}")
        if best is None or score > best[0]:
            best = rows[-1]
    return best'''
    new_bias_fn = '''def search_simple_bias_on_validation(labels, probs, patient_ids, bias_grid,
                                     min_simple_recall=0.70, min_complex_recall=0.78,
                                     log_fn=print):
    """Choose a conservative Simple bias using validation set only."""
    best = None
    rows = []
    for bias in bias_grid:
        biased = apply_simple_bias_to_probs(probs, bias)
        m = compute_patient_metrics_from_probs(labels, biased, patient_ids)
        simple_recall = float(m["per_class_recall"][1])
        complex_recall = float(m["per_class_recall"][2])
        macro_f1 = float(m["f1"])
        simple_gap = max(0.0, float(min_simple_recall) - simple_recall)
        complex_gap = max(0.0, float(min_complex_recall) - complex_recall)
        score = macro_f1 - 0.45 * simple_gap - 0.75 * complex_gap
        rows.append((score, bias, macro_f1, simple_recall, complex_recall, m))
        log_fn(f"    Simple bias={bias:+.3f}: PatF1={macro_f1:.4f}, S_recall={simple_recall:.3f}, C_recall={complex_recall:.3f}, score={score:.4f}")
        if best is None or score > best[0]:
            best = rows[-1]
    return best'''
    text = replace_once(text, old_bias_fn, new_bias_fn)

    old_ensemble_fn = '''def validation_weighted_topk_ensemble(all_val_probs, val_labels, val_pids, top_k=3, temperature=0.08,
                                      min_simple_recall=0.68, log_fn=print):
    scores = []
    for i, probs in enumerate(all_val_probs):
        m = compute_patient_metrics_from_probs(val_labels, probs, val_pids)
        score = simple_recall_priority_score(m, beta=1.5, min_simple_recall=min_simple_recall)
        scores.append(score)
        log_fn(f"    Val模型{i+1}: PatF1={m['f1']:.4f}, S={m['per_class_recall'][1]:.3f}, C={m['per_class_recall'][2]:.3f}, score={score:.4f}")

    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(scores)[::-1]
    k = max(1, min(int(top_k), len(order)))
    selected = order[:k]
    selected_scores = scores[selected]
    temp = max(float(temperature), 1e-6)
    raw = np.exp((selected_scores - selected_scores.max()) / temp)
    selected_weights = raw / raw.sum()
    full_weights = np.zeros(len(scores), dtype=np.float64)
    full_weights[selected] = selected_weights
    log_fn(f"    选择Top-{k}模型: " + ", ".join([f'#{idx+1}(w={full_weights[idx]:.3f})' for idx in selected]))
    return full_weights.tolist(), selected.tolist(), scores.tolist()'''
    new_ensemble_fn = '''def validation_weighted_topk_ensemble(all_val_probs, val_labels, val_pids, top_k=4, temperature=0.12,
                                      min_simple_recall=0.70, min_complex_recall=0.78,
                                      model_names=None, force_convnext=True, convnext_min_weight=0.35,
                                      alpha=0.08, simple_penalty=0.60, complex_penalty=0.85,
                                      log_fn=print):
    scores = []
    metrics_list = []
    for i, probs in enumerate(all_val_probs):
        m = compute_patient_metrics_from_probs(val_labels, probs, val_pids)
        score = simple_recall_priority_score(
            m,
            min_simple_recall=min_simple_recall,
            min_complex_recall=min_complex_recall,
            alpha=alpha,
            simple_penalty=simple_penalty,
            complex_penalty=complex_penalty,
        )
        scores.append(score)
        metrics_list.append(m)
        name = model_names[i] if model_names is not None and i < len(model_names) else f"模型{i+1}"
        log_fn(f"    Val模型{i+1}({name}): PatF1={m['f1']:.4f}, S={m['per_class_recall'][1]:.3f}, C={m['per_class_recall'][2]:.3f}, score={score:.4f}")

    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(scores)[::-1].tolist()
    k = max(1, min(int(top_k), len(order)))
    selected = order[:k]

    conv_idx = None
    if model_names is not None:
        for i, name in enumerate(model_names):
            if "convnext" in str(name).lower():
                conv_idx = i
                break
    if force_convnext and conv_idx is not None and conv_idx not in selected:
        selected = selected[: max(0, k - 1)] + [conv_idx]
        # Keep selected order deterministic and score-aware.
        selected = sorted(set(selected), key=lambda idx: scores[idx], reverse=True)

    selected_scores = scores[selected]
    temp = max(float(temperature), 1e-6)
    raw = np.exp((selected_scores - selected_scores.max()) / temp)
    selected_weights = raw / raw.sum()
    full_weights = np.zeros(len(scores), dtype=np.float64)
    for idx, w in zip(selected, selected_weights):
        full_weights[idx] = w

    if force_convnext and conv_idx is not None and conv_idx in selected:
        min_w = float(convnext_min_weight)
        if full_weights[conv_idx] < min_w and len(selected) > 1:
            remaining = 1.0 - min_w
            other_sum = full_weights.sum() - full_weights[conv_idx]
            for idx in selected:
                if idx == conv_idx:
                    full_weights[idx] = min_w
                else:
                    full_weights[idx] = full_weights[idx] / max(other_sum, 1e-12) * remaining

    log_fn(f"    选择Top-{len(selected)}模型: " + ", ".join([f'#{idx+1}(w={full_weights[idx]:.3f})' for idx in selected]))
    return full_weights.tolist(), selected, scores.tolist()'''
    text = replace_once(text, old_ensemble_fn, new_ensemble_fn)

    old_call = '''    model_weights, selected_models, val_model_scores = validation_weighted_topk_ensemble(
        val_model_probs, v_labels, v_pids,
        top_k=config["top_k_models"],
        temperature=config["ensemble_temperature"],
        min_simple_recall=config["simple_min_recall"],
        log_fn=log_print,
    )'''
    new_call = '''    model_weights, selected_models, val_model_scores = validation_weighted_topk_ensemble(
        val_model_probs, v_labels, v_pids,
        top_k=config["top_k_models"],
        temperature=config["ensemble_temperature"],
        min_simple_recall=config["simple_min_recall"],
        min_complex_recall=config["complex_min_recall"],
        model_names=all_model_names,
        force_convnext=config["force_convnext"],
        convnext_min_weight=config["convnext_min_weight"],
        alpha=config["balanced_select_alpha"],
        simple_penalty=config["simple_penalty"],
        complex_penalty=config["complex_penalty"],
        log_fn=log_print,
    )'''
    text = replace_once(text, old_call, new_call)

    old_bias_call = '''    best_bias = search_simple_bias_on_validation(
        v_labels, v_weighted_probs, v_pids,
        bias_grid=config["simple_bias_grid"],
        min_simple_recall=config["simple_min_recall"],
        log_fn=log_print,
    )'''
    new_bias_call = '''    best_bias = search_simple_bias_on_validation(
        v_labels, v_weighted_probs, v_pids,
        bias_grid=config["simple_bias_grid"],
        min_simple_recall=config["simple_min_recall"],
        min_complex_recall=config["complex_min_recall"],
        log_fn=log_print,
    )'''
    text = replace_once(text, old_bias_call, new_bias_call)

    text = text.replace("V14 Top-K加权集成", "V15 Balanced Top-K加权集成")
    text = text.replace("V14 验证集选择 Top-K 加权集成", "V15 验证集选择 Balanced Top-K 加权集成")
    text = text.replace("V14 primary: validation-weighted Top-K ensemble + validation-only Simple calibration",
                        "V15 primary: balanced validation-weighted Top-K ensemble + conservative Simple calibration")
    text = text.replace("V14-SIMPLE-RECALL", "V15-BALANCED-SC")
    text = text.replace("frame_level_v14", "frame_level_v15")
    text = text.replace("patient_level_v14", "patient_level_v15")

    text = text.replace(
        '"simple_bias": float(simple_bias),',
        '"simple_bias": float(simple_bias),\n        "complex_min_recall": float(config["complex_min_recall"]),\n        "force_convnext": bool(config["force_convnext"]),\n        "convnext_min_weight": float(config["convnext_min_weight"]),',
        1,
    )

    DST.write_text(text, encoding="utf-8")
    print(f"Generated: {DST}")
    print(f"Check: python3 -m py_compile {DST}")


if __name__ == "__main__":
    main()
