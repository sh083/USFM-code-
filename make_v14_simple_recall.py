#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate train_heart_sci_level_v14_simple_recall.py from the V13 clean script.

Run on the server inside:
  /home/guozhong/mydirectory/USFM-master

Command:
  python3 make_v14_simple_recall.py

This generator keeps the original patient-level split/evaluation code and applies
targeted Simple-CHD recall improvements:
  1) stronger Simple-sensitive focal-loss defaults
  2) Simple-aware validation checkpoint selection for newly trained EffNetV2-S
  3) Top-K validation-weighted ensemble instead of weak-model equal weighting
  4) validation-only patient-level Simple bias calibration
  5) CSV export for frame/patient hard cases
"""

from __future__ import annotations

from pathlib import Path


SRC = Path("train_heart_sci_level 1.py 13")
DST = Path("train_heart_sci_level_v14_simple_recall.py")


def replace_once(text: str, old: str, new: str) -> str:
    if old not in text:
        raise RuntimeError(f"Pattern not found:\n{old[:500]}")
    return text.replace(old, new, 1)


def insert_before(text: str, marker: str, block: str) -> str:
    if marker not in text:
        raise RuntimeError(f"Marker not found: {marker}")
    return text.replace(marker, block + "\n\n" + marker, 1)


def main() -> None:
    if not SRC.exists():
        raise FileNotFoundError(f"Cannot find source script: {SRC}")

    text = SRC.read_text(encoding="utf-8")

    text = text.replace("V13 final (clean protocol)", "V14 simple-recall protocol")
    text = text.replace("V13-CLEAN", "V14-SIMPLE-RECALL")
    text = text.replace("v13_clean", "v14_simple_recall")
    text = text.replace("heart_3class_v13_clean_", "heart_3class_v14_simple_recall_")
    text = text.replace("train_log_3class_v13_clean_", "train_log_3class_v14_simple_recall_")

    # Defaults: push the next run toward recovering Simple CHD without making
    # Complex collapse. These are intentionally conservative.
    replacements = {
        'parser.add_argument("--class_weights", type=str, default="1.0,1.3,1.4")':
            'parser.add_argument("--class_weights", type=str, default="1.0,1.75,1.25")',
        'parser.add_argument("--focal_gamma", type=float, default=1.7)':
            'parser.add_argument("--focal_gamma", type=float, default=1.4)',
        'parser.add_argument("--label_smoothing", type=float, default=0.1)':
            'parser.add_argument("--label_smoothing", type=float, default=0.05)',
        'parser.add_argument("--supcon_weight", type=float, default=0.15)':
            'parser.add_argument("--supcon_weight", type=float, default=0.10)',
        'parser.add_argument("--mixup_alpha", type=float, default=0.3)':
            'parser.add_argument("--mixup_alpha", type=float, default=0.15)',
        'parser.add_argument("--effnet_seeds", type=str, default="42,2026")':
            'parser.add_argument("--effnet_seeds", type=str, default="42,123,2026")',
    }
    for old, new in replacements.items():
        text = replace_once(text, old, new)

    extra_args = '''
    parser.add_argument("--simple_metric_beta", type=float, default=1.5,
                        help="Validation checkpoint score weights Simple recall; higher values favor recall.")
    parser.add_argument("--simple_min_recall", type=float, default=0.68,
                        help="Target Simple recall used by validation-only calibration.")
    parser.add_argument("--top_k_models", type=int, default=3,
                        help="Use top-K validation models for the primary weighted ensemble.")
    parser.add_argument("--ensemble_temperature", type=float, default=0.08,
                        help="Softmax temperature converting validation scores into ensemble weights.")
    parser.add_argument("--simple_bias_grid", type=str, default="-0.05,0.0,0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40",
                        help="Validation-only logit/probability bias grid for Simple CHD calibration.")
    parser.add_argument("--export_hard_cases", action="store_true", default=True,
                        help="Export frame- and patient-level error CSVs for Simple CHD review.")
'''
    text = insert_before(text, "    args = parser.parse_args()", extra_args)

    config_insert = '''
        "simple_metric_beta": args.simple_metric_beta,
        "simple_min_recall": args.simple_min_recall,
        "top_k_models": args.top_k_models,
        "ensemble_temperature": args.ensemble_temperature,
        "simple_bias_grid": [float(x) for x in args.simple_bias_grid.split(",") if x.strip() != ""],
        "export_hard_cases": bool(args.export_hard_cases),
'''
    text = insert_before(text, '        "v12_dir": args.v12_dir,', config_insert.rstrip())

    helper_block = r'''
def simple_recall_priority_score(metrics, beta=1.5, min_simple_recall=0.68):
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
    return macro_f1 + 0.20 * beta * simple_recall + 0.05 * complex_recall - 0.30 * penalty


def normalize_probs(probs):
    probs = np.asarray(probs, dtype=np.float64)
    denom = probs.sum(axis=1, keepdims=True)
    denom[denom <= 0] = 1.0
    return probs / denom


def apply_simple_bias_to_probs(probs, bias):
    """Add a validation-selected probability bias to Simple and renormalize."""
    out = np.asarray(probs, dtype=np.float64).copy()
    out[:, 1] = np.clip(out[:, 1] + float(bias), 1e-8, 1.0)
    return normalize_probs(out)


def patient_probs_mean(labels, probs, patient_ids):
    patient_dict = defaultdict(lambda: {"labels": [], "probs": []})
    for y, p, pid in zip(labels, probs, patient_ids):
        patient_dict[str(pid)]["labels"].append(int(y))
        patient_dict[str(pid)]["probs"].append(np.asarray(p, dtype=np.float64))

    pids, y_true, p_probs = [], [], []
    for pid, item in patient_dict.items():
        pids.append(pid)
        y_true.append(Counter(item["labels"]).most_common(1)[0][0])
        p_probs.append(np.mean(np.stack(item["probs"], axis=0), axis=0))
    return pids, np.asarray(y_true), normalize_probs(np.asarray(p_probs))


def compute_patient_metrics_from_probs(labels, probs, patient_ids):
    pids, y_true, p_probs = patient_probs_mean(labels, probs, patient_ids)
    y_pred = np.argmax(p_probs, axis=1)
    m = compute_metrics(y_true, y_pred, p_probs, pids)
    m["patient_ids_unique"] = pids
    m["patient_labels"] = y_true
    m["patient_probs"] = p_probs
    m["patient_preds"] = y_pred
    return m


def search_simple_bias_on_validation(labels, probs, patient_ids, bias_grid, min_simple_recall=0.68, log_fn=print):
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
    return best


def validation_weighted_topk_ensemble(all_val_probs, val_labels, val_pids, top_k=3, temperature=0.08,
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
    return full_weights.tolist(), selected.tolist(), scores.tolist()


def weighted_average_model_probs(all_model_probs, model_weights):
    weights = np.asarray(model_weights, dtype=np.float64)
    weights = weights / max(weights.sum(), 1e-12)
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in all_model_probs], axis=0)
    return np.tensordot(weights, stacked, axes=(0, 0))


def export_error_csv(save_dir, prefix, labels, probs, patient_ids, class_names=None):
    if class_names is None:
        class_names = ["Normal", "Simple", "Complex"]
    import csv

    probs = normalize_probs(probs)
    preds = np.argmax(probs, axis=1)
    path = os.path.join(save_dir, f"{prefix}_errors.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["patient_id", "true", "pred", "p_normal", "p_simple", "p_complex",
                    "is_simple_case", "simple_missed"])
        for y, pred, p, pid in zip(labels, preds, probs, patient_ids):
            y = int(y)
            pred = int(pred)
            if y != pred or y == 1:
                w.writerow([
                    pid, class_names[y], class_names[pred],
                    float(p[0]), float(p[1]), float(p[2]),
                    int(y == 1), int(y == 1 and pred != 1),
                ])
    return path
'''
    text = insert_before(text, "# ============================================================================\n# V12 loader", helper_block)

    # Make EfficientNet checkpointing Simple-recall aware.
    old_train_best = '''        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            patience_counter = 0
            torch.save({
                "epoch": epoch + 1,
                "best_f1": float(best_val_f1),
                "model_state_dict": model.state_dict(),
                "config": config,
            }, best_path)'''
    new_train_best = '''        val_score = simple_recall_priority_score(
            val_m,
            beta=config.get("simple_metric_beta", 1.5),
            min_simple_recall=config.get("simple_min_recall", 0.68),
        )
        log_fn(f"    Simple-aware score={val_score:.4f}")

        if val_score > best_val_f1:
            best_val_f1 = val_score
            patience_counter = 0
            torch.save({
                "epoch": epoch + 1,
                "best_f1": float(val_m["f1"]),
                "best_simple_score": float(best_val_f1),
                "best_simple_recall": float(val_m["per_class_recall"][1]),
                "model_state_dict": model.state_dict(),
                "config": config,
            }, best_path)'''
    text = replace_once(text, old_train_best, new_train_best)
    text = text.replace(
        'log_fn(f"  ✓ [{model_name}] 最佳模型: Epoch {ckpt[\'epoch\']}, F1={ckpt[\'best_f1\']:.4f}")',
        'log_fn(f"  ✓ [{model_name}] 最佳模型: Epoch {ckpt[\'epoch\']}, F1={ckpt[\'best_f1\']:.4f}, SimpleScore={ckpt.get(\'best_simple_score\', ckpt[\'best_f1\']):.4f}, S_recall={ckpt.get(\'best_simple_recall\', -1):.3f}")'
    )

    # Replace the primary ensemble block with validation-weighted Top-K plus Simple calibration.
    old_block = '''    # equal-weight ensemble (primary)
    log_print(f"\\n  --- {n_models} 模型等权集成 TTA ---")
    ens_labels, ens_probs, ens_preds, ens_pids, all_model_probs = get_ensemble_probs_tta(
        all_models, test_dataset, device, tta_transforms, batch_size=6, num_workers=config["num_workers"], model_weights=None
    )

    ens_metrics = compute_metrics(ens_labels, ens_preds, ens_probs, ens_pids)
    print_metrics(ens_metrics, f"等权集成 ({n_models} 模型) TTA 帧级结果", log_print)

    pm_equal = patient_level_with_strategy(ens_labels, ens_probs, ens_pids, strategy="mean")
    print_patient_metrics(pm_equal, "等权集成 病人级 (mean, 主结果)", log_print)

    final_probs = ens_probs
    final_pm = pm_equal'''
    new_block = '''    # V14 primary: validation-weighted Top-K ensemble + validation-only Simple calibration
    log_print(f"\\n  --- V14 验证集选择 Top-K 加权集成 ---")
    v_labels, v_probs_equal, _, v_pids, val_model_probs = get_ensemble_probs_tta(
        all_models, val_dataset, device, tta_transforms, batch_size=6,
        num_workers=config["num_workers"], model_weights=None
    )
    model_weights, selected_models, val_model_scores = validation_weighted_topk_ensemble(
        val_model_probs, v_labels, v_pids,
        top_k=config["top_k_models"],
        temperature=config["ensemble_temperature"],
        min_simple_recall=config["simple_min_recall"],
        log_fn=log_print,
    )

    ens_labels, _, _, ens_pids, test_model_probs = get_ensemble_probs_tta(
        all_models, test_dataset, device, tta_transforms, batch_size=6,
        num_workers=config["num_workers"], model_weights=None
    )
    ens_probs = weighted_average_model_probs(test_model_probs, model_weights)
    ens_preds = np.argmax(ens_probs, axis=1)
    ens_metrics = compute_metrics(ens_labels, ens_preds, ens_probs, ens_pids)
    print_metrics(ens_metrics, f"V14 Top-K加权集成 TTA 帧级结果", log_print)

    # Choose Simple bias on validation only, then apply once to test.
    v_weighted_probs = weighted_average_model_probs(val_model_probs, model_weights)
    log_print("\\n  --- 验证集 Simple bias 校准搜索 ---")
    best_bias = search_simple_bias_on_validation(
        v_labels, v_weighted_probs, v_pids,
        bias_grid=config["simple_bias_grid"],
        min_simple_recall=config["simple_min_recall"],
        log_fn=log_print,
    )
    _, simple_bias, val_f1_b, val_s_b, val_c_b, _ = best_bias
    log_print(f"  选择 Simple bias={simple_bias:+.2f} (Val PatF1={val_f1_b:.4f}, S={val_s_b:.3f}, C={val_c_b:.3f})")

    pm_uncal = patient_level_with_strategy(ens_labels, ens_probs, ens_pids, strategy="mean")
    print_patient_metrics(pm_uncal, "V14 Top-K加权集成 病人级(mean, 未校准)", log_print)

    final_probs = apply_simple_bias_to_probs(ens_probs, simple_bias)
    final_pm = compute_patient_metrics_from_probs(ens_labels, final_probs, ens_pids)
    print_patient_metrics(final_pm, "V14 Top-K加权集成 病人级(mean + Simple校准, 主结果)", log_print)

    if config.get("export_hard_cases", True):
        frame_csv = export_error_csv(save_dir, "frame_level_v14", ens_labels, final_probs, ens_pids)
        pids_u, y_u, p_u = patient_probs_mean(ens_labels, final_probs, ens_pids)
        patient_csv = export_error_csv(save_dir, "patient_level_v14", y_u, p_u, pids_u)
        log_print(f"  Hard cases CSV: {frame_csv}")
        log_print(f"  Patient hard cases CSV: {patient_csv}")'''
    text = replace_once(text, old_block, new_block)

    # Update summary/result metadata fields.
    text = text.replace(
        'log_print(f"  主结果(等权+mean): PatF1={final_pm[\'f1\']:.4f}, PatAcc={final_pm[\'acc\']*100:.2f}%")',
        'log_print(f"  主结果(TopK加权+Simple校准+patient mean): PatF1={final_pm[\'f1\']:.4f}, PatAcc={final_pm[\'acc\']*100:.2f}%")'
    )
    text = text.replace(
        '"ensemble_primary": "equal_weight + patient_mean",',
        '"ensemble_primary": "validation_topk_weighted + simple_bias_calibration + patient_mean",\n        "model_weights": model_weights,\n        "selected_models": selected_models,\n        "val_model_scores": val_model_scores,\n        "simple_bias": float(simple_bias),'
    )

    # Keep optional appendix block runnable by defining pm_equal alias if the old
    # block references it elsewhere in a future local variant.
    text = text.replace("pm_equal", "pm_uncal")

    DST.write_text(text, encoding="utf-8")
    print(f"Generated: {DST}")
    print("Suggested run:")
    print("  CUDA_VISIBLE_DEVICES=0 python3 train_heart_sci_level_v14_simple_recall.py")
    print("Optional stronger Simple recall run:")
    print("  CUDA_VISIBLE_DEVICES=0 python3 train_heart_sci_level_v14_simple_recall.py --class_weights 1.0,2.0,1.2 --simple_min_recall 0.72 --top_k_models 2")


if __name__ == "__main__":
    main()
