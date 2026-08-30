#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate a resume-capable training script from:
  train_heart_sci_level_v14_simple_recall.py

Run this on the server inside:
  /home/guozhong/mydirectory/USFM-master

Command:
  python3 make_v14_resume.py

Output:
  train_heart_sci_level_v14_simple_recall_resume.py

What it adds:
  - save *_last.pth after every EfficientNet epoch
  - resume model/optimizer/scaler/scheduler/patience from *_last.pth
  - optional warm-resume from *_best.pth if no last checkpoint exists
  - --resume_dir to continue inside an existing checkpoint directory
"""

from __future__ import annotations

from pathlib import Path


SRC = Path("train_heart_sci_level_v14_simple_recall.py")
DST = Path("train_heart_sci_level_v14_simple_recall_resume.py")


def replace_once(text: str, old: str, new: str) -> str:
    if old not in text:
        raise RuntimeError(f"Pattern not found:\n{old[:800]}")
    return text.replace(old, new, 1)


def insert_before(text: str, marker: str, block: str) -> str:
    if marker not in text:
        raise RuntimeError(f"Marker not found: {marker}")
    return text.replace(marker, block + "\n\n" + marker, 1)


def main() -> None:
    if not SRC.exists():
        raise FileNotFoundError(f"Cannot find source script: {SRC}")

    text = SRC.read_text(encoding="utf-8")

    if "resume_checkpoint_state" in text:
        DST.write_text(text, encoding="utf-8")
        print(f"{SRC} already appears resume-capable; copied to {DST}")
        return

    text = text.replace("V14 simple-recall protocol", "V14 simple-recall resume protocol")
    text = text.replace("V14-SIMPLE-RECALL", "V14-SIMPLE-RECALL-RESUME")

    helper_block = r'''
def object_state_dict_or_none(obj):
    return obj.state_dict() if obj is not None and hasattr(obj, "state_dict") else None


def load_object_state_if_possible(obj, state, log_fn, name):
    if obj is None or state is None:
        return False
    if not hasattr(obj, "load_state_dict"):
        return False
    try:
        obj.load_state_dict(state)
        log_fn(f"    Resume: loaded {name} state")
        return True
    except Exception as exc:
        log_fn(f"    Resume warning: could not load {name} state: {exc}")
        return False


def advance_scheduler_without_state(scheduler, n_steps, log_fn):
    if scheduler is None or n_steps <= 0:
        return
    try:
        for _ in range(int(n_steps)):
            scheduler.step()
        log_fn(f"    Resume: advanced scheduler by {int(n_steps)} epochs")
    except Exception as exc:
        log_fn(f"    Resume warning: could not advance scheduler: {exc}")


def resume_checkpoint_state(model, optimizer, scheduler, scaler, last_path, best_path,
                            device, config, log_fn):
    """Resume one newly trained model.

    Priority:
      1) *_last.pth: true checkpoint, includes optimizer/scaler/patience
      2) *_best.pth: warm resume, useful for old runs that did not save last
    """
    if not config.get("resume_effnet", False):
        return 0, -1.0, 0

    resume_path = None
    true_resume = False
    if os.path.exists(last_path):
        resume_path = last_path
        true_resume = True
    elif config.get("resume_allow_best", True) and os.path.exists(best_path):
        resume_path = best_path
        true_resume = False

    if resume_path is None:
        log_fn(f"    Resume: no checkpoint found for this model; start from epoch 1")
        return 0, -1.0, 0

    ckpt = torch.load(resume_path, map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    start_epoch = int(ckpt.get("epoch", 0)) if isinstance(ckpt, dict) else 0
    best_score = float(ckpt.get("best_simple_score", ckpt.get("best_f1", -1.0))) if isinstance(ckpt, dict) else -1.0
    patience_counter = int(ckpt.get("patience_counter", 0)) if isinstance(ckpt, dict) and true_resume else 0

    if true_resume:
        load_object_state_if_possible(optimizer, ckpt.get("optimizer_state_dict"), log_fn, "optimizer")
        scheduler_loaded = load_object_state_if_possible(scheduler, ckpt.get("scheduler_state_dict"), log_fn, "scheduler")
        load_object_state_if_possible(scaler, ckpt.get("scaler_state_dict"), log_fn, "scaler")
        if not scheduler_loaded:
            advance_scheduler_without_state(scheduler, start_epoch, log_fn)
        log_fn(f"    ✅ True resume from {resume_path}: next epoch={start_epoch + 1}, best_score={best_score:.4f}, patience={patience_counter}")
    else:
        # Older best checkpoints do not contain optimizer state. Continue from
        # the best weights and approximate LR position by advancing scheduler.
        advance_scheduler_without_state(scheduler, start_epoch, log_fn)
        patience_counter = 0
        log_fn(f"    ⚠️ Warm resume from best checkpoint {resume_path}: next epoch={start_epoch + 1}, optimizer reset")

    return start_epoch, best_score, patience_counter


def save_last_checkpoint(path, epoch, model, optimizer, scheduler, scaler, config,
                         best_score, best_macro_f1, best_simple_recall, patience_counter):
    payload = {
        "epoch": int(epoch),
        "best_f1": float(best_macro_f1),
        "best_simple_score": float(best_score),
        "best_simple_recall": float(best_simple_recall),
        "patience_counter": int(patience_counter),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": object_state_dict_or_none(optimizer),
        "scheduler_state_dict": object_state_dict_or_none(scheduler),
        "scaler_state_dict": object_state_dict_or_none(scaler),
        "config": config,
    }
    torch.save(payload, path)
'''
    text = insert_before(text, "def train_efficientnet(", helper_block)

    old_init = '''    best_val_f1 = -1.0
    patience_counter = 0
    best_path = os.path.join(save_dir, f"{model_name}_best.pth")

    for epoch in range(config["num_epochs"]):'''
    new_init = '''    best_val_f1 = -1.0
    best_macro_f1 = -1.0
    best_simple_recall = -1.0
    patience_counter = 0
    best_path = os.path.join(save_dir, f"{model_name}_best.pth")
    last_path = os.path.join(save_dir, f"{model_name}_last.pth")

    start_epoch, resume_best_score, patience_counter = resume_checkpoint_state(
        model, optimizer, scheduler, scaler, last_path, best_path, device, config, log_fn
    )
    if resume_best_score >= 0:
        best_val_f1 = resume_best_score
        if os.path.exists(best_path):
            try:
                best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
                best_macro_f1 = float(best_ckpt.get("best_f1", -1.0))
                best_simple_recall = float(best_ckpt.get("best_simple_recall", -1.0))
            except Exception:
                best_macro_f1 = -1.0
                best_simple_recall = -1.0

    for epoch in range(start_epoch, config["num_epochs"]):'''
    text = replace_once(text, old_init, new_init)

    old_best_save = '''        if val_score > best_val_f1:
            best_val_f1 = val_score
            patience_counter = 0
            torch.save({
                "epoch": epoch + 1,
                "best_f1": float(val_m["f1"]),
                "best_simple_score": float(best_val_f1),
                "best_simple_recall": float(val_m["per_class_recall"][1]),
                "model_state_dict": model.state_dict(),
                "config": config,
            }, best_path)
        else:
            patience_counter += 1

        if patience_counter >= config["early_stopping_patience"]:'''
    new_best_save = '''        if val_score > best_val_f1:
            best_val_f1 = val_score
            best_macro_f1 = float(val_m["f1"])
            best_simple_recall = float(val_m["per_class_recall"][1])
            patience_counter = 0
            torch.save({
                "epoch": epoch + 1,
                "best_f1": float(val_m["f1"]),
                "best_simple_score": float(best_val_f1),
                "best_simple_recall": float(val_m["per_class_recall"][1]),
                "model_state_dict": model.state_dict(),
                "config": config,
            }, best_path)
        else:
            patience_counter += 1

        save_last_checkpoint(
            last_path,
            epoch + 1,
            model,
            optimizer,
            scheduler,
            scaler,
            config,
            best_val_f1,
            best_macro_f1 if best_macro_f1 >= 0 else float(val_m["f1"]),
            best_simple_recall if best_simple_recall >= 0 else float(val_m["per_class_recall"][1]),
            patience_counter,
        )
        log_fn(f"    Last checkpoint saved: {last_path}")

        if patience_counter >= config["early_stopping_patience"]:'''
    text = replace_once(text, old_best_save, new_best_save)

    extra_args = '''
    parser.add_argument("--resume_dir", type=str, default="",
                        help="Existing checkpoint directory to resume. If set, save_dir uses this directory.")
    parser.add_argument("--resume_effnet", action="store_true", default=False,
                        help="Resume newly trained EfficientNet models from *_last.pth in resume_dir/save_dir.")
    parser.add_argument("--resume_allow_best", action="store_true", default=True,
                        help="If *_last.pth is absent, warm-resume from *_best.pth when available.")
'''
    text = insert_before(text, "    args = parser.parse_args()", extra_args)

    config_insert = '''
        "resume_dir": args.resume_dir,
        "resume_effnet": bool(args.resume_effnet or args.resume_dir),
        "resume_allow_best": bool(args.resume_allow_best),
'''
    text = insert_before(text, '        "v12_dir": args.v12_dir,', config_insert.rstrip())

    old_save_dir = '''    save_dir = f"checkpoints/heart_3class_v14_simple_recall_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)
    log_file = os.path.join(save_dir, f"train_log_3class_v14_simple_recall_{timestamp}.log")
    root_log_file = f"train_log_3class_v14_simple_recall_{timestamp}.log"'''
    new_save_dir = '''    if args.resume_dir:
        save_dir = args.resume_dir
        os.makedirs(save_dir, exist_ok=True)
        log_file = os.path.join(save_dir, f"train_log_3class_v14_simple_recall_resume_{timestamp}.log")
        root_log_file = f"train_log_3class_v14_simple_recall_resume_{timestamp}.log"
    else:
        save_dir = f"checkpoints/heart_3class_v14_simple_recall_{timestamp}"
        os.makedirs(save_dir, exist_ok=True)
        log_file = os.path.join(save_dir, f"train_log_3class_v14_simple_recall_{timestamp}.log")
        root_log_file = f"train_log_3class_v14_simple_recall_{timestamp}.log"'''
    text = replace_once(text, old_save_dir, new_save_dir)

    strategy_old = 'log_print("🏆 三分类 V14-SIMPLE-RECALL-RESUME — 仅复用最新V12 + 新增EffNetV2-S + 等权集成")'
    if strategy_old in text:
        text = text.replace(
            strategy_old,
            'log_print("🏆 三分类 V14-SIMPLE-RECALL-RESUME — Top-K加权集成 + Simple校准 + 断点续训")',
            1,
        )

    strategy_lines_old = '''    log_print("  3) 主结果使用等权集成 + patient mean (防止val二次过拟合)")
    log_print("  4) Oracle / 策略网格仅作为附录，默认关闭")'''
    if strategy_lines_old in text:
        text = text.replace(
            strategy_lines_old,
            '''    log_print("  3) 主结果使用验证集Top-K加权集成 + Simple校准 + patient mean")
    log_print("  4) 每个新训练EffNet模型保存 *_last.pth，支持 --resume_dir 续训")
    log_print("  5) Oracle / 策略网格仅作为附录，默认关闭")''',
            1,
        )

    summary_insert_marker = '    log_print(f"  分类Recall: N={final_pm[\'per_class_recall\'][0]*100:.1f}%  S={final_pm[\'per_class_recall\'][1]*100:.1f}%  C={final_pm[\'per_class_recall\'][2]*100:.1f}%")'
    if summary_insert_marker in text:
        text = text.replace(
            summary_insert_marker,
            summary_insert_marker + '\n    log_print(f"  Resume目录: {save_dir}")',
            1,
        )

    results_marker = '        "v12_source_dir": config["v12_dir"],'
    text = text.replace(
        results_marker,
        results_marker + '\n        "resume_dir": config.get("resume_dir", ""),\n        "resume_effnet": bool(config.get("resume_effnet", False)),',
        1,
    )

    DST.write_text(text, encoding="utf-8")
    print(f"Generated: {DST}")
    print("Syntax check:")
    print(f"  python3 -m py_compile {DST}")
    print("Fresh run:")
    print(f"  CUDA_VISIBLE_DEVICES=0 python3 {DST}")
    print("Resume run:")
    print(f"  CUDA_VISIBLE_DEVICES=0 python3 {DST} --resume_dir checkpoints/heart_3class_v14_simple_recall_YYYYMMDD_HHMMSS --resume_effnet")


if __name__ == "__main__":
    main()
