#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate a clean reproducibility script for the strong 2026-05-18 V13 result.

Source:
  train_heart_sci_level- v13before debug.py 13

Output:
  train_heart_sci_level_v13_repro_clean.py

Design:
  - keep the original V13 model definitions, TTA, patient aggregation, and
    validation-selected strategy search
  - replace automatic checkpoint globbing with an explicit 8-model whitelist
  - load the existing 2026-05-18 EfficientNet checkpoints instead of retraining
  - remove test-set oracle search from the primary script
  - save validation/test predictions and strategy metadata for paper audit
"""

from __future__ import annotations

from pathlib import Path


SRC = Path("train_heart_sci_level- v13before debug.py 13")
DST = Path("train_heart_sci_level_v13_repro_clean.py")


def replace_once(text: str, old: str, new: str) -> str:
    if old not in text:
        raise RuntimeError(f"Pattern not found:\n{old[:1200]}")
    return text.replace(old, new, 1)


def main() -> None:
    if not SRC.exists():
        raise FileNotFoundError(f"Cannot find source script: {SRC}")

    text = SRC.read_text(encoding="utf-8")

    text = text.replace("三分类 V13", "三分类 V13-REPRO-CLEAN")
    text = text.replace("train_log_3class_v13_", "train_log_3class_v13_repro_clean_")
    text = text.replace("heart_3class_v13_", "heart_3class_v13_repro_clean_")

    old_loader = '''def load_v12_models(device, val_loader, log_fn):
    """加载 V12 已训练好的所有模型"""
    loaded_models = []
    model_infos = []

    # 1. 寻找 V12 checkpoint 目录，过滤掉没有权重的空壳目录
    v12_dirs = sorted(glob.glob('checkpoints/heart_3class_v12_*'))
    valid_v12_dirs = []
    for d in v12_dirs:
        # 只要目录里面有 .pth 模型文件，就认为是有效的
        if glob.glob(os.path.join(d, '*.pth')):
            valid_v12_dirs.append(d)

    if not valid_v12_dirs:
        log_fn("  ⚠️ 未找到包含已训练模型权重的 V12 checkpoint 目录")
        return loaded_models, model_infos

    # 加载所有有效 V12 目录的模型（不同目录 = 不同训练批次 = 集成多样性）
    log_fn(f"  📂 找到 {len(valid_v12_dirs)} 个有效 V12 目录，全部加载:")
    for d in valid_v12_dirs:
        log_fn(f"    {d}")

    loaded_paths = set()  # 避免重复加载同一个文件

    # 2. 加载所有目录里的 ResNet50 模型
    for v12_dir in valid_v12_dirs:
        dir_tag = os.path.basename(v12_dir)
        for pattern in ['resnet50_seed*_best.pth']:
            for path in sorted(glob.glob(os.path.join(v12_dir, pattern))):
                if path in loaded_paths:
                    continue
                try:
                    model = ResNet50Model(num_classes=3).to(device)
                    ckpt = torch.load(path, map_location=device, weights_only=False)
                    model.load_state_dict(ckpt['model_state_dict'])
                    val_metrics = evaluate_model(model, val_loader, device)
                    if val_metrics['f1'] > 0.70:
                        loaded_models.append(model)
                        info = f"ResNet50 ({dir_tag}/{os.path.basename(path)}): Val F1={val_metrics['f1']:.4f}"
                        model_infos.append(info)
                        loaded_paths.add(path)
                        log_fn(f"  ✅ {info}")
                    else:
                        log_fn(f"  ⚠️ {path}: Val F1={val_metrics['f1']:.4f} 太低，跳过")
                except Exception as e:
                    log_fn(f"  ⚠️ 加载失败: {path} ({e})")

    # 3. 加载所有目录里的 ConvNeXt 模型
    for v12_dir in valid_v12_dirs:
        dir_tag = os.path.basename(v12_dir)
        for path in sorted(glob.glob(os.path.join(v12_dir, 'convnext_base_best.pth'))):
            if path in loaded_paths:
                continue
            try:
                model = ConvNeXtModel(num_classes=3).to(device)
                ckpt = torch.load(path, map_location=device, weights_only=False)
                model.load_state_dict(ckpt['model_state_dict'])
                val_metrics = evaluate_model(model, val_loader, device)
                if val_metrics['f1'] > 0.70:
                    loaded_models.append(model)
                    info = f"ConvNeXt ({dir_tag}/convnext_base_best.pth): Val F1={val_metrics['f1']:.4f}"
                    model_infos.append(info)
                    loaded_paths.add(path)
                    log_fn(f"  ✅ {info}")
                else:
                    log_fn(f"  ⚠️ ConvNeXt {dir_tag}: Val F1={val_metrics['f1']:.4f} 太低，跳过")
            except Exception as e:
                log_fn(f"  ⚠️ ConvNeXt 加载失败: {path} ({e})")

    # 4. 也检查 V8 最佳 checkpoint
    for path in sorted(glob.glob('checkpoints/heart_3class_v8*/best_model.pth')):
        try:
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            if ckpt.get('best_f1', 0) > 0.65:
                model = ResNet50Model(num_classes=3).to(device)
                model.load_state_dict(ckpt['model_state_dict'])
                val_metrics = evaluate_model(model, val_loader, device)
                # 检查是否已经加载过同样的模型（通过 F1 值判断）
                already_loaded = any(abs(val_metrics['f1'] - float(info.split('F1=')[1][:6])) < 0.001
                                     for info in model_infos if 'ResNet50' in info)
                if not already_loaded and val_metrics['f1'] > 0.70:
                    loaded_models.append(model)
                    info = f"ResNet50-V8 ({os.path.basename(os.path.dirname(path))}): Val F1={val_metrics['f1']:.4f}"
                    model_infos.append(info)
                    log_fn(f"  ✅ {info}")
        except Exception as e:
            pass

    return loaded_models, model_infos'''

    new_loader = '''def load_repro_models(device, val_loader, log_fn, checkpoint_manifest, min_val_f1=0.0):
    """Load an explicit checkpoint whitelist for clean V13 reproducibility."""
    loaded_models = []
    model_infos = []

    log_fn(f"  📌 使用固定白名单加载 {len(checkpoint_manifest)} 个模型，不再自动 glob 历史目录")
    for i, item in enumerate(checkpoint_manifest, 1):
        arch = item["arch"]
        path = item["path"]
        name = item["name"]
        if not os.path.exists(path):
            log_fn(f"  ⚠️ 跳过缺失模型 {i}: {name} -> {path}")
            continue
        try:
            if arch == "resnet50":
                model = ResNet50Model(num_classes=3).to(device)
            elif arch == "convnext_base":
                model = ConvNeXtModel(num_classes=3).to(device)
            elif arch == "efficientnet_v2_s":
                model = EfficientNetV2Model(num_classes=3).to(device)
            else:
                raise ValueError(f"Unknown arch: {arch}")

            ckpt = torch.load(path, map_location=device, weights_only=False)
            state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            if any(k.startswith("module.") for k in state.keys()):
                state = {k.replace("module.", "", 1): v for k, v in state.items()}
            missing, unexpected = model.load_state_dict(state, strict=False)
            model.eval()

            val_metrics = evaluate_model(model, val_loader, device)
            if val_metrics["f1"] < min_val_f1:
                log_fn(f"  ⚠️ {name}: Val F1={val_metrics['f1']:.4f} < {min_val_f1:.3f}, 跳过")
                continue

            info = f"{name}: Val F1={val_metrics['f1']:.4f}"
            loaded_models.append(model)
            model_infos.append(info)
            log_fn(f"  ✅ 模型{i}: {info} (missing={len(missing)}, unexpected={len(unexpected)})")
        except Exception as e:
            log_fn(f"  ⚠️ 加载失败 模型{i}: {name} -> {path} ({e})")

    if len(loaded_models) == 0:
        raise RuntimeError("白名单模型全部加载失败，请检查 checkpoint_manifest")
    return loaded_models, model_infos'''

    text = replace_once(text, old_loader, new_loader)

    text = replace_once(
        text,
        "'effnet_seeds': [42, 2026],  # 训练2个EfficientNetV2-S，提升集成多样性",
        "'effnet_seeds': [],  # REPRO-CLEAN: 不重新训练，直接加载 20260518 已保存 EffNet 权重",
    )

    manifest = '''        # REPRO-CLEAN: 复现 2026-05-18 日志中的 8 个模型，固定白名单，避免不可追踪历史目录扫描
        'checkpoint_manifest': [
            {'arch': 'resnet50', 'name': 'ResNet50 v12_20260325 seed123',
             'path': 'checkpoints/heart_3class_v12_20260325_224927/resnet50_seed123_best.pth'},
            {'arch': 'resnet50', 'name': 'ResNet50 v12_20260325 seed2026',
             'path': 'checkpoints/heart_3class_v12_20260325_224927/resnet50_seed2026_best.pth'},
            {'arch': 'convnext_base', 'name': 'ConvNeXt-B v12_20260325',
             'path': 'checkpoints/heart_3class_v12_20260325_224927/convnext_base_best.pth'},
            {'arch': 'convnext_base', 'name': 'ConvNeXt-B v12_20260425',
             'path': 'checkpoints/heart_3class_v12_20260425_135106/convnext_base_best.pth'},
            {'arch': 'convnext_base', 'name': 'ConvNeXt-B v12_20260512',
             'path': 'checkpoints/heart_3class_v12_20260512_000456/convnext_base_best.pth'},
            {'arch': 'resnet50', 'name': 'ResNet50 V8 20260321',
             'path': 'checkpoints/heart_3class_v8_20260321_095522/best_model.pth'},
            {'arch': 'efficientnet_v2_s', 'name': 'EffNetV2-S v13_20260518 seed42',
             'path': 'checkpoints/heart_3class_v13_20260518_222811/effv2s_seed42_best.pth'},
            {'arch': 'efficientnet_v2_s', 'name': 'EffNetV2-S v13_20260518 seed2026',
             'path': 'checkpoints/heart_3class_v13_20260518_222811/effv2s_seed2026_best.pth'},
        ],
        'min_loaded_val_f1': 0.0,
'''
    text = text.replace(
        "        'save_dir': f'checkpoints/heart_3class_v13_repro_clean_{timestamp}',",
        manifest + "\n        'save_dir': f'checkpoints/heart_3class_v13_repro_clean_{timestamp}',",
        1,
    )

    text = text.replace(
        'log_print("Phase A: 加载 V12 已训练模型")',
        'log_print("Phase A: 加载固定白名单历史模型 (REPRO-CLEAN)")',
        1,
    )
    text = text.replace(
        'v12_models, v12_infos = load_v12_models(device, val_loader, log_print)',
        'v12_models, v12_infos = load_repro_models(device, val_loader, log_print, config["checkpoint_manifest"], config["min_loaded_val_f1"])',
        1,
    )
    text = text.replace(
        'log_print(f"\\n  ✅ 从 V12 加载了 {len(v12_models)} 个模型")',
        'log_print(f"\\n  ✅ 从固定白名单加载了 {len(v12_models)} 个模型")',
        1,
    )
    text = text.replace(
        'log_print("Phase B: EfficientNetV2-S 训练")',
        'log_print("Phase B: EfficientNetV2-S 训练 (REPRO-CLEAN 默认跳过)")',
        1,
    )

    old_oracle = '''    # 测试集 Oracle
    best_test_oracle, _ = search_best_strategy_v2(
        ens_labels, final_ens_probs, ens_pids, log_print, dataset_name='测试集(Oracle)')
'''
    new_oracle = '''    # REPRO-CLEAN: 禁止测试集 Oracle 搜索。测试集只用验证集选出的策略评估一次。
    best_test_oracle = {'strategy': 'disabled', 'bias': None, 'f1': None}
    log_print("\\n  🚫 REPRO-CLEAN: 已禁用测试集 Oracle 搜索，避免 test-set strategy fitting")
'''
    text = replace_once(text, old_oracle, new_oracle)

    text = text.replace(
        'log_print(f"\\n  📁 Oracle: {best_test_oracle[\'strategy\']}, bias={best_test_oracle[\'bias\']}, "\n              f"F1={best_test_oracle[\'f1\']:.4f}")',
        'log_print("\\n  📁 Oracle: disabled by REPRO-CLEAN protocol")',
        1,
    )

    text = text.replace(
        "'version': 'v13',",
        "'version': 'v13_repro_clean',\n        'protocol': 'fixed_checkpoint_whitelist + validation_selected_strategy + single_test_evaluation',\n        'checkpoint_manifest': config['checkpoint_manifest'],",
        1,
    )

    text = text.replace(
        "'best_bias': best_val_strategy['bias'],",
        "'best_bias': best_val_strategy['bias'],\n        'best_raw_strategy': best_raw_strategy,\n        'best_top_k_ratio': best_top_k_ratio,\n        'test_oracle': 'disabled',",
        1,
    )

    old_npz = '''    np.savez(os.path.join(config['save_dir'], 'test_predictions.npz'),
             true_labels=ens_labels,
             ensemble_probs=final_ens_probs,
             patient_ids=np.array(ens_pids, dtype=object))'''
    new_npz = '''    np.savez(os.path.join(config['save_dir'], 'test_predictions.npz'),
             true_labels=ens_labels,
             ensemble_probs=final_ens_probs,
             patient_ids=np.array(ens_pids, dtype=object))

    np.savez(os.path.join(config['save_dir'], 'val_predictions.npz'),
             true_labels=val_ens_labels,
             ensemble_probs=val_ens_probs,
             patient_ids=np.array(val_ens_pids, dtype=object))

    with open(os.path.join(config['save_dir'], 'val_selected_strategy.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'strategy': best_val_strategy['strategy'],
            'raw_strategy': best_raw_strategy,
            'bias': best_val_strategy['bias'],
            'top_k_ratio': best_top_k_ratio,
            'validation_f1': best_val_strategy['f1'],
            'validation_acc': best_val_strategy['acc'],
        }, f, ensure_ascii=False, indent=2)'''
    text = replace_once(text, old_npz, new_npz)

    DST.write_text(text, encoding="utf-8")
    print(f"Generated: {DST}")
    print(f"Check: python3 -m py_compile {DST}")


if __name__ == "__main__":
    main()
