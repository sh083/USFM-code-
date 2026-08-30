#!/usr/bin/env python
"""诊断为什么配置没有生效"""
import sys
import os

# 添加项目路径
sys.path.insert(0, '/home/guozhong/mydirectory/USFM-master')

import hydra
from omegaconf import DictConfig, OmegaConf

@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(config: DictConfig):
    print("=" * 80)
    print("🔍 配置诊断")
    print("=" * 80)
    
    # 打印完整的train配置
    print("\n【完整Train配置】:")
    print(OmegaConf.to_yaml(config.experiment.train))
    
    # 检查关键参数
    print("\n【关键参数检查】:")
    train_config = config.experiment.train
    
    print(f"✓ tag: {train_config.tag}")
    print(f"✓ base_lr: {train_config.base_lr}")
    print(f"✓ use_focal_loss: {train_config.use_focal_loss}")
    print(f"✓ focal_gamma: {train_config.focal_gamma}")
    print(f"✓ label_smoothing: {train_config.label_smoothing}")
    
    # 最关键的检查
    alpha_strategy = getattr(train_config, 'alpha_strategy', 'NOT FOUND')
    print(f"\n{'='*80}")
    print(f"🎯 alpha_strategy: {alpha_strategy}")
    print(f"{'='*80}")
    
    if alpha_strategy == 'anti_collapse':
        print("✅ ✅ ✅ 配置正确！应该使用V10策略！")
    else:
        print(f"❌ ❌ ❌ 配置错误！值为: {alpha_strategy}")
        print("   期望值: anti_collapse")
        print("   实际值:", alpha_strategy)
        
    # 检查配置来源
    print(f"\n【配置文件路径】:")
    print(f"  Config path: configs")
    print(f"  Experiment: task/BUSI_finetune")
    
    return config

if __name__ == "__main__":
    main()

