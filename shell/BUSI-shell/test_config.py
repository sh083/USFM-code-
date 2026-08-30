#!/usr/bin/env python
"""测试配置是否正确加载"""
import hydra
from omegaconf import DictConfig

@hydra.main(config_path="configs", config_name="config", version_base=None)
def test_config(config: DictConfig):
    print("=" * 60)
    print("配置加载测试")
    print("=" * 60)
    
    # 检查train配置
    print("\n【Train配置】:")
    print(f"  tag: {config.experiment.train.tag}")
    print(f"  base_lr: {config.experiment.train.base_lr}")
    print(f"  focal_gamma: {getattr(config.experiment.train, 'focal_gamma', 'NOT FOUND')}")
    print(f"  alpha_strategy: {getattr(config.experiment.train, 'alpha_strategy', 'NOT FOUND')}")
    print(f"  use_focal_loss: {getattr(config.experiment.train, 'use_focal_loss', 'NOT FOUND')}")
    print(f"  label_smoothing: {getattr(config.experiment.train, 'label_smoothing', 'NOT FOUND')}")
    
    print("\n" + "=" * 60)
    if getattr(config.experiment.train, 'alpha_strategy', 'NOT FOUND') == 'anti_collapse':
        print("✅ 配置正确！alpha_strategy = anti_collapse")
    else:
        print("❌ 配置错误！应该是 alpha_strategy = anti_collapse")
        print(f"   实际值: {getattr(config.experiment.train, 'alpha_strategy', 'NOT FOUND')}")
    print("=" * 60)

if __name__ == "__main__":
    test_config()

