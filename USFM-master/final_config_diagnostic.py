#!/usr/bin/env python3
"""Final configuration diagnostic"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import hydra
from omegaconf import DictConfig, OmegaConf

@hydra.main(version_base=None, config_path="configs/experiment", config_name="task/BUSI_finetune")
def diagnose_config(cfg: DictConfig) -> None:
    print("=" * 80)
    print("FINAL CONFIGURATION DIAGNOSTIC")
    print("=" * 80)
    
    print("\nKEY PARAMETERS:")
    print("-" * 80)
    
    if 'train' in cfg:
        train_cfg = cfg.train
        params = ['alpha_strategy', 'focal_gamma', 'early_stop_patience', 'layer_decay', 'base_lr']
        for param in params:
            value = train_cfg.get(param, 'MISSING')
            print(f"  {param}: {value}")
    
    print("\nFULL CONFIG:")
    print("-" * 80)
    print(OmegaConf.to_yaml(cfg, resolve=False))

if __name__ == "__main__":
    diagnose_config()

