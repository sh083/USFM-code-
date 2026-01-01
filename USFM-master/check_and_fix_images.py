#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查并修复数据集中的损坏图像
"""

import os
from PIL import Image
from tqdm import tqdm
import shutil

def check_and_fix_images(data_dir):
    """检查数据集中的所有图像，移除或修复损坏的文件"""
    
    corrupted_files = []
    total_files = 0
    
    print(f"检查目录: {data_dir}")
    
    # 遍历所有图像文件
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                total_files += 1
                img_path = os.path.join(root, file)
                
                try:
                    # 尝试打开图像
                    with Image.open(img_path) as img:
                        img.verify()  # 验证图像完整性
                    
                    # 再次打开并转换（verify后需要重新打开）
                    with Image.open(img_path) as img:
                        img.convert('RGB')
                        
                except Exception as e:
                    print(f"✗ 损坏的文件: {img_path}")
                    print(f"  错误: {e}")
                    corrupted_files.append(img_path)
    
    print(f"\n检查完成:")
    print(f"总文件数: {total_files}")
    print(f"损坏文件数: {len(corrupted_files)}")
    
    if corrupted_files:
        print(f"\n损坏的文件列表:")
        for f in corrupted_files:
            print(f"  {f}")
        
        # 询问是否删除损坏文件
        response = input(f"\n是否删除这 {len(corrupted_files)} 个损坏的文件? (y/n): ")
        if response.lower() == 'y':
            for f in corrupted_files:
                try:
                    os.remove(f)
                    print(f"✓ 已删除: {f}")
                except Exception as e:
                    print(f"✗ 删除失败: {f} - {e}")
            print(f"\n已删除 {len(corrupted_files)} 个损坏的文件")
        else:
            print("未删除任何文件")
    else:
        print("\n✓ 所有图像文件都是完整的!")
    
    return corrupted_files

if __name__ == '__main__':
    # 检查所有数据集
    for split in ['train', 'test', 'val']:
        data_dir = f'datasets/heart_split/{split}'
        if os.path.exists(data_dir):
            print("\n" + "="*60)
            print(f"检查 {split} 数据集")
            print("="*60)
            check_and_fix_images(data_dir)
