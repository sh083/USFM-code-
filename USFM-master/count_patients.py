#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统计原始数据集中的病例数量
"""

import os

def count_original_patients():
    source_dir = 'datasets/heart'
    
    print("="*60)
    print("原始数据集统计")
    print("="*60)
    
    # 统计正常病例
    normal_dir = os.path.join(source_dir, 'normal')
    abnormal_dir = os.path.join(source_dir, 'abnormal')
    
    normal_patients = []
    abnormal_patients = []
    
    # 扫描正常病例文件夹
    if os.path.exists(normal_dir):
        items = os.listdir(normal_dir)
        for item in items:
            item_path = os.path.join(normal_dir, item)
            if os.path.isdir(item_path):
                normal_patients.append(item)
        print(f"\nnormal/ 目录下的文件夹数: {len(normal_patients)}")
        print(f"以 '_' 开头的文件夹: {len([p for p in normal_patients if p.startswith('_')])}")
        
        # 显示一些示例
        print(f"示例文件夹名称:")
        for p in sorted(normal_patients)[:5]:
            files_count = len([f for f in os.listdir(os.path.join(normal_dir, p)) if not f.startswith('.')])
            print(f"  {p} ({files_count}个文件)")
    
    # 扫描异常病例文件夹
    if os.path.exists(abnormal_dir):
        items = os.listdir(abnormal_dir)
        for item in items:
            item_path = os.path.join(abnormal_dir, item)
            if os.path.isdir(item_path):
                abnormal_patients.append(item)
        print(f"\nabnormal/ 目录下的文件夹数: {len(abnormal_patients)}")
        print(f"以 '_' 开头的文件夹: {len([p for p in abnormal_patients if p.startswith('_')])}")
        
        # 显示一些示例
        print(f"示例文件夹名称:")
        for p in sorted(abnormal_patients)[:5]:
            files_count = len([f for f in os.listdir(os.path.join(abnormal_dir, p)) if not f.startswith('.')])
            print(f"  {p} ({files_count}个文件)")
    
    print(f"\n总计:")
    print(f"正常病例文件夹: {len(normal_patients)} 个")
    print(f"异常病例文件夹: {len(abnormal_patients)} 个")
    print(f"总病例文件夹: {len(normal_patients) + len(abnormal_patients)} 个")
    
    # 检查是否有不以 '_' 开头的文件夹
    normal_non_underscore = [p for p in normal_patients if not p.startswith('_')]
    abnormal_non_underscore = [p for p in abnormal_patients if not p.startswith('_')]
    
    if normal_non_underscore:
        print(f"\n⚠ 警告: normal/ 中有 {len(normal_non_underscore)} 个文件夹不以 '_' 开头:")
        for p in normal_non_underscore[:10]:
            print(f"  {p}")
    
    if abnormal_non_underscore:
        print(f"\n⚠ 警告: abnormal/ 中有 {len(abnormal_non_underscore)} 个文件夹不以 '_' 开头:")
        for p in abnormal_non_underscore[:10]:
            print(f"  {p}")
    
    print("="*60)

if __name__ == "__main__":
    count_original_patients()
