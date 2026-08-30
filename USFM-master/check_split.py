#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查数据集划分结果
"""

import os

def check_split():
    base_dir = 'datasets/heart_split'
    
    if not os.path.exists(base_dir):
        print("错误: datasets/heart_split 目录不存在，请先运行划分脚本")
        return
    
    for split_name in ['train', 'test', 'val']:
        split_dir = os.path.join(base_dir, split_name)
        
        if not os.path.exists(split_dir):
            print(f"{split_name}: 目录不存在")
            continue
        
        # 统计正常和异常病例
        normal_dir = os.path.join(split_dir, 'normal')
        abnormal_dir = os.path.join(split_dir, 'abnormal')
        
        normal_patients = 0
        normal_files = 0
        abnormal_patients = 0
        abnormal_files = 0
        
        # 统计正常病例
        if os.path.exists(normal_dir):
            patients = [d for d in os.listdir(normal_dir) if os.path.isdir(os.path.join(normal_dir, d)) and d.startswith('_')]
            normal_patients = len(patients)
            for patient in patients:
                patient_path = os.path.join(normal_dir, patient)
                files = [f for f in os.listdir(patient_path) if not f.startswith('.')]
                normal_files += len(files)
        
        # 统计异常病例
        if os.path.exists(abnormal_dir):
            patients = [d for d in os.listdir(abnormal_dir) if os.path.isdir(os.path.join(abnormal_dir, d)) and d.startswith('_')]
            abnormal_patients = len(patients)
            for patient in patients:
                patient_path = os.path.join(abnormal_dir, patient)
                files = [f for f in os.listdir(patient_path) if not f.startswith('.')]
                abnormal_files += len(files)
        
        total_patients = normal_patients + abnormal_patients
        total_files = normal_files + abnormal_files
        
        print(f"\n{split_name.upper()} (共 {total_patients} 例, {total_files} 个文件):")
        print(f"  正常病例: {normal_patients} 例, {normal_files} 个文件")
        print(f"  异常病例: {abnormal_patients} 例, {abnormal_files} 个文件")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    check_split()
