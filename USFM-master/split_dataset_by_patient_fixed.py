#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按病例划分数据集脚本（修复版）
处理 normal 和 abnormal 文件夹中病例编号重复的问题
"""

import os
import shutil
import random
from collections import defaultdict

def split_dataset_by_patient():
    # 设置随机种子以确保可重复性
    random.seed(42)
    
    # 源目录和目标目录
    source_dir = 'datasets/heart'
    output_base = 'datasets/heart_split'
    
    # 检查源目录是否存在
    if not os.path.exists(source_dir):
        print(f"错误: 源目录 {source_dir} 不存在")
        return False
    
    # 获取所有病例文件夹
    # 使用 (label, patient_id) 作为唯一键，避免ID冲突
    patient_info = {}  # {(label, patient_id): {'files': [...]}}
    
    print("正在扫描文件...")
    
    # 遍历 normal 和 abnormal 文件夹
    for label in ['normal', 'abnormal']:
        label_dir = os.path.join(source_dir, label)
        if not os.path.exists(label_dir):
            continue
        
        # 遍历每个病例文件夹（如 _00001）
        for patient_folder in os.listdir(label_dir):
            if not patient_folder.startswith('_'):
                continue
            
            patient_path = os.path.join(label_dir, patient_folder)
            
            if not os.path.isdir(patient_path):
                continue
            
            # 获取该病例的所有文件
            files = []
            for file in os.listdir(patient_path):
                if not file.startswith('.'):  # 忽略隐藏文件
                    file_path = os.path.join(label, patient_folder, file)
                    files.append(file_path)
            
            if files:
                # 使用 (label, patient_id) 作为唯一键
                key = (label, patient_folder)
                patient_info[key] = {
                    'label': label,
                    'patient_id': patient_folder,
                    'files': files
                }
    
    if len(patient_info) == 0:
        print(f"错误: {source_dir} 中没有找到病例文件夹")
        return False
    
    # 统计信息
    total_patients = len(patient_info)
    normal_patients = [k for k, info in patient_info.items() if info['label'] == 'normal']
    abnormal_patients = [k for k, info in patient_info.items() if info['label'] == 'abnormal']
    total_files = sum(len(info['files']) for info in patient_info.values())
    
    print(f"\n数据集概况:")
    print(f"总病例数: {total_patients} 例")
    print(f"正常病例: {len(normal_patients)} 例")
    print(f"异常病例: {len(abnormal_patients)} 例")
    print(f"总文件数: {total_files} 个")
    
    # 获取所有病例键列表
    patient_keys = list(patient_info.keys())
    
    # 随机打乱病例列表
    random.shuffle(patient_keys)
    
    # 计算划分点 (6:2:2 = 60%:20%:20%)
    train_count = int(total_patients * 0.6)
    test_count = int(total_patients * 0.2)
    val_count = total_patients - train_count - test_count
    
    # 划分病例列表
    train_patients = patient_keys[:train_count]
    test_patients = patient_keys[train_count:train_count + test_count]
    val_patients = patient_keys[train_count + test_count:]
    
    # 统计每个集合的正常/异常病例数
    def count_labels(patient_list):
        normal = sum(1 for k in patient_list if patient_info[k]['label'] == 'normal')
        abnormal = sum(1 for k in patient_list if patient_info[k]['label'] == 'abnormal')
        return normal, abnormal
    
    train_normal, train_abnormal = count_labels(train_patients)
    test_normal, test_abnormal = count_labels(test_patients)
    val_normal, val_abnormal = count_labels(val_patients)
    
    print(f"\n病例划分:")
    print(f"训练集: {len(train_patients)} 例 ({len(train_patients)/total_patients*100:.1f}%) - 正常:{train_normal}例, 异常:{train_abnormal}例")
    print(f"测试集: {len(test_patients)} 例 ({len(test_patients)/total_patients*100:.1f}%) - 正常:{test_normal}例, 异常:{test_abnormal}例")
    print(f"验证集: {len(val_patients)} 例 ({len(val_patients)/total_patients*100:.1f}%) - 正常:{val_normal}例, 异常:{val_abnormal}例")
    
    # 统计每个集合中的文件数
    train_file_count = sum(len(patient_info[k]['files']) for k in train_patients)
    test_file_count = sum(len(patient_info[k]['files']) for k in test_patients)
    val_file_count = sum(len(patient_info[k]['files']) for k in val_patients)
    
    print(f"\n文件数量:")
    print(f"训练集: {train_file_count} 个文件")
    print(f"测试集: {test_file_count} 个文件")
    print(f"验证集: {val_file_count} 个文件")
    
    # 复制文件函数
    def copy_patient_files(patient_list, target_dir, set_name):
        file_count = 0
        total_files_to_copy = sum(len(patient_info[k]['files']) for k in patient_list)
        
        for key in patient_list:
            for rel_path in patient_info[key]['files']:
                src = os.path.join(source_dir, rel_path)
                dst = os.path.join(target_dir, rel_path)
                
                # 创建目标目录
                dst_dir = os.path.dirname(dst)
                os.makedirs(dst_dir, exist_ok=True)
                
                # 复制文件
                shutil.copy2(src, dst)
                file_count += 1
                
                # 显示进度
                if file_count % 100 == 0 or file_count == total_files_to_copy:
                    print(f"  {set_name}: 已复制 {file_count}/{total_files_to_copy} 个文件", end='\r')
        print()
        return file_count
    
    # 创建输出目录
    train_dir = os.path.join(output_base, 'train')
    test_dir = os.path.join(output_base, 'test')
    val_dir = os.path.join(output_base, 'val')
    
    print("\n开始复制文件...")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    
    copy_patient_files(train_patients, train_dir, "训练集")
    print(f"✓ 训练集: {len(train_patients)}例病例，{train_file_count}个文件")
    
    copy_patient_files(test_patients, test_dir, "测试集")
    print(f"✓ 测试集: {len(test_patients)}例病例，{test_file_count}个文件")
    
    copy_patient_files(val_patients, val_dir, "验证集")
    print(f"✓ 验证集: {len(val_patients)}例病例，{val_file_count}个文件")
    
    # 保存划分信息到文本文件
    split_info_file = os.path.join(output_base, 'split_info.txt')
    with open(split_info_file, 'w', encoding='utf-8') as f:
        f.write("数据集划分信息\n")
        f.write("="*60 + "\n\n")
        f.write(f"总病例数: {total_patients} 例\n")
        f.write(f"正常病例: {len(normal_patients)} 例\n")
        f.write(f"异常病例: {len(abnormal_patients)} 例\n")
        f.write(f"总文件数: {total_files} 个\n\n")
        
        f.write(f"训练集 ({len(train_patients)}例, {train_file_count}个文件):\n")
        f.write(f"  正常: {train_normal}例, 异常: {train_abnormal}例\n")
        for key in sorted(train_patients):
            label = patient_info[key]['label']
            patient_id = patient_info[key]['patient_id']
            file_count = len(patient_info[key]['files'])
            f.write(f"  {label}/{patient_id} ({file_count}个文件)\n")
        
        f.write(f"\n测试集 ({len(test_patients)}例, {test_file_count}个文件):\n")
        f.write(f"  正常: {test_normal}例, 异常: {test_abnormal}例\n")
        for key in sorted(test_patients):
            label = patient_info[key]['label']
            patient_id = patient_info[key]['patient_id']
            file_count = len(patient_info[key]['files'])
            f.write(f"  {label}/{patient_id} ({file_count}个文件)\n")
        
        f.write(f"\n验证集 ({len(val_patients)}例, {val_file_count}个文件):\n")
        f.write(f"  正常: {val_normal}例, 异常: {val_abnormal}例\n")
        for key in sorted(val_patients):
            label = patient_info[key]['label']
            patient_id = patient_info[key]['patient_id']
            file_count = len(patient_info[key]['files'])
            f.write(f"  {label}/{patient_id} ({file_count}个文件)\n")
    
    print(f"\n✓ 划分信息已保存到: {split_info_file}")
    
    print("\n" + "="*60)
    print("数据集按病例划分完成!")
    print(f"输出目录: {os.path.abspath(output_base)}/")
    print("="*60)
    
    return True

if __name__ == "__main__":
    success = split_dataset_by_patient()
    if not success:
        exit(1)
