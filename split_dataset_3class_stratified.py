#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
三分类数据集划分脚本（病例级别 + 分层抽样）
===========================================================
铁律1: 病例级别划分（Patient-level）
  - 绝对不能把同一病人的不同帧分到不同集合
  - 避免数据泄露 (Data Leakage)

铁律2: 分层抽样 (Stratified Split)
  - 确保 Train/Val/Test 中三个类的比例保持一致
  - 正常 : 简单 : 复杂 = 1:1:1

数据规模:
  - 正常: 502例
  - 简单: 510例
  - 复杂: 500例
  - 总计: 1512例

划分比例: 6:2:2 (Train:Val:Test)
  - 训练集: 907例 (60%)
  - 验证集: 303例 (20%)
  - 测试集: 302例 (20%)
"""

import os
import shutil
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from collections import defaultdict

def build_patient_metadata():
    """
    扫描 datasets/heart 目录，构建病人元数据
    返回 DataFrame: columns=['patient_id', 'label', 'label_name', 'file_count']
    
    支持任意前缀的病人文件夹：_ 、=、+ 等
    """
    source_dir = 'datasets/heart 2'
    
    # 检查源目录
    if not os.path.exists(source_dir):
        print(f"❌ 源目录不存在: {source_dir}")
        return None
    
    # 三分类映射
    CLASS_MAPPING = {
        'normal717': 0,
        'simple718': 1,
        'complex702': 2
    }
    
    patient_data = []
    
    print("📂 正在扫描病人数据...")
    
    # 遍历每个类别目录
    for class_name, class_idx in CLASS_MAPPING.items():
        class_dir = os.path.join(source_dir, class_name)
        
        if not os.path.exists(class_dir):
            print(f"⚠️  目录不存在: {class_dir}，跳过")
            continue
        
        # 遍历该类别下的病人文件夹（忽略隐藏文件和非目录文件）
        # 支持任意前缀：_ 、=、+ 等
        patient_folders = [f for f in os.listdir(class_dir) 
                          if os.path.isdir(os.path.join(class_dir, f)) 
                          and not f.startswith('.')]
        
        print(f"  {class_name:8s}: 找到 {len(patient_folders):4d} 个病人文件夹")
        
        for patient_folder in patient_folders:
            patient_path = os.path.join(class_dir, patient_folder)
            
            # 计算该病人的文件数
            files = [f for f in os.listdir(patient_path) 
                    if f.lower().endswith(('.jpg', '.png', '.jpeg'))
                    and not f.startswith('.')]
            
            if files:
                patient_data.append({
                    'patient_id': f"{class_name}/{patient_folder}",
                    'label': class_idx,
                    'label_name': class_name,
                    'file_count': len(files),
                    'class_dir': class_name
                })
    
    df = pd.DataFrame(patient_data)
    return df

def stratified_split_patients(df):
    """
    使用分层抽样进行三层划分
    
    流程:
    1. 第一次: 6:4 划分，分出 Test (20%)，剩余 Train+Val (80%)
    2. 第二次: 3:1 划分，从 Train+Val (80%) 中分出 Train (60%) 和 Val (20%)
    
    参数:
        df: 包含 patient_id 和 label 的 DataFrame
    
    返回:
        train_df, val_df, test_df
    """
    print("\n🔀 开始分层抽样...")
    
    # 第一次划分: 分离出测试集 (20%)
    train_val_df, test_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df['label'],
        random_state=42
    )
    
    # 第二次划分: 从 train_val 中分离出验证集 (占总体20%)
    # 需要的比例: 20 / 80 = 0.25
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.25,
        stratify=train_val_df['label'],
        random_state=42
    )
    
    return train_df, val_df, test_df

def print_split_statistics(train_df, val_df, test_df):
    """打印划分统计信息"""
    
    print("\n" + "="*80)
    print("📊 病人级别划分统计")
    print("="*80)
    
    # 总统计
    total_patients = len(train_df) + len(val_df) + len(test_df)
    total_files = train_df['file_count'].sum() + val_df['file_count'].sum() + test_df['file_count'].sum()
    
    print(f"\n📈 总体统计:")
    print(f"  总病例数: {total_patients:5d} 例")
    print(f"  总文件数: {total_files:7d} 个")
    
    # 按集合统计
    for set_name, df_set in [('训练集', train_df), ('验证集', val_df), ('测试集', test_df)]:
        print(f"\n{set_name}:")
        print(f"  病例数: {len(df_set):5d} 例 ({len(df_set)/total_patients*100:5.1f}%)")
        print(f"  文件数: {df_set['file_count'].sum():7d} 个")
        
        # 按类别统计
        for class_name in ['normal717', 'simple718', 'complex702']:
            class_count = len(df_set[df_set['label_name'] == class_name])
            file_count = df_set[df_set['label_name'] == class_name]['file_count'].sum()
            print(f"    {class_name:8s}: {class_count:4d} 例 ({file_count:5d} 个文件)")
    
    # 验证分层比例
    print(f"\n✅ 分层抽样验证 (三分类比例):")
    for set_name, df_set in [('训练集', train_df), ('验证集', val_df), ('测试集', test_df)]:
        normal_pct = (df_set['label'] == 0).sum() / len(df_set) * 100
        simple_pct = (df_set['label'] == 1).sum() / len(df_set) * 100
        complex_pct = (df_set['label'] == 2).sum() / len(df_set) * 100
        print(f"  {set_name}: Normal={normal_pct:5.1f}%, Simple={simple_pct:5.1f}%, Complex={complex_pct:5.1f}%")
    
    print("="*80 + "\n")

def copy_patient_files(patient_list, output_base, set_name):
    """
    复制病人文件到输出目录
    
    参数:
        patient_list: DataFrame，包含要复制的病人
        output_base: 输出基目录
        set_name: 集合名称 (train/val/test)
    """
    source_dir = 'datasets/heart 2'
    
    print(f"📋 正在复制{set_name}数据...")
    
    total_files = patient_list['file_count'].sum()
    copied_files = 0
    
    for idx, row in patient_list.iterrows():
        class_name = row['class_dir']
        patient_folder = row['patient_id'].split('/')[1]
        
        src_patient_dir = os.path.join(source_dir, class_name, patient_folder)
        dst_patient_dir = os.path.join(output_base, set_name, class_name, patient_folder)
        
        # 创建目标病人文件夹
        os.makedirs(dst_patient_dir, exist_ok=True)
        
        # 复制该病人的所有文件
        for file in os.listdir(src_patient_dir):
            if file.lower().endswith(('.jpg', '.png', '.jpeg')) and not file.startswith('.'):
                src_file = os.path.join(src_patient_dir, file)
                dst_file = os.path.join(dst_patient_dir, file)
                shutil.copy2(src_file, dst_file)
                copied_files += 1
        
        # 显示进度
        if copied_files % 500 == 0 or copied_files == total_files:
            print(f"  {set_name}: 已复制 {copied_files}/{total_files} 个文件", end='\r')
    
    print(f"  {set_name}: 已复制 {copied_files}/{total_files} 个文件 ✓")
    return copied_files

def save_split_metadata(train_df, val_df, test_df, output_base):
    """保存划分元数据"""
    
    metadata_file = os.path.join(output_base, 'split_metadata.csv')
    
    # 添加集合标签
    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    
    train_df['split'] = 'train'
    val_df['split'] = 'val'
    test_df['split'] = 'test'
    
    # 合并并保存
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    full_df.to_csv(metadata_file, index=False)
    
    print(f"✓ 元数据已保存: {metadata_file}")
    
    # 保存文本版本的统计信息
    info_file = os.path.join(output_base, 'split_info.txt')
    with open(info_file, 'w', encoding='utf-8') as f:
        f.write("三分类数据集划分信息\n")
        f.write("="*80 + "\n\n")
        
        f.write("病人级别划分 + 分层抽样\n")
        f.write("-"*80 + "\n\n")
        
        total_patients = len(train_df) + len(val_df) + len(test_df)
        total_files = train_df['file_count'].sum() + val_df['file_count'].sum() + test_df['file_count'].sum()
        
        f.write(f"总病例数: {total_patients} 例\n")
        f.write(f"总文件数: {total_files} 个\n\n")
        
        f.write(f"训练集 ({len(train_df)} 例病人, {train_df['file_count'].sum()} 个文件):\n")
        f.write(f"  Normal:  {(train_df['label']==0).sum():4d} 例\n")
        f.write(f"  Simple:  {(train_df['label']==1).sum():4d} 例\n")
        f.write(f"  Complex: {(train_df['label']==2).sum():4d} 例\n\n")
        
        f.write(f"验证集 ({len(val_df)} 例病人, {val_df['file_count'].sum()} 个文件):\n")
        f.write(f"  Normal:  {(val_df['label']==0).sum():4d} 例\n")
        f.write(f"  Simple:  {(val_df['label']==1).sum():4d} 例\n")
        f.write(f"  Complex: {(val_df['label']==2).sum():4d} 例\n\n")
        
        f.write(f"测试集 ({len(test_df)} 例病人, {test_df['file_count'].sum()} 个文件):\n")
        f.write(f"  Normal:  {(test_df['label']==0).sum():4d} 例\n")
        f.write(f"  Simple:  {(test_df['label']==1).sum():4d} 例\n")
        f.write(f"  Complex: {(test_df['label']==2).sum():4d} 例\n\n")
        
        f.write("详细病人列表:\n")
        f.write("-"*80 + "\n\n")
        
        for set_name, df_set in [('训练集', train_df), ('验证集', val_df), ('测试集', test_df)]:
            f.write(f"\n{set_name}:\n")
            for idx, row in df_set.iterrows():
                f.write(f"  {row['patient_id']:30s} ({row['file_count']:3d} 文件)\n")
    
    print(f"✓ 划分信息已保存: {info_file}")

def main():
    print("\n" + "="*80)
    print("🔬 三分类数据集划分（病例级别 + 分层抽样）")
    print("="*80)
    
    # 第一步: 构建病人元数据
    df = build_patient_metadata()
    if df is None or len(df) == 0:
        print("❌ 无法读取病人数据")
        return False
    
    print(f"\n📊 原始数据:")
    print(f"  总病例数: {len(df)}")
    for class_name in ['normal717', 'simple718', 'complex702']:
        count = (df['label_name'] == class_name).sum()
        files = df[df['label_name'] == class_name]['file_count'].sum()
        print(f"    {class_name:8s}: {count:4d} 例 ({files:5d} 个文件)")
    
    # 第二步: 分层划分
    train_df, val_df, test_df = stratified_split_patients(df)
    
    # 第三步: 打印统计信息
    print_split_statistics(train_df, val_df, test_df)
    
    # 第四步: 创建输出目录并复制文件
    output_base = 'datasets/heart_split 2'
    os.makedirs(output_base, exist_ok=True)
    
    print("📁 开始复制文件到新目录...")
    copy_patient_files(train_df, output_base, 'train')
    copy_patient_files(val_df, output_base, 'val')
    copy_patient_files(test_df, output_base, 'test')
    
    # 第五步: 保存元数据
    save_split_metadata(train_df, val_df, test_df, output_base)
    
    # 最终总结
    print("\n" + "="*80)
    print("✅ 数据集划分完成！")
    print("="*80)
    print(f"输出目录: {os.path.abspath(output_base)}/")
    print("\n目录结构:")
    print(f"  {output_base}/")
    print(f"  ├── train/")
    print(f"  │   ├── normal/")
    print(f"  │   ├── simple/")
    print(f"  │   └── complex/")
    print(f"  ├── val/")
    print(f"  │   ├── normal/")
    print(f"  │   ├── simple/")
    print(f"  │   └── complex/")
    print(f"  ├── test/")
    print(f"  │   ├── normal/")
    print(f"  │   ├── simple/")
    print(f"  │   └── complex/")
    print(f"  ├── split_metadata.csv (详细病人列表)")
    print(f"  └── split_info.txt (统计信息)")
    print("="*80)
    
    return True

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)