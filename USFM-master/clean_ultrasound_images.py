#!/usr/bin/env python3
"""
超声图像智能清洗工具
用于去除超声图像中的标志、测量线、文字等干扰信息
适用于胎儿心脏超声图像预处理
"""

import cv2
import numpy as np
from pathlib import Path
import os
from tqdm import tqdm
import shutil

class UltrasoundImageCleaner:
    """超声图像清洗器"""
    
    def __init__(self, aggressive_mode=False):
        """
        初始化清洗器
        
        Args:
            aggressive_mode: 是否使用激进模式（更强的清洗，但可能损失图像细节）
        """
        self.aggressive_mode = aggressive_mode
        
    def detect_text_regions(self, image):
        """检测图像中的文字区域（通常在边缘）"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # 检测高亮区域（文字通常是白色或亮色）
        _, bright = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        
        return bright
    
    def detect_measurement_lines(self, image):
        """检测测量线（通常是直线或十字标记）"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # 使用 Canny 边缘检测
        edges = cv2.Canny(gray, 50, 150)
        
        # 使用霍夫变换检测直线
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, 
                                minLineLength=50, maxLineGap=10)
        
        # 创建线条掩码
        line_mask = np.zeros_like(gray)
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(line_mask, (x1, y1), (x2, y2), 255, 3)
        
        return line_mask
    
    def remove_border_artifacts(self, image, border_percent=0.05):
        """
        去除图像边缘的标注信息
        
        Args:
            border_percent: 边缘区域占比（默认5%）
        """
        h, w = image.shape[:2]
        border_h = int(h * border_percent)
        border_w = int(w * border_percent)
        
        # 创建掩码，保留中心区域
        mask = np.ones((h, w), dtype=np.uint8) * 255
        
        # 上下左右边缘设为黑色
        mask[:border_h, :] = 0
        mask[-border_h:, :] = 0
        mask[:, :border_w] = 0
        mask[:, -border_w:] = 0
        
        # 应用掩码
        if len(image.shape) == 3:
            result = cv2.bitwise_and(image, image, mask=mask)
        else:
            result = cv2.bitwise_and(image, image, mask=mask)
            
        return result
    
    def clean_by_color_range(self, image):
        """基于颜色范围清理（去除非超声图像部分）"""
        if len(image.shape) == 2:
            # 灰度图
            return image
        
        # 转换到 HSV 空间
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # 超声图像通常是灰色调，去除彩色标注
        # 保留低饱和度区域（真实超声图像）
        lower = np.array([0, 0, 20])
        upper = np.array([180, 50, 255])
        
        mask = cv2.inRange(hsv, lower, upper)
        
        result = cv2.bitwise_and(image, image, mask=mask)
        
        return result
    
    def remove_small_components(self, image, min_size=100):
        """去除小的连通组件（通常是噪声或小标记）"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # 二值化
        _, binary = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
        
        # 查找连通组件
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        
        # 创建清洁掩码
        clean_mask = np.zeros_like(gray)
        
        # 保留大的连通组件
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_size:
                clean_mask[labels == i] = 255
        
        # 应用掩码
        if len(image.shape) == 3:
            result = cv2.bitwise_and(image, image, mask=clean_mask)
        else:
            result = cv2.bitwise_and(image, image, mask=clean_mask)
            
        return result
    
    def find_ultrasound_sector(self, image):
        """
        定位超声扇形区域（超声图像的有效区域通常是扇形或扇形）
        这是最核心的方法
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # 应用阈值找到有内容的区域
        _, thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
        
        # 形态学操作，连接相邻区域
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # 查找最大轮廓（通常是超声扇形区域）
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return image
        
        # 找到最大轮廓
        largest_contour = max(contours, key=cv2.contourArea)
        
        # 创建掩码
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [largest_contour], -1, 255, -1)
        
        # 稍微膨胀掩码，避免切掉边缘
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.dilate(mask, kernel, iterations=2)
        
        # 应用掩码
        if len(image.shape) == 3:
            result = cv2.bitwise_and(image, image, mask=mask)
        else:
            result = cv2.bitwise_and(image, image, mask=mask)
            
        return result
    
    def clean_image(self, image_path, output_path=None, visualize=False):
        """
        清洗单张图像
        
        Args:
            image_path: 输入图像路径
            output_path: 输出图像路径（如果为None，则覆盖原图）
            visualize: 是否生成可视化对比图
        
        Returns:
            成功返回True，失败返回False
        """
        try:
            # 读取图像
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"❌ 无法读取图像: {image_path}")
                return False
            
            original = image.copy()
            
            # 步骤1: 基于颜色清理（去除彩色标注）
            cleaned = self.clean_by_color_range(image)
            
            # 步骤2: 定位超声有效区域（核心步骤）
            cleaned = self.find_ultrasound_sector(cleaned)
            
            # 步骤3: 去除边缘区域
            cleaned = self.remove_border_artifacts(cleaned, border_percent=0.03)
            
            # 如果是激进模式，额外处理
            if self.aggressive_mode:
                # 去除小组件
                cleaned = self.remove_small_components(cleaned, min_size=200)
            
            # 保存结果
            if output_path is None:
                output_path = image_path
            
            cv2.imwrite(str(output_path), cleaned)
            
            # 生成对比图
            if visualize:
                vis_path = str(output_path).replace('.jpg', '_comparison.jpg').replace('.png', '_comparison.png')
                comparison = np.hstack([original, cleaned])
                cv2.imwrite(vis_path, comparison)
            
            return True
            
        except Exception as e:
            print(f"❌ 处理图像失败 {image_path}: {str(e)}")
            return False
    
    def clean_directory(self, input_dir, output_dir=None, backup=True, visualize_samples=3):
        """
        批量清洗文件夹中的所有图像
        
        Args:
            input_dir: 输入文件夹路径
            output_dir: 输出文件夹路径（如果为None，则在原位置创建cleaned子文件夹）
            backup: 是否备份原始图像
            visualize_samples: 生成多少张对比图（用于验证效果）
        """
        input_path = Path(input_dir)
        
        if not input_path.exists():
            print(f"❌ 输入目录不存在: {input_dir}")
            return
        
        # 设置输出目录
        if output_dir is None:
            output_path = input_path / 'cleaned'
        else:
            output_path = Path(output_dir)
        
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 备份原始文件
        if backup:
            backup_path = input_path / 'original_backup'
            backup_path.mkdir(exist_ok=True)
            print(f"📦 备份原始文件到: {backup_path}")
        
        # 获取所有图像文件
        image_files = list(input_path.glob('*.jpg')) + \
                     list(input_path.glob('*.jpeg')) + \
                     list(input_path.glob('*.png')) + \
                     list(input_path.glob('*.JPG')) + \
                     list(input_path.glob('*.JPEG')) + \
                     list(input_path.glob('*.PNG'))
        
        print(f"\n🔍 找到 {len(image_files)} 张图像")
        print(f"📂 输出目录: {output_path}")
        print(f"⚙️  清洗模式: {'激进' if self.aggressive_mode else '标准'}")
        print("\n开始处理...\n")
        
        success_count = 0
        
        # 处理每张图像
        for idx, img_file in enumerate(tqdm(image_files, desc="清洗进度")):
            # 备份
            if backup:
                backup_file = backup_path / img_file.name
                if not backup_file.exists():
                    shutil.copy2(img_file, backup_file)
            
            # 清洗
            output_file = output_path / img_file.name
            visualize = (idx < visualize_samples)  # 前几张生成对比图
            
            if self.clean_image(img_file, output_file, visualize=visualize):
                success_count += 1
        
        print(f"\n✅ 完成！成功处理 {success_count}/{len(image_files)} 张图像")
        print(f"📁 清洗后的图像保存在: {output_path}")
        
        if backup:
            print(f"📦 原始图像备份在: {backup_path}")
        
        if visualize_samples > 0:
            print(f"🔍 前 {min(visualize_samples, len(image_files))} 张图像的对比图已生成")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='超声图像智能清洗工具')
    parser.add_argument('input_dir', type=str, help='输入图像文件夹路径')
    parser.add_argument('--output', '-o', type=str, default=None, 
                       help='输出文件夹路径（默认：输入文件夹/cleaned）')
    parser.add_argument('--aggressive', '-a', action='store_true', 
                       help='使用激进清洗模式（更强的清洗效果）')
    parser.add_argument('--no-backup', action='store_true', 
                       help='不备份原始图像')
    parser.add_argument('--visualize', '-v', type=int, default=3, 
                       help='生成对比图的数量（默认：3）')
    
    args = parser.parse_args()
    
    # 创建清洗器
    cleaner = UltrasoundImageCleaner(aggressive_mode=args.aggressive)
    
    # 执行清洗
    cleaner.clean_directory(
        input_dir=args.input_dir,
        output_dir=args.output,
        backup=not args.no_backup,
        visualize_samples=args.visualize
    )

if __name__ == '__main__':
    main()
