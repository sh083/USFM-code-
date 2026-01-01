import cv2
import numpy as np
import os

# ================= 配置区域 =================

# 1. 输入和输出路径 (请根据您的实际情况修改)
INPUT_DIR = './datasets/heart/test zhaixiaomeng/'
OUTPUT_DIR = './datasets/heart/test zhaixiaomeng_color_cleaned/'

# 2. 顶部裁剪比例 (保持不变，用于去除黑色信息栏)
CROP_TOP_RATIO = 0.13

# ================= 核心算法：颜色阈值定义 (HSV空间) =================

# --- A. 定义“黄色数据”的颜色范围 ---
# Hue(色相): 20-40 是典型的黄色范围
# Saturation(饱和度): > 100 确保是鲜艳的黄色
# Value(明度): > 100 确保是明亮的黄色
LOWER_YELLOW = np.array([20, 100, 100])
UPPER_YELLOW = np.array([40, 255, 255])

# --- B. 定义“白色标记”的颜色范围 ---
# Hue: 0-180 (全色相，因为白色不看色相)
# Saturation: < 30 (极低饱和度，确保是黑白灰，避开彩色)
# Value: > 220 (极高明度，确保是纯白色，避开灰色组织)
LOWER_WHITE = np.array([0, 0, 220])
UPPER_WHITE = np.array([180, 30, 255])

# ================= 主逻辑区域 =================

def run_color_sensitive_cleaning():
    # 1. 准备输出目录
    if not os.path.exists(INPUT_DIR):
        print(f"❌ 错误：找不到输入目录: {INPUT_DIR}")
        return
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"已创建输出目录: {OUTPUT_DIR}")

    # 2. 获取所有图片文件
    image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    if not image_files:
        print("⚠️ 警告：目录下没有找到图片文件。")
        return

    print(f"开始处理 {len(image_files)} 张图像 (颜色敏感模式)...\n")
    count = 0

    for filename in image_files:
        file_path = os.path.join(INPUT_DIR, filename)
        img = cv2.imread(file_path)
        if img is None: continue
            
        h, w, _ = img.shape

        # --- 步骤 1: 裁剪顶部元数据栏 ---
        crop_h = int(h * CROP_TOP_RATIO)
        cropped_img = img[crop_h:h, 0:w]

        # --- 步骤 2: 转换到 HSV 颜色空间 ---
        hsv = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2HSV)

        # --- 步骤 3: 创建颜色掩膜 ---
        # A. 创建黄色掩膜 (针对右下角数据)
        mask_yellow = cv2.inRange(hsv, LOWER_YELLOW, UPPER_YELLOW)
        
        # B. 创建白色标记掩膜 (针对箭头、测量线、LCCA文字)
        mask_white = cv2.inRange(hsv, LOWER_WHITE, UPPER_WHITE)
        
        # C. 合并两个掩膜 (我们要擦除的是黄色 OR 白色的部分)
        combined_mask = cv2.bitwise_or(mask_yellow, mask_white)

        # --- 步骤 4: 掩膜优化 ---
        # 稍微膨胀一点，确保覆盖物边缘被清理干净
        kernel = np.ones((3, 3), np.uint8)
        mask_dilated = cv2.dilate(combined_mask, kernel, iterations=1)

        # --- 步骤 5: 执行修复 (Inpainting) ---
        # 使用合并后的掩膜进行修复
        cleaned_img = cv2.inpaint(cropped_img, mask_dilated, 5, cv2.INPAINT_TELEA)

        # --- 6. 保存结果 ---
        # 强制保存为 .jpg
        save_name = os.path.splitext(filename)[0] + ".jpg"
        output_path = os.path.join(OUTPUT_DIR, save_name)
        cv2.imwrite(output_path, cleaned_img)
        
        count += 1
        print(f"[{count}/{len(image_files)}] 已处理: {filename}")

    print(f"\n🎉 任务完成！共处理 {count} 张图像。")
    print(f"请检查输出目录: {OUTPUT_DIR}")
    print("提示：此算法通过识别特定颜色(黄/白)来工作，应能完美保留彩色血流区域。")

if __name__ == '__main__':
    run_color_sensitive_cleaning()