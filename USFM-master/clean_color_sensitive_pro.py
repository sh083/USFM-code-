import cv2
import numpy as np
import os

# ================= 配置区域 =================

# 1. 输入和输出路径
# 建议使用相对路径，确保您在 USFM-master 目录下运行
INPUT_DIR = './datasets/heart/test zhaixiaomeng/'
OUTPUT_DIR = './datasets/heart/test zhaixiaomeng_final_cleaned/'

# 2. 顶部裁剪比例 (0.13 = 切除顶部 13%)
CROP_TOP_RATIO = 0.13

# ================= 核心算法：HSV 阈值定义 =================

# --- A. 黄色数据范围 (保持不变，效果很好) ---
# Hue(色相): 20-40, Saturation(饱和度): > 100, Value(明度): > 100
LOWER_YELLOW = np.array([20, 100, 100])
UPPER_YELLOW = np.array([40, 255, 255])

# --- B. 白色/灰色标记范围 (针对小手、箭头、测量线) ---
# 改进点：
# 1. Saturation (S): < 25 (非常严格，确保不包含任何彩色血流信息)
# 2. Value (V): > 180 (放宽下限，之前是220。这能捕捉到小手边缘的半透明像素)
LOWER_WHITE = np.array([0, 0, 180])
UPPER_WHITE = np.array([180, 25, 255])

# ================= 主逻辑区域 =================

def run_pro_cleaning():
    # 1. 准备目录
    if not os.path.exists(INPUT_DIR):
        print(f"❌ 错误：找不到输入目录: {INPUT_DIR}")
        return
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"已创建输出目录: {OUTPUT_DIR}")

    # 2. 获取图片
    image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    if not image_files:
        print("⚠️ 警告：目录下没有图片。")
        return

    print(f"🚀 开始处理 {len(image_files)} 张图像 (Pro 增强版)...")
    count = 0

    for filename in image_files:
        file_path = os.path.join(INPUT_DIR, filename)
        img = cv2.imread(file_path)
        if img is None: continue
            
        h, w, _ = img.shape

        # --- 步骤 1: 裁剪顶部 ---
        crop_h = int(h * CROP_TOP_RATIO)
        cropped_img = img[crop_h:h, 0:w]

        # --- 步骤 2: HSV 转换 ---
        hsv = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2HSV)

        # --- 步骤 3: 生成基础掩膜 ---
        mask_yellow = cv2.inRange(hsv, LOWER_YELLOW, UPPER_YELLOW)
        mask_white = cv2.inRange(hsv, LOWER_WHITE, UPPER_WHITE)

        # --- 步骤 4: 针对"小手"的特殊强化 (关键步骤) ---
        
        # A. 定义形态学核
        kernel_small = np.ones((3, 3), np.uint8) # 小核
        kernel_large = np.ones((5, 5), np.uint8) # 大核

        # B. 处理白色掩膜 (小手在这里)
        # B1. 闭运算 (Morphological Close): 填补小手图标内部可能存在的黑色空洞
        mask_white_closed = cv2.morphologyEx(mask_white, cv2.MORPH_CLOSE, kernel_large)
        
        # B2. 强力膨胀 (Dilate): 让掩膜向外扩张，吃掉边缘的模糊痕迹
        # iterations=2 意味着扩张两圈，确保完全覆盖小手边缘
        mask_white_dilated = cv2.dilate(mask_white_closed, kernel_small, iterations=2)

        # C. 处理黄色掩膜 (文字较细，只需轻微膨胀)
        mask_yellow_dilated = cv2.dilate(mask_yellow, kernel_small, iterations=1)

        # --- 步骤 5: 合并掩膜 ---
        # 最终掩膜 = 膨胀后的黄色 + 强力膨胀后的白色
        combined_mask = cv2.bitwise_or(mask_yellow_dilated, mask_white_dilated)

        # --- 步骤 6: 修复 ---
        # radius=5 保证大面积修复时的平滑度
        cleaned_img = cv2.inpaint(cropped_img, combined_mask, 5, cv2.INPAINT_TELEA)

        # --- 保存 ---
        save_name = os.path.splitext(filename)[0] + ".jpg"
        output_path = os.path.join(OUTPUT_DIR, save_name)
        cv2.imwrite(output_path, cleaned_img)
        
        count += 1
        print(f"[{count}/{len(image_files)}] ✅ 已深度清洗: {filename}")

    print(f"\n🎉 全部完成！请检查: {OUTPUT_DIR}")
    print("💡 说明: 白色标记(含小手)进行了2次膨胀处理，应无残留。彩色血流区已通过饱和度过滤保护。")

if __name__ == '__main__':
    run_pro_cleaning()