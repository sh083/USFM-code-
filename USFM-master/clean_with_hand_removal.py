import cv2
import numpy as np
import os

# ================= 配置区域 =================

# 1. 输入文件夹路径
INPUT_DIR = '/home/data/t180639/mydirectory/USFM-master/datasets/heart/test zhaixiaomeng/'

# 2. 输出文件夹路径
OUTPUT_DIR = INPUT_DIR.rstrip('/') + '_cleaned/'

# 3. 裁剪参数：顶部裁剪比例
# 保持 0.13 不变，用于切除顶部的黑色信息栏
CROP_TOP_RATIO = 0.13

# 4. 【关键修改】高亮阈值
# 稍微调低一点，确保能捕捉到小手边缘的抗锯齿像素
# 之前是 235，现在改为 225
Identify_Threshold = 225

# ================= 主逻辑区域 =================

def run_cleaning_pipeline():
    # 如果输出目录不存在，则创建
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"已创建输出目录: {OUTPUT_DIR}")

    # 获取目录下所有支持的图像文件
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif')
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_extensions)]
    
    if not files:
        print(f"错误：在 {INPUT_DIR} 中没有找到图像文件。请检查路径是否正确。")
        return

    print(f"找到 {len(files)} 张图像，开始处理...\n")
    count = 0

    for filename in files:
        file_path = os.path.join(INPUT_DIR, filename)
        
        # --- 1. 读取图像 ---
        img = cv2.imread(file_path)
        if img is None:
            print(f"警告：无法读取文件 {filename}，跳过。")
            continue
            
        h, w, _ = img.shape

        # --- 2. 裁剪顶部元数据栏 (Cropping) ---
        crop_h = int(h * CROP_TOP_RATIO)
        cropped_img = img[crop_h:h, 0:w]

        # --- 3. 自动修复高亮标记 (Inpainting) ---
        # 转换为灰度图
        gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)

        # 创建掩膜 (Mask)
        _, mask = cv2.threshold(gray, Identify_Threshold, 255, cv2.THRESH_BINARY)

        # 【关键修改】增强膨胀力度 (专门针对小手)
        # 之前的 kernel 是 (3,3)，现在改为 (5,5) -> 让选区更粗
        # 之前的 iterations 是 1，现在改为 2 -> 进一步扩大范围
        # 这样可以确保整个"小手"都被 Mask 盖住，不会留下轮廓
        kernel = np.ones((5,5), np.uint8)
        mask_dilated = cv2.dilate(mask, kernel, iterations=2)

        # 执行修复
        # radius 改为 5，参考范围更大，填充更自然
        cleaned_img = cv2.inpaint(cropped_img, mask_dilated, 5, cv2.INPAINT_TELEA)

        # --- 4. 保存 ---
        output_path = os.path.join(OUTPUT_DIR, filename)
        cv2.imwrite(output_path, cleaned_img)
        
        count += 1
        print(f"[{count}/{len(files)}] 已处理: {filename}")

    print(f"\n任务完成！共处理 {count} 张图像。")
    print(f"干净的图像保存在: {OUTPUT_DIR}")

if __name__ == '__main__':
    try:
        run_cleaning_pipeline()
    except Exception as e:
        print(f"\n发生错误: {e}")