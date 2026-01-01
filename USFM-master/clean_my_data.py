import cv2
import numpy as np
import os

# ================= 配置区域 =================

# 1. 设置您的具体输入文件夹路径
# 注意：路径中有空格在 Python 中通常没问题，确保路径准确即可
INPUT_DIR = '/home/data/t180639/mydirectory/USFM-master/datasets/heart/test zhaixiaomeng/'

# 2. 设置输出文件夹路径 (为了安全起见，建议保存到新文件夹，不要覆盖原图)
# 这里自动在原文件夹名后加上 "_cleaned"
OUTPUT_DIR = INPUT_DIR.rstrip('/') + '_cleaned/'

# 3. 裁剪参数：顶部裁剪比例 (0.13 表示切掉顶部 13% 的高度，用于去除黑色信息栏)
CROP_TOP_RATIO = 0.13

# 4. 修复参数：高亮阈值 (0-255，越高表示只识别越亮的部分)
# 建议设置在 230-245 之间。太低会误伤组织，太高可能擦不干净箭头。
Identify_Threshold = 235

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
        # 计算要切除的高度
        crop_h = int(h * CROP_TOP_RATIO)
        # 执行裁剪操作：保留从 crop_h 开始到底部的区域
        cropped_img = img[crop_h:h, 0:w]

        # --- 3. 自动修复高亮标记 (Inpainting) ---
        # 转换为灰度图用于分析亮度
        gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)

        # 创建掩膜 (Mask)：提取亮度大于阈值的区域 (即箭头、文字)
        _, mask = cv2.threshold(gray, Identify_Threshold, 255, cv2.THRESH_BINARY)

        # 膨胀掩膜：让识别区域稍微扩大一点点，确保完全覆盖边缘
        kernel = np.ones((3,3), np.uint8)
        mask_dilated = cv2.dilate(mask, kernel, iterations=1)

        # 执行修复：使用 Telea 算法根据周围像素填补被遮挡区域
        # radius=3 表示参考周围 3 个像素的范围
        cleaned_img = cv2.inpaint(cropped_img, mask_dilated, 3, cv2.INPAINT_TELEA)

        # --- 4. 保存处理后的图像 ---
        # 为了防止文件名冲突或便于识别，可以在文件名前加前缀，这里保持原名
        output_path = os.path.join(OUTPUT_DIR, filename)
        cv2.imwrite(output_path, cleaned_img)
        
        count += 1
        print(f"[{count}/{len(files)}] 已处理并保存: {filename}")

    print(f"\n任务完成！共处理 {count} 张图像。")
    print(f"干净的图像保存在: {OUTPUT_DIR}")

if __name__ == '__main__':
    # 运行主函数
    try:
        run_cleaning_pipeline()
    except FileNotFoundError as e:
        print(f"\n路径错误: {e}")
        print("请仔细检查您的 INPUT_DIR 路径是否存在。")
    except Exception as e:
        print(f"\n发生未知错误: {e}")