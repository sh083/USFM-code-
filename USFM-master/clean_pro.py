import cv2
import numpy as np
import os

# ================= 配置区域 =================

INPUT_DIR = '/home/data/t180639/mydirectory/USFM-master/datasets/heart/test zhaixiaomeng/'
OUTPUT_DIR = INPUT_DIR.rstrip('/') + '_pro_cleaned/'

# 1. 裁剪参数 (保持不变)
CROP_TOP_RATIO = 0.13

# 2. 阈值参数 (可以更激进地调低，因为我们后面有面积筛选保护)
# 之前是 225，现在建议 180-200，这样能抓住边缘的灰色痕迹
Identify_Threshold = 190

# 3. 面积筛选阈值 (关键参数)
# 如果一个白色块的像素数超过这个值，程序就认为它是"人体组织"而不是"文字"，不进行擦除。
# 这种机制保护了心脏结构，允许我们使用更低的 Identify_Threshold
MAX_ARTIFACT_AREA = 600  # 约 25x25 像素的块，文字通常小于这个值

# ================= 主逻辑区域 =================

def run_advanced_cleaning():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"已创建输出目录: {OUTPUT_DIR}")

    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif')
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_extensions)]
    
    if not files:
        print(f"错误：未找到文件。")
        return

    print(f"开始处理 {len(files)} 张图像 (Pro模式)...")
    count = 0

    for filename in files:
        file_path = os.path.join(INPUT_DIR, filename)
        img = cv2.imread(file_path)
        if img is None: continue
            
        h, w, _ = img.shape

        # --- 1. 裁剪 ---
        crop_h = int(h * CROP_TOP_RATIO)
        cropped_img = img[crop_h:h, 0:w]
        
        # --- 2. 智能掩膜生成 ---
        # 步骤A: 转换为灰度
        gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
        
        # 步骤B: 高斯模糊 (关键！让文字边缘变粗，更容易被捕捉)
        # (5,5) 是模糊核大小
        blurred_gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 步骤C: 阈值提取 (使用更低的阈值抓取淡灰色边缘)
        _, mask = cv2.threshold(blurred_gray, Identify_Threshold, 255, cv2.THRESH_BINARY)
        
        # 步骤D: 面积筛选 (保护心脏结构)
        # 寻找所有白色的连通块
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 创建一个纯黑的新掩膜，只把符合条件的"小块"画上去
        final_mask = np.zeros_like(mask)
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # 只有当面积小于设定值时（认为是文字/光标），才保留在掩膜里
            # 大于设定值的（认为是心脏组织），忽略掉
            if area < MAX_ARTIFACT_AREA:
                cv2.drawContours(final_mask, [cnt], -1, 255, -1)
        
        # --- 3. 形态学优化 ---
        # 闭运算：把文字中间可能断裂的地方连起来
        kernel_close = np.ones((3,3), np.uint8)
        mask_closed = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel_close)
        
        # 膨胀：再次稍微扩大一点，确保边缘覆盖完全
        # 因为前面用了模糊，这里的膨胀可以小一点，iter=1 就够了
        mask_final = cv2.dilate(mask_closed, kernel_close, iterations=1)

        # --- 4. 修复 ---
        # radius=5 保持较大的参考半径，避免模糊
        cleaned_img = cv2.inpaint(cropped_img, mask_final, 5, cv2.INPAINT_TELEA)

        # --- 5. 保存 ---
        output_path = os.path.join(OUTPUT_DIR, filename)
        cv2.imwrite(output_path, cleaned_img)
        count += 1
        print(f"[{count}/{len(files)}] 已处理: {filename}")

    print(f"\n任务完成！\n请检查: {OUTPUT_DIR}")
    print("提示：如果心脏的高亮部分被误删，请调大 MAX_ARTIFACT_AREA 参数。")
    print("提示：如果还有残留痕迹，请调低 Identify_Threshold 参数。")

if __name__ == '__main__':
    try:
        run_advanced_cleaning()
    except Exception as e:
        print(f"\n发生错误: {e}")