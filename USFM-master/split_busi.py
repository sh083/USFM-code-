import os
import random
import shutil

def split_dataset(
    src_dir,       # 源目录：BUSI_with_GT
    dst_dir,       # 目标目录：datasets/Cls/BUSI
    train_ratio=0.7,
    val_ratio=0.15,
    seed=42
):
    random.seed(seed)

    # 确认类别子文件夹
    classes = [d for d in os.listdir(src_dir) if os.path.isdir(os.path.join(src_dir, d))]
    print("Found classes:", classes)

    for cls in classes:
        cls_src = os.path.join(src_dir, cls)
        images = [f for f in os.listdir(cls_src) if f.lower().endswith(('.png','.jpg','.jpeg'))]
        random.shuffle(images)

        n_total = len(images)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        n_test = n_total - n_train - n_val

        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train+n_val]
        test_imgs = images[n_train+n_val:]

        for subset, subset_imgs in zip(
            ["train", "val", "test"],
            [train_imgs, val_imgs, test_imgs]
        ):
            subset_dir = os.path.join(dst_dir, subset, cls)
            os.makedirs(subset_dir, exist_ok=True)
            for fname in subset_imgs:
                shutil.copy2(os.path.join(cls_src, fname), os.path.join(subset_dir, fname))

        print(f"{cls}: train={len(train_imgs)}, val={len(val_imgs)}, test={len(test_imgs)}")

if __name__ == "__main__":
    # 修改为你的实际路径
    src = "/home/guozhong/mydirectory/USFM-master/datasets/BUSI_with_GT"
    dst = "/home/guozhong/mydirectory/USFM-master/datasets/Cls/BUSI"

    split_dataset(src, dst, train_ratio=0.7, val_ratio=0.15, seed=1234)
