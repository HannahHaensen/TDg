import numpy as np
import os
import cv2

# 输入路径
npy_path = "depth_result/predictions.npy"
name_path = "depth_result/filenames.npy"

# 输出路径
rgb_output_dir = "depth_result/rgb_depth"
os.makedirs(rgb_output_dir, exist_ok=True)

# 加载数据
depth_array = np.load(npy_path)  # shape: (N, H, W)
file_names = np.load(name_path, allow_pickle=True)

print(f"Loaded {len(depth_array)} depth maps.")

for idx, depth in enumerate(depth_array):
    base_name = os.path.splitext(file_names[idx])[0]

    # 归一化到 0–255
    norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
    norm = norm.astype(np.uint8)

    # 扩展为 3 通道 RGB（R=G=B）
    rgb = cv2.merge([norm, norm, norm])

    # 保存
    rgb_path = os.path.join(rgb_output_dir, f"{base_name}.png")
    cv2.imwrite(rgb_path, rgb)

    print(f"✅ Saved: {base_name}.png (RGB depth)")

print("✅ All RGB depth maps generated.")

