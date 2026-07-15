import numpy as np
import os
import cv2
from pathlib import Path

# 输入路径
depth_npy = "depth_result/predictions.npy"
filename_npy = "depth_result/filenames.npy"
artifact_npy = "depth_result/predictions_artifact.npy"  # << 你的伪影模板

# 输出路径
rgb_output_dir = "depth_result/rgb_cleaned"
os.makedirs(rgb_output_dir, exist_ok=True)

# 加载预测深度和模板
depth_array = np.load(depth_npy)         # shape: (N, H, W)
file_names = np.load(filename_npy, allow_pickle=True)
artifact = np.load(artifact_npy)[0]      # shape: (H, W)

print(f"Loaded {len(depth_array)} depth maps and 1 artifact template.")

for idx, depth in enumerate(depth_array):
    base_name = Path(file_names[idx]).stem

    # 差分去条纹 + 裁剪为非负
    depth_clean = np.clip(depth - artifact, 0, None)

    # 百分位归一化
    vmin, vmax = np.percentile(depth_clean, 2), np.percentile(depth_clean, 98)
    norm = ((np.clip(depth_clean, vmin, vmax) - vmin) / (vmax - vmin) * 255).astype(np.uint8)
    # # 💡 加入动态范围限制
    # vmin, vmax = np.percentile(depth_clean, 2), np.percentile(depth_clean, 98)
    # if vmax - vmin < 1e-3:
    #     vmin, vmax = depth_clean.min(), depth_clean.max()

    depth_clip = np.clip(depth_clean, vmin, vmax)
    norm = ((depth_clip - vmin) / (vmax - vmin) * 255).astype(np.uint8)

    # 转为三通道 RGB
    rgb = cv2.merge([norm, norm, norm])

    # 保存
    save_path = os.path.join(rgb_output_dir, f"{base_name}.jpg")
    cv2.imwrite(save_path, rgb)
    print(f"✅ Saved cleaned RGB: {base_name}.jpg")

print("✅ All RGB depth maps cleaned and saved.")
