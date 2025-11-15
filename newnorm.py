<<<<<<< HEAD
import cv2
import numpy as np
import os


def thermal_histogram_normalization(I, Nbin=60):
    """
    应用直方图归一化处理，支持单通道灰度图和RGB图像
    对于灰度图，直接处理；对于RGB图，只处理Y通道
    """
    # 检查输入图像通道数
    if len(I.shape) == 2:
        # 灰度图像 - 直接处理
        y = I.astype(np.float32)
        is_gray = True
    else:
        # RGB图像 - 转换到YUV并分离通道
        I_bgr = cv2.cvtColor(I, cv2.COLOR_RGB2BGR)
        I_yuv = cv2.cvtColor(I_bgr, cv2.COLOR_BGR2YUV)
        y, u, v = cv2.split(I_yuv)
        y = y.astype(np.float32)
        is_gray = False

    # 计算直方图和统计量
    all_pixels = y.flatten()
    tmin = all_pixels.min()
    tmax = all_pixels.max()

    # 避免除零错误
    if tmax - tmin < 1e-8:
        return I

    bin_edges = np.linspace(tmin, tmax, Nbin + 1)
    hist, _ = np.histogram(all_pixels, bins=bin_edges)
    total = hist.sum()

    alpha = hist / total
    new_bin_offsets = np.concatenate([[0], np.cumsum(alpha)[:-1]])

    # 应用直方图重映射
    y_new = np.zeros_like(y, dtype=np.float32)

    for i in range(Nbin):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]
        mask = (y >= lower) & (y < upper)
        if not np.any(mask):
            continue
        bin_width = upper - lower
        scale = alpha[i]
        offset = new_bin_offsets[i]
        y_new[mask] = scale * (y[mask] - lower) / (bin_width + 1e-8) + offset

    # 转换到0-255范围并应用CLAHE
    y_new = (y_new * 255).clip(0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(16, 16))
    y_new = clahe.apply(y_new)

    if is_gray:
        # 灰度图像直接返回
        return y_new
    else:
        # RGB图像合并通道并转换回RGB
        yuv_new = cv2.merge([y_new, u, v])
        I_bgr_out = cv2.cvtColor(yuv_new, cv2.COLOR_YUV2BGR)
        I_rgb_out = cv2.cvtColor(I_bgr_out, cv2.COLOR_BGR2RGB)
        return I_rgb_out


# --- 配置 ---
root_input_dir = './thermal'
root_output_dir = './output'

# --- 处理所有图像 ---
for dirpath, _, filenames in os.walk(root_input_dir):
    for filename in filenames:
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            continue

        input_path = os.path.join(dirpath, filename)
        relative_path = os.path.relpath(input_path, root_input_dir)
        output_path = os.path.join(root_output_dir, relative_path)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # 读取图像（保持原始通道数）
        img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"警告: 无法读取图像 {input_path}")
            continue

        # 处理不同通道数的图像
        if len(img.shape) == 2:
            # 灰度图像 - 直接处理
            processed_img = thermal_histogram_normalization(img)
            # 灰度图保存为单通道
            cv2.imwrite(output_path, processed_img)

        elif len(img.shape) == 3:
            # RGB图像 - 转换到RGB格式后处理
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_new_rgb = thermal_histogram_normalization(img_rgb)
            img_new_bgr = cv2.cvtColor(img_new_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(output_path, img_new_bgr)

        else:
            print(f"警告: 不支持的图像通道数 {input_path}")
            continue

=======
import cv2
import numpy as np
import os


def thermal_histogram_normalization(I, Nbin=60):
    """
    应用直方图归一化处理，支持单通道灰度图和RGB图像
    对于灰度图，直接处理；对于RGB图，只处理Y通道
    """
    # 检查输入图像通道数
    if len(I.shape) == 2:
        # 灰度图像 - 直接处理
        y = I.astype(np.float32)
        is_gray = True
    else:
        # RGB图像 - 转换到YUV并分离通道
        I_bgr = cv2.cvtColor(I, cv2.COLOR_RGB2BGR)
        I_yuv = cv2.cvtColor(I_bgr, cv2.COLOR_BGR2YUV)
        y, u, v = cv2.split(I_yuv)
        y = y.astype(np.float32)
        is_gray = False

    # 计算直方图和统计量
    all_pixels = y.flatten()
    tmin = all_pixels.min()
    tmax = all_pixels.max()

    # 避免除零错误
    if tmax - tmin < 1e-8:
        return I

    bin_edges = np.linspace(tmin, tmax, Nbin + 1)
    hist, _ = np.histogram(all_pixels, bins=bin_edges)
    total = hist.sum()

    alpha = hist / total
    new_bin_offsets = np.concatenate([[0], np.cumsum(alpha)[:-1]])

    # 应用直方图重映射
    y_new = np.zeros_like(y, dtype=np.float32)

    for i in range(Nbin):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]
        mask = (y >= lower) & (y < upper)
        if not np.any(mask):
            continue
        bin_width = upper - lower
        scale = alpha[i]
        offset = new_bin_offsets[i]
        y_new[mask] = scale * (y[mask] - lower) / (bin_width + 1e-8) + offset

    # 转换到0-255范围并应用CLAHE
    y_new = (y_new * 255).clip(0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(16, 16))
    y_new = clahe.apply(y_new)

    if is_gray:
        # 灰度图像直接返回
        return y_new
    else:
        # RGB图像合并通道并转换回RGB
        yuv_new = cv2.merge([y_new, u, v])
        I_bgr_out = cv2.cvtColor(yuv_new, cv2.COLOR_YUV2BGR)
        I_rgb_out = cv2.cvtColor(I_bgr_out, cv2.COLOR_BGR2RGB)
        return I_rgb_out


# --- 配置 ---
root_input_dir = './thermal'
root_output_dir = './output'

# --- 处理所有图像 ---
for dirpath, _, filenames in os.walk(root_input_dir):
    for filename in filenames:
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            continue

        input_path = os.path.join(dirpath, filename)
        relative_path = os.path.relpath(input_path, root_input_dir)
        output_path = os.path.join(root_output_dir, relative_path)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # 读取图像（保持原始通道数）
        img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"警告: 无法读取图像 {input_path}")
            continue

        # 处理不同通道数的图像
        if len(img.shape) == 2:
            # 灰度图像 - 直接处理
            processed_img = thermal_histogram_normalization(img)
            # 灰度图保存为单通道
            cv2.imwrite(output_path, processed_img)

        elif len(img.shape) == 3:
            # RGB图像 - 转换到RGB格式后处理
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_new_rgb = thermal_histogram_normalization(img_rgb)
            img_new_bgr = cv2.cvtColor(img_new_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(output_path, img_new_bgr)

        else:
            print(f"警告: 不支持的图像通道数 {input_path}")
            continue

>>>>>>> 387d0d2 (updated)
print("处理完成！")