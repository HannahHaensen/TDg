<<<<<<< HEAD
import cv2
import numpy as np
import os


def thermal_histogram_normalization(I, Nbin=60):
    """
    Applies histogram-based normalization only on the Y (luminance) channel
    of the input image I (assumed to be RGB). The output will also be RGB.
    """
    I_bgr = cv2.cvtColor(I, cv2.COLOR_RGB2BGR)
    I_yuv = cv2.cvtColor(I_bgr, cv2.COLOR_BGR2YUV)
    y, u, v = cv2.split(I_yuv)

    all_pixels = y.flatten().astype(np.float32)
    tmin = all_pixels.min()
    tmax = all_pixels.max()
    bin_edges = np.linspace(tmin, tmax, Nbin + 1)
    hist, _ = np.histogram(all_pixels, bins=bin_edges)
    total = hist.sum()

    alpha = hist / total
    new_bin_offsets = np.concatenate([[0], np.cumsum(alpha)[:-1]])

    y = y.astype(np.float32)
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

    y_new = (y_new * 255).clip(0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(16, 16))
    y_new = clahe.apply(y_new)

    yuv_new = cv2.merge([y_new, u, v])
    I_bgr_out = cv2.cvtColor(yuv_new, cv2.COLOR_YUV2BGR)
    I_rgb_out = cv2.cvtColor(I_bgr_out, cv2.COLOR_BGR2RGB)

    return I_rgb_out


# --- Configuration ---
root_input_dir = './thermal'
root_output_dir = './output'


# --- Walk through all files in thermal/ recursively ---
for dirpath, _, filenames in os.walk(root_input_dir):
    for filename in filenames:
        # Only process image files
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            continue

        # Full path to input image
        input_path = os.path.join(dirpath, filename)

        # Relative path to maintain folder structure
        relative_path = os.path.relpath(input_path, root_input_dir)
        output_path = os.path.join(root_output_dir, relative_path)

        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Read, process, and save image
        img_bgr = cv2.imread(input_path)
        if img_bgr is None:
            print(f"Warning: failed to read image {input_path}")
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_new_rgb = thermal_histogram_normalization(img_rgb)
        img_new_bgr = cv2.cvtColor(img_new_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, img_new_bgr)

=======
import cv2
import numpy as np
import os


def thermal_histogram_normalization(I, Nbin=60):
    """
    Applies histogram-based normalization only on the Y (luminance) channel
    of the input image I (assumed to be RGB). The output will also be RGB.
    """
    I_bgr = cv2.cvtColor(I, cv2.COLOR_RGB2BGR)
    I_yuv = cv2.cvtColor(I_bgr, cv2.COLOR_BGR2YUV)
    y, u, v = cv2.split(I_yuv)

    all_pixels = y.flatten().astype(np.float32)
    tmin = all_pixels.min()
    tmax = all_pixels.max()
    bin_edges = np.linspace(tmin, tmax, Nbin + 1)
    hist, _ = np.histogram(all_pixels, bins=bin_edges)
    total = hist.sum()

    alpha = hist / total
    new_bin_offsets = np.concatenate([[0], np.cumsum(alpha)[:-1]])

    y = y.astype(np.float32)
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

    y_new = (y_new * 255).clip(0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(16, 16))
    y_new = clahe.apply(y_new)

    yuv_new = cv2.merge([y_new, u, v])
    I_bgr_out = cv2.cvtColor(yuv_new, cv2.COLOR_YUV2BGR)
    I_rgb_out = cv2.cvtColor(I_bgr_out, cv2.COLOR_BGR2RGB)

    return I_rgb_out


# --- Configuration ---
root_input_dir = './thermal'
root_output_dir = './output'


# --- Walk through all files in thermal/ recursively ---
for dirpath, _, filenames in os.walk(root_input_dir):
    for filename in filenames:
        # Only process image files
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            continue

        # Full path to input image
        input_path = os.path.join(dirpath, filename)

        # Relative path to maintain folder structure
        relative_path = os.path.relpath(input_path, root_input_dir)
        output_path = os.path.join(root_output_dir, relative_path)

        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Read, process, and save image
        img_bgr = cv2.imread(input_path)
        if img_bgr is None:
            print(f"Warning: failed to read image {input_path}")
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_new_rgb = thermal_histogram_normalization(img_rgb)
        img_new_bgr = cv2.cvtColor(img_new_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, img_new_bgr)

>>>>>>> 387d0d2 (updated)
