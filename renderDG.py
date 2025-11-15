<<<<<<< HEAD
import torch
import os
import cv2
import numpy as np
from tqdm import tqdm
from os import makedirs
import torchvision
from argparse import ArgumentParser
from utils.general_utils import safe_state
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render, render_depth, GaussianModel  # 添加 render_depth
from scene import Scene_2


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, render_depth_maps=False):
    render_path = os.path.join(model_path, name, f"ours_{iteration}", "renders")
    gts_path = os.path.join(model_path, name, f"ours_{iteration}", "gt")
    depth_path = os.path.join(model_path, name, f"ours_{iteration}", "depth") if render_depth_maps else None

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    if render_depth_maps:
        makedirs(depth_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc=f"Rendering {name}")):
        # MODIFICATION: The render function now returns a dictionary.
        # We need to access the "render" key for the image.
        rendering = render(view, gaussians, pipeline, background)["render"]
        gt = view.original_image[0:3, :, :]  # Only use 3-channel for GT image

        torchvision.utils.save_image(rendering, os.path.join(render_path, f"{idx:05d}.png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, f"{idx:05d}.png"))

        # 渲染深度图（如果启用）
        # The render_depth function is also modified, but the key "render" remains for the final depth map.
        if render_depth_maps:
            depth_rendering = render_depth(view, gaussians, pipeline, background)["render"]
            save_depth_image(depth_rendering, os.path.join(depth_path, f"{idx:05d}.tiff"))




def save_depth_image(depth_tensor, output_path):
    """
    保存公制深度（float32），不进行直方图归一化。
    默认保存为 32-bit TIFF，你也可以改成 EXR 或 NPY。
    """
    # 转 numpy
    if hasattr(depth_tensor, "detach"):
        depth_np = depth_tensor.detach().cpu().numpy()
    else:
        depth_np = np.array(depth_tensor)

    # 处理单通道
    if depth_np.ndim == 3:
        if depth_np.shape[0] == 1:
            depth_np = depth_np[0]
        else:
            depth_np = depth_np[0]  # 取第一通道

    depth_np = depth_np.astype(np.float32)

    # NaN / Inf 替换为 0
    invalid_mask = np.isnan(depth_np) | np.isinf(depth_np)
    if invalid_mask.any():
        print(f"Warning: Depth image contains {invalid_mask.sum()} invalid pixels. Setting them to 0.")
        depth_np[invalid_mask] = 0.0

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 保存为 float32 TIFF
    success = cv2.imwrite(output_path, depth_np)
    if not success:
        raise RuntimeError(f"Failed to save depth image to {output_path}")


def render_sets(dataset: ModelParams, iteration: int, pipeline: PipelineParams,
                skip_train: bool, skip_test: bool, render_depth: bool):
    with torch.no_grad():
        gaussians_thermal = GaussianModel(dataset.sh_degree)
        scene_thermal = Scene_2(dataset, gaussians_thermal, load_iteration=iteration, shuffle=False)

        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
            render_set(dataset.model_path, "thermal_train", scene_thermal.loaded_iter,
                       scene_thermal.getTrainCameras(), gaussians_thermal, pipeline, background, render_depth)

        if not skip_test:
            render_set(dataset.model_path, "thermal_test", scene_thermal.loaded_iter,
                       scene_thermal.getTestCameras(), gaussians_thermal, pipeline, background, render_depth)


if __name__ == "__main__":
    parser = ArgumentParser(description="Render thermal model with optional depth maps")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--render_depth", action="store_true", help="Render depth maps along with thermal images")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)

    print("Rendering " + args.model_path)
    if args.render_depth:
        print("Depth map rendering enabled")
    safe_state(args.quiet)
    render_sets(model.extract(args), args.iteration, pipeline.extract(args),
                args.skip_train, args.skip_test, args.render_depth)


=======
import torch
import os
import cv2
import numpy as np
from tqdm import tqdm
from os import makedirs
import torchvision
from argparse import ArgumentParser
from utils.general_utils import safe_state
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render, render_depth, GaussianModel  # 添加 render_depth
from scene import Scene_2


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, render_depth_maps=False):
    render_path = os.path.join(model_path, name, f"ours_{iteration}", "renders")
    gts_path = os.path.join(model_path, name, f"ours_{iteration}", "gt")
    depth_path = os.path.join(model_path, name, f"ours_{iteration}", "depth") if render_depth_maps else None

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    if render_depth_maps:
        makedirs(depth_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc=f"Rendering {name}")):
        # MODIFICATION: The render function now returns a dictionary.
        # We need to access the "render" key for the image.
        rendering = render(view, gaussians, pipeline, background)["render"]
        gt = view.original_image[0:3, :, :]  # Only use 3-channel for GT image

        torchvision.utils.save_image(rendering, os.path.join(render_path, f"{idx:05d}.png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, f"{idx:05d}.png"))

        # 渲染深度图（如果启用）
        # The render_depth function is also modified, but the key "render" remains for the final depth map.
        if render_depth_maps:
            depth_rendering = render_depth(view, gaussians, pipeline, background)["render"]
            save_depth_image(depth_rendering, os.path.join(depth_path, f"{idx:05d}.tiff"))




def save_depth_image(depth_tensor, output_path):
    """
    保存公制深度（float32），不进行直方图归一化。
    默认保存为 32-bit TIFF，你也可以改成 EXR 或 NPY。
    """
    # 转 numpy
    if hasattr(depth_tensor, "detach"):
        depth_np = depth_tensor.detach().cpu().numpy()
    else:
        depth_np = np.array(depth_tensor)

    # 处理单通道
    if depth_np.ndim == 3:
        if depth_np.shape[0] == 1:
            depth_np = depth_np[0]
        else:
            depth_np = depth_np[0]  # 取第一通道

    depth_np = depth_np.astype(np.float32)

    # NaN / Inf 替换为 0
    invalid_mask = np.isnan(depth_np) | np.isinf(depth_np)
    if invalid_mask.any():
        print(f"Warning: Depth image contains {invalid_mask.sum()} invalid pixels. Setting them to 0.")
        depth_np[invalid_mask] = 0.0

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 保存为 float32 TIFF
    success = cv2.imwrite(output_path, depth_np)
    if not success:
        raise RuntimeError(f"Failed to save depth image to {output_path}")


def render_sets(dataset: ModelParams, iteration: int, pipeline: PipelineParams,
                skip_train: bool, skip_test: bool, render_depth: bool):
    with torch.no_grad():
        gaussians_thermal = GaussianModel(dataset.sh_degree)
        scene_thermal = Scene_2(dataset, gaussians_thermal, load_iteration=iteration, shuffle=False)

        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
            render_set(dataset.model_path, "thermal_train", scene_thermal.loaded_iter,
                       scene_thermal.getTrainCameras(), gaussians_thermal, pipeline, background, render_depth)

        if not skip_test:
            render_set(dataset.model_path, "thermal_test", scene_thermal.loaded_iter,
                       scene_thermal.getTestCameras(), gaussians_thermal, pipeline, background, render_depth)


if __name__ == "__main__":
    parser = ArgumentParser(description="Render thermal model with optional depth maps")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--render_depth", action="store_true", help="Render depth maps along with thermal images")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)

    print("Rendering " + args.model_path)
    if args.render_depth:
        print("Depth map rendering enabled")
    safe_state(args.quiet)
    render_sets(model.extract(args), args.iteration, pipeline.extract(args),
                args.skip_train, args.skip_test, args.render_depth)


>>>>>>> 387d0d2 (updated)
