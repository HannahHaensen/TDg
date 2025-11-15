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
        # 渲染热成像图
        rendering = render(view, gaussians, pipeline, background)["render"]
        gt = view.original_image[0:3, :, :]  # Only use 3-channel for GT image

        torchvision.utils.save_image(rendering, os.path.join(render_path, f"{idx:05d}.png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, f"{idx:05d}.png"))

        # 渲染深度图（如果启用）
        if render_depth_maps:
            depth_rendering = render_depth(view, gaussians, pipeline, background)["render"]
            save_depth_image(depth_rendering, os.path.join(depth_path, f"{idx:05d}.png"))


def save_depth_image(depth_tensor, output_path):
    """
    保存深度图为16位PNG格式
    """
    # 移动到CPU并转换为numpy
    depth_np = depth_tensor.detach().cpu().numpy()

    # 处理单通道图像
    if depth_np.ndim == 3:
        depth_np = depth_np[0]  # 取第一个通道（单通道）

    # 检查是否有有效数据
    if np.isnan(depth_np).any() or np.isinf(depth_np).any():
        print(f"Warning: Depth image contains NaN or Inf values, clipping to valid range")
        depth_np = np.nan_to_num(depth_np, nan=0.0, posinf=1.0, neginf=0.0)

    # 归一化到0-1范围
    depth_min = np.min(depth_np)
    depth_max = np.max(depth_np)

    if depth_max - depth_min > 1e-6:
        depth_normalized = (depth_np - depth_min) / (depth_max - depth_min)
    else:
        depth_normalized = np.zeros_like(depth_np)

    depth_normalized = np.clip(depth_normalized, 0.0, 1.0)

    # 转换为16位整数
    depth_16bit = (depth_normalized * 65535).astype(np.uint16)

    # 保存为PNG
    cv2.imwrite(output_path, depth_16bit)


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
        # 渲染热成像图
        rendering = render(view, gaussians, pipeline, background)["render"]
        gt = view.original_image[0:3, :, :]  # Only use 3-channel for GT image

        torchvision.utils.save_image(rendering, os.path.join(render_path, f"{idx:05d}.png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, f"{idx:05d}.png"))

        # 渲染深度图（如果启用）
        if render_depth_maps:
            depth_rendering = render_depth(view, gaussians, pipeline, background)["render"]
            save_depth_image(depth_rendering, os.path.join(depth_path, f"{idx:05d}.png"))


def save_depth_image(depth_tensor, output_path):
    """
    保存深度图为16位PNG格式
    """
    # 移动到CPU并转换为numpy
    depth_np = depth_tensor.detach().cpu().numpy()

    # 处理单通道图像
    if depth_np.ndim == 3:
        depth_np = depth_np[0]  # 取第一个通道（单通道）

    # 检查是否有有效数据
    if np.isnan(depth_np).any() or np.isinf(depth_np).any():
        print(f"Warning: Depth image contains NaN or Inf values, clipping to valid range")
        depth_np = np.nan_to_num(depth_np, nan=0.0, posinf=1.0, neginf=0.0)

    # 归一化到0-1范围
    depth_min = np.min(depth_np)
    depth_max = np.max(depth_np)

    if depth_max - depth_min > 1e-6:
        depth_normalized = (depth_np - depth_min) / (depth_max - depth_min)
    else:
        depth_normalized = np.zeros_like(depth_np)

    depth_normalized = np.clip(depth_normalized, 0.0, 1.0)

    # 转换为16位整数
    depth_16bit = (depth_normalized * 65535).astype(np.uint16)

    # 保存为PNG
    cv2.imwrite(output_path, depth_16bit)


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
>>>>>>> 387d0d2 (updated)
                args.skip_train, args.skip_test, args.render_depth)