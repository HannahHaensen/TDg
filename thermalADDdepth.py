<<<<<<< HEAD
# train_ThermalOnly.py
#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# 只依赖热图 + 增加 DispNet 深度估计 loss

import os
import torch
import time
import sys
import uuid
import cv2
import numpy as np
from random import randint
from tqdm import tqdm
from argparse import ArgumentParser, Namespace
from utils.loss_utils import l1_loss, ssim, smoothness_loss
from gaussian_renderer import render, network_gui
from scene import Scene_2, GaussianModel
from utils.general_utils import safe_state
from utils.image_utils import psnr
from lpipsPyTorch import lpips
from arguments import ModelParams, PipelineParams, OptimizationParams

# -------------------------
# 工具函数（参考 SCG.py）
# -------------------------
def thermal_histogram_normalization(I, Nbin=60):
    if len(I.shape) != 2:
        raise ValueError("只支持单通道图像")
    y = I.astype(np.float32)
    all_pixels = y.flatten()
    tmin = all_pixels.min()
    tmax = all_pixels.max()
    if tmax - tmin < 1e-8:
        return I
    bin_edges = np.linspace(tmin, tmax, Nbin + 1)
    hist, _ = np.histogram(all_pixels, bins=bin_edges)
    total = hist.sum()
    alpha = hist / total
    new_bin_offsets = np.concatenate([[0], np.cumsum(alpha)[:-1]])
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
    return y_new.astype(np.float32) / 255.0

def thermal_histogram_normalization_tensor(depth_tensor, Nbin=60):
    if depth_tensor.dim() == 3:
        depth_np = depth_tensor.squeeze(0).cpu().numpy()
    else:
        depth_np = depth_tensor.cpu().numpy()
    depth_np_normalized = thermal_histogram_normalization(depth_np, Nbin)
    depth_normalized = torch.from_numpy(depth_np_normalized).float().to(depth_tensor.device)
    if depth_tensor.dim() == 3:
        depth_normalized = depth_normalized.unsqueeze(0)
    return depth_normalized

def _to_gray_tensor(img: torch.Tensor) -> torch.Tensor:
    """确保 [C,H,W] → [1,H,W]"""
    if img.shape[0] == 3:
        r, g, b = img[0:1], img[1:2], img[2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
    else:
        y = img[0:1]
    return y

# -------------------------
# DispNet 封装
# -------------------------
sys.path.append("./common/")
import models

class DepthEstimator:
    def __init__(self, pretrained_path: str, resnet_layers: int = 18, device="cuda"):
        self.device = device
        disp_pose_net = models.DispPoseResNet(resnet_layers, False, num_channel=1).to(device)
        self.disp_net = disp_pose_net.DispResNet
        weights = torch.load(pretrained_path, map_location="cpu")
        self.disp_net.load_state_dict(weights["state_dict"])
        self.disp_net.eval().to(device)

    @torch.no_grad()
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if img.dim() == 3:
            img = img.unsqueeze(0)  # [1,C,H,W]
        x = (img - 0.45) / 0.225
        x = x.to(self.device)
        disp = self.disp_net(x)        # [1,1,H,W]
        depth = 1.0 / (disp + 1e-6)
        return depth.squeeze(0)        # [1,H,W]


try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def training(dataset, opt, pipe, testing_iterations, saving_iterations,
             checkpoint_iterations, checkpoint, debug_from, depth_estimator):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)

    # 初始化模型与场景
    gaussians_2 = GaussianModel(dataset.sh_degree)
    scene_2 = Scene_2(dataset, gaussians_2, load_iteration=0, shuffle=True)
    gaussians_2.training_setup(opt)

    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians_2.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack_2 = None
    ema_loss_for_log = 0.0

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1

    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn is None:
            network_gui.try_connect()
        while network_gui.conn is not None:
            try:
                net_image_bytes_1 = None
                net_image_bytes_2 = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam is not None:
                    net_image_1 = render(custom_cam, gaussians_2, pipe, background, scaling_modifer)["render"]
                    net_image_bytes_1 = memoryview((torch.clamp(net_image_1, 0, 1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                    net_image_2 = render(custom_cam, gaussians_2, pipe, background, scaling_modifer)["render"]
                    net_image_bytes_2 = memoryview((torch.clamp(net_image_2, 0, 1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes_1, dataset.source_path)
                network_gui.send(net_image_bytes_2, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception:
                network_gui.conn = None

        iter_start.record()
        gaussians_2.update_learning_rate(iteration)

        if iteration % 1000 == 0:
            gaussians_2.oneupSHdegree()

        if not viewpoint_stack_2:
            viewpoint_stack_2 = scene_2.getTrainCameras().copy()
        viewpoint_cam_2 = viewpoint_stack_2.pop(randint(0, len(viewpoint_stack_2) - 1))

        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background
        render_pkg_2 = render(viewpoint_cam_2, gaussians_2, pipe, bg)
        image_2 = render_pkg_2["render"]
        viewspace_point_tensor_2 = render_pkg_2["viewspace_points"]
        visibility_filter_2 = render_pkg_2["visibility_filter"]
        radii_2 = render_pkg_2["radii"]

        # GT 热图
        gt_image_2 = viewpoint_cam_2.original_image.cuda()

        # 基本 loss
        smoothloss_thermal = smoothness_loss(image_2)
        Ll1_2 = l1_loss(image_2, gt_image_2)
        loss_2 = (1.0 - opt.lambda_dssim) * Ll1_2 + opt.lambda_dssim * (1.0 - ssim(image_2, gt_image_2)) + 0.6 * smoothloss_thermal

        # --------- 新增 DispNet 深度估计 loss ----------
        loss_dispdepth = torch.tensor(0.0, device="cuda")
        if depth_estimator is not None:
            # 渲染结果深度估计
            pred_gray = _to_gray_tensor(image_2)
            pred_depth = depth_estimator(pred_gray)
            pred_depth_norm = thermal_histogram_normalization_tensor(pred_depth)

            # GT 热图深度估计
            gt_gray = _to_gray_tensor(gt_image_2)
            gt_depth = depth_estimator(gt_gray)
            gt_depth_norm = thermal_histogram_normalization_tensor(gt_depth)

            loss_dispdepth = l1_loss(pred_depth_norm, gt_depth_norm) + (1.0 - ssim(pred_depth_norm, gt_depth_norm))

        # 总 loss
        total_loss = loss_2 + opt.lambda_disp * loss_dispdepth
        total_loss.backward()

        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * total_loss.item() + 0.6 * ema_loss_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.7f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            training_report(tb_writer, iteration, Ll1_2, total_loss, Ll1_2, total_loss, l1_loss,
                            iter_start.elapsed_time(iter_end), testing_iterations, scene_2, render, (pipe, background))

            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene_2.save(iteration)

            if iteration < opt.densify_until_iter:
                gaussians_2.max_radii2D[visibility_filter_2] = torch.max(
                    gaussians_2.max_radii2D[visibility_filter_2], radii_2[visibility_filter_2])
                gaussians_2.add_densification_stats(viewspace_point_tensor_2, visibility_filter_2)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians_2.densify_and_prune(opt.densify_grad_threshold, 0.005, scene_2.cameras_extent, size_threshold)

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians_2.reset_opacity()

            if iteration < opt.iterations:
                gaussians_2.optimizer.step()
                gaussians_2.optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                torch.save((gaussians_2.capture(), iteration), scene_2.model_path + f"/chkpnt_2{iteration}.pth")


def prepare_output_and_logger(args):
    if not args.model_path:
        unique_str = os.getenv('OAR_JOB_ID') or str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    if TENSORBOARD_FOUND:
        return SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
        return None


def training_report(tb_writer, iteration, Ll1_1, loss_1, Ll1_2, loss_2, l1_loss_func, elapsed, testing_iterations, scene_2, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss/l1_loss', Ll1_2.item(), iteration)
        tb_writer.add_scalar('train_loss/total_loss', loss_2.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    if iteration in testing_iterations:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7000, 30000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7000, 30000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)

    # 🔹 新增：DispNet 参数
    parser.add_argument("--pretrained-dispnet", type=str,
                        default="indoor_model/dispnet_disp_model_best.pth.tar",
                        help="pretrained DispNet path")
    parser.add_argument('--resnet-layers', type=int, default=18, choices=[18, 50],
                        help="Depth network architecture.")
    parser.add_argument("--lambda-disp", type=float, default=0.5,
                        help="Weight for DispNet-based depth loss")

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    depth_estimator = DepthEstimator(args.pretrained_dispnet, args.resnet_layers, device="cuda")

    training(lp.extract(args), op.extract(args), pp.extract(args),
             args.test_iterations, args.save_iterations, args.checkpoint_iterations,
             args.start_checkpoint, args.debug_from, depth_estimator)

    print("\nTraining complete.")
=======
# train_ThermalOnly.py
#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# 只依赖热图 + 增加 DispNet 深度估计 loss

import os
import torch
import time
import sys
import uuid
import cv2
import numpy as np
from random import randint
from tqdm import tqdm
from argparse import ArgumentParser, Namespace
from utils.loss_utils import l1_loss, ssim, smoothness_loss
from gaussian_renderer import render, network_gui
from scene import Scene_2, GaussianModel
from utils.general_utils import safe_state
from utils.image_utils import psnr
from lpipsPyTorch import lpips
from arguments import ModelParams, PipelineParams, OptimizationParams

# -------------------------
# 工具函数（参考 SCG.py）
# -------------------------
def thermal_histogram_normalization(I, Nbin=60):
    if len(I.shape) != 2:
        raise ValueError("只支持单通道图像")
    y = I.astype(np.float32)
    all_pixels = y.flatten()
    tmin = all_pixels.min()
    tmax = all_pixels.max()
    if tmax - tmin < 1e-8:
        return I
    bin_edges = np.linspace(tmin, tmax, Nbin + 1)
    hist, _ = np.histogram(all_pixels, bins=bin_edges)
    total = hist.sum()
    alpha = hist / total
    new_bin_offsets = np.concatenate([[0], np.cumsum(alpha)[:-1]])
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
    return y_new.astype(np.float32) / 255.0

def thermal_histogram_normalization_tensor(depth_tensor, Nbin=60):
    if depth_tensor.dim() == 3:
        depth_np = depth_tensor.squeeze(0).cpu().numpy()
    else:
        depth_np = depth_tensor.cpu().numpy()
    depth_np_normalized = thermal_histogram_normalization(depth_np, Nbin)
    depth_normalized = torch.from_numpy(depth_np_normalized).float().to(depth_tensor.device)
    if depth_tensor.dim() == 3:
        depth_normalized = depth_normalized.unsqueeze(0)
    return depth_normalized

def _to_gray_tensor(img: torch.Tensor) -> torch.Tensor:
    """确保 [C,H,W] → [1,H,W]"""
    if img.shape[0] == 3:
        r, g, b = img[0:1], img[1:2], img[2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
    else:
        y = img[0:1]
    return y

# -------------------------
# DispNet 封装
# -------------------------
sys.path.append("./common/")
import models

class DepthEstimator:
    def __init__(self, pretrained_path: str, resnet_layers: int = 18, device="cuda"):
        self.device = device
        disp_pose_net = models.DispPoseResNet(resnet_layers, False, num_channel=1).to(device)
        self.disp_net = disp_pose_net.DispResNet
        weights = torch.load(pretrained_path, map_location="cpu")
        self.disp_net.load_state_dict(weights["state_dict"])
        self.disp_net.eval().to(device)

    @torch.no_grad()
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if img.dim() == 3:
            img = img.unsqueeze(0)  # [1,C,H,W]
        x = (img - 0.45) / 0.225
        x = x.to(self.device)
        disp = self.disp_net(x)        # [1,1,H,W]
        depth = 1.0 / (disp + 1e-6)
        return depth.squeeze(0)        # [1,H,W]


try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def training(dataset, opt, pipe, testing_iterations, saving_iterations,
             checkpoint_iterations, checkpoint, debug_from, depth_estimator):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)

    # 初始化模型与场景
    gaussians_2 = GaussianModel(dataset.sh_degree)
    scene_2 = Scene_2(dataset, gaussians_2, load_iteration=0, shuffle=True)
    gaussians_2.training_setup(opt)

    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians_2.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack_2 = None
    ema_loss_for_log = 0.0

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1

    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn is None:
            network_gui.try_connect()
        while network_gui.conn is not None:
            try:
                net_image_bytes_1 = None
                net_image_bytes_2 = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam is not None:
                    net_image_1 = render(custom_cam, gaussians_2, pipe, background, scaling_modifer)["render"]
                    net_image_bytes_1 = memoryview((torch.clamp(net_image_1, 0, 1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                    net_image_2 = render(custom_cam, gaussians_2, pipe, background, scaling_modifer)["render"]
                    net_image_bytes_2 = memoryview((torch.clamp(net_image_2, 0, 1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes_1, dataset.source_path)
                network_gui.send(net_image_bytes_2, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception:
                network_gui.conn = None

        iter_start.record()
        gaussians_2.update_learning_rate(iteration)

        if iteration % 1000 == 0:
            gaussians_2.oneupSHdegree()

        if not viewpoint_stack_2:
            viewpoint_stack_2 = scene_2.getTrainCameras().copy()
        viewpoint_cam_2 = viewpoint_stack_2.pop(randint(0, len(viewpoint_stack_2) - 1))

        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background
        render_pkg_2 = render(viewpoint_cam_2, gaussians_2, pipe, bg)
        image_2 = render_pkg_2["render"]
        viewspace_point_tensor_2 = render_pkg_2["viewspace_points"]
        visibility_filter_2 = render_pkg_2["visibility_filter"]
        radii_2 = render_pkg_2["radii"]

        # GT 热图
        gt_image_2 = viewpoint_cam_2.original_image.cuda()

        # 基本 loss
        smoothloss_thermal = smoothness_loss(image_2)
        Ll1_2 = l1_loss(image_2, gt_image_2)
        loss_2 = (1.0 - opt.lambda_dssim) * Ll1_2 + opt.lambda_dssim * (1.0 - ssim(image_2, gt_image_2)) + 0.6 * smoothloss_thermal

        # --------- 新增 DispNet 深度估计 loss ----------
        loss_dispdepth = torch.tensor(0.0, device="cuda")
        if depth_estimator is not None:
            # 渲染结果深度估计
            pred_gray = _to_gray_tensor(image_2)
            pred_depth = depth_estimator(pred_gray)
            pred_depth_norm = thermal_histogram_normalization_tensor(pred_depth)

            # GT 热图深度估计
            gt_gray = _to_gray_tensor(gt_image_2)
            gt_depth = depth_estimator(gt_gray)
            gt_depth_norm = thermal_histogram_normalization_tensor(gt_depth)

            loss_dispdepth = l1_loss(pred_depth_norm, gt_depth_norm) + (1.0 - ssim(pred_depth_norm, gt_depth_norm))

        # 总 loss
        total_loss = loss_2 + opt.lambda_disp * loss_dispdepth
        total_loss.backward()

        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * total_loss.item() + 0.6 * ema_loss_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.7f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            training_report(tb_writer, iteration, Ll1_2, total_loss, Ll1_2, total_loss, l1_loss,
                            iter_start.elapsed_time(iter_end), testing_iterations, scene_2, render, (pipe, background))

            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene_2.save(iteration)

            if iteration < opt.densify_until_iter:
                gaussians_2.max_radii2D[visibility_filter_2] = torch.max(
                    gaussians_2.max_radii2D[visibility_filter_2], radii_2[visibility_filter_2])
                gaussians_2.add_densification_stats(viewspace_point_tensor_2, visibility_filter_2)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians_2.densify_and_prune(opt.densify_grad_threshold, 0.005, scene_2.cameras_extent, size_threshold)

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians_2.reset_opacity()

            if iteration < opt.iterations:
                gaussians_2.optimizer.step()
                gaussians_2.optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                torch.save((gaussians_2.capture(), iteration), scene_2.model_path + f"/chkpnt_2{iteration}.pth")


def prepare_output_and_logger(args):
    if not args.model_path:
        unique_str = os.getenv('OAR_JOB_ID') or str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    if TENSORBOARD_FOUND:
        return SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
        return None


def training_report(tb_writer, iteration, Ll1_1, loss_1, Ll1_2, loss_2, l1_loss_func, elapsed, testing_iterations, scene_2, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss/l1_loss', Ll1_2.item(), iteration)
        tb_writer.add_scalar('train_loss/total_loss', loss_2.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    if iteration in testing_iterations:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7000, 30000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7000, 30000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)

    # 🔹 新增：DispNet 参数
    parser.add_argument("--pretrained-dispnet", type=str,
                        default="indoor_model/dispnet_disp_model_best.pth.tar",
                        help="pretrained DispNet path")
    parser.add_argument('--resnet-layers', type=int, default=18, choices=[18, 50],
                        help="Depth network architecture.")
    parser.add_argument("--lambda-disp", type=float, default=0.5,
                        help="Weight for DispNet-based depth loss")

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    depth_estimator = DepthEstimator(args.pretrained_dispnet, args.resnet_layers, device="cuda")

    training(lp.extract(args), op.extract(args), pp.extract(args),
             args.test_iterations, args.save_iterations, args.checkpoint_iterations,
             args.start_checkpoint, args.debug_from, depth_estimator)

    print("\nTraining complete.")
>>>>>>> 387d0d2 (updated)
