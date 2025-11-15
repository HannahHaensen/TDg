<<<<<<< HEAD
import os
import io
import cv2
import math
import torch
import time
import sys
import uuid
import numpy as np
from typing import Optional, Tuple
from random import randint
from tqdm import tqdm
from argparse import ArgumentParser, Namespace

from utils.loss_utils import l1_loss, ssim, smoothness_loss
from gaussian_renderer import render, render_depth, network_gui
from scene import Scene_2, GaussianModel
from utils.general_utils import safe_state
from utils.image_utils import psnr
from lpipsPyTorch import lpips
from arguments import ModelParams, PipelineParams, OptimizationParams

#对两种深度估计图进行归一化处理，放大细节
def thermal_histogram_normalization_tensor(depth_tensor, Nbin=60):
    """
    对深度张量应用直方图归一化处理
    输入: depth_tensor [1, H, W] 或 [H, W]
    输出: 归一化后的深度张量，形状相同
    """
    # 转换为numpy数组处理
    if depth_tensor.dim() == 3:
        depth_np = depth_tensor.squeeze(0).cpu().numpy()
    else:
        depth_np = depth_tensor.cpu().numpy()

    # 应用直方图归一化
    depth_np_normalized = thermal_histogram_normalization(depth_np, Nbin)

    # 转换回tensor
    depth_normalized = torch.from_numpy(depth_np_normalized).float().to(depth_tensor.device)

    if depth_tensor.dim() == 3:
        depth_normalized = depth_normalized.unsqueeze(0)

    return depth_normalized


def thermal_histogram_normalization(I, Nbin=60):
    """
    应用直方图归一化处理，支持单通道图像
    """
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

    # 转换到0-255范围并应用CLAHE
    y_new = (y_new * 255).clip(0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(16, 16))
    y_new = clahe.apply(y_new)

    return y_new.astype(np.float32) / 255.0  # 归一化到[0,1]


# -------------------------
# 引入 DispNet 模型
# -------------------------
sys.path.append("./common/")
import models


class DepthEstimator:
    """包装 DispNet，用于热图深度估计"""
    def __init__(self, pretrained_path: str, resnet_layers: int = 18, device="cuda"):
        self.device = device
        disp_pose_net = models.DispPoseResNet(resnet_layers, False, num_channel=1).to(device)
        self.disp_net = disp_pose_net.DispResNet
        weights = torch.load(pretrained_path, map_location="cpu")
        self.disp_net.load_state_dict(weights["state_dict"])
        self.disp_net.eval().to(device)

    @torch.no_grad()
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """
        输入: [C,H,W] 热图，float [0,1]
        输出: [1,H,W] 深度图
        """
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


#新增转化灰度
def _to_gray_tensor(img: torch.Tensor) -> torch.Tensor:
    """确保 [C,H,W] → [1,H,W]"""
    if img.shape[0] == 3:
        r, g, b = img[0:1], img[1:2], img[2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
    else:
        y = img[0:1]
    return y
# ------------------------------
# 工具：张量/图像预处理与结构一致损失
# ------------------------------

def _to_gray01(img: torch.Tensor) -> torch.Tensor:
    assert img.dim() == 3, "expect [C,H,W]"
    if img.shape[0] == 3:
        r, g, b = img[0:1], img[1:2], img[2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
    else:
        y = img[0:1]
    ymin, ymax = torch.quantile(y, torch.tensor(0.01, device=y.device)), torch.quantile(y, torch.tensor(0.99, device=y.device))
    y = (y - ymin) / (ymax - ymin + 1e-6)
    y = y.clamp(0.0, 1.0)
    return y


def _sobel_kernels(device):
    kx = torch.tensor([[1, 0, -1],
                       [2, 0, -2],
                       [1, 0, -1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    ky = torch.tensor([[1,  2,  1],
                       [0,  0,  0],
                       [-1, -2, -1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    return kx, ky


def _grad_and_edge(img_gray01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    C, H, W = img_gray01.shape
    kx, ky = _sobel_kernels(img_gray01.device)
    gx = torch.nn.functional.conv2d(img_gray01.unsqueeze(0), kx, padding=1).squeeze(0)
    gy = torch.nn.functional.conv2d(img_gray01.unsqueeze(0), ky, padding=1).squeeze(0)
    edge = torch.sqrt(gx * gx + gy * gy + 1e-6)
    return gx, gy, edge


def structural_consistency_loss(pred: torch.Tensor, target: torch.Tensor,
                                w_edge: float = 1.0, w_gradcos: float = 0.5) -> torch.Tensor:
    gp = _to_gray01(pred)
    gt = _to_gray01(target)
    gpx, gpy, ep = _grad_and_edge(gp)
    gtx, gty, et = _grad_and_edge(gt)
    edge_l1 = torch.mean(torch.abs(ep - et))
    dot = gpx * gtx + gpy * gty
    np_ = torch.sqrt(gpx * gpx + gpy * gpy + 1e-6)
    nt = torch.sqrt(gtx * gtx + gty * gty + 1e-6)
    cos_sim = dot / (np_ * nt + 1e-6)
    grad_cos = torch.mean(1.0 - cos_sim)
    return w_edge * edge_l1 + w_gradcos * grad_cos


def _maybe_resize_like(img: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if img.shape[-2:] == ref.shape[-2:]:
        return img
    img = img.unsqueeze(0)
    out = torch.nn.functional.interpolate(img, size=ref.shape[-2:], mode="bilinear", align_corners=False)
    return out.squeeze(0)


def _try_load_image_from_disk(path: str) -> Optional[torch.Tensor]:
    if not os.path.isfile(path):
        return None
    data = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if data is None:
        return None
    if data.ndim == 2:
        img = torch.from_numpy(data.astype(np.float32))
        if img.max() > 1.0:
            img = img / float(np.iinfo(data.dtype).max)
        return img.unsqueeze(0)
    else:
        data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB).astype(np.float32)
        if data.max() > 1.0:
            data = data / 255.0
        t = torch.from_numpy(np.transpose(data, (2, 0, 1)))
        return t


def _fetch_pair_images(dataset, cam, pred_Tstar: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    device = pred_Tstar.device
    rgb, dep = None, None
    if hasattr(cam, "rgb_image") and cam.rgb_image is not None:
        rgb = cam.rgb_image.cuda()
    if hasattr(cam, "depth_image") and cam.depth_image is not None:
        dep = cam.depth_image.cuda()
    image_name = getattr(cam, "image_name", None)
    if image_name is None and hasattr(cam, "image_path"):
        image_name = os.path.basename(cam.image_path)
    base = dataset.source_path if hasattr(dataset, "source_path") else None
    if base and image_name:
        rgb_paths = [
            os.path.join(base, "rgb", image_name),
            os.path.join(base, "raw_images", image_name),
        ]
        dep_paths = [
            os.path.join(base, "depth", image_name),
            os.path.join(base, "rgbdepth", image_name),
            os.path.join(base, "thermaldepth", image_name),
        ]
        if rgb is None:
            for p in rgb_paths:
                t = _try_load_image_from_disk(p)
                if t is not None:
                    rgb = t
                    break
        if dep is None:
            for p in dep_paths:
                t = _try_load_image_from_disk(p)
                if t is not None:
                    dep = t
                    break
    if rgb is not None:
        rgb = _maybe_resize_like(rgb, pred_Tstar).to(device)
    if dep is not None:
        dep = _maybe_resize_like(dep, pred_Tstar).to(device)
    return rgb, dep


# ------------------------------
# 训练主逻辑
# ------------------------------

def training(dataset, opt, pipe, testing_iterations, saving_iterations,
             checkpoint_iterations, checkpoint, debug_from, depth_estimator):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)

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

    # 在训练循环开始前添加衰减相关的参数
    total_iterations = opt.iterations
    decay_start_iter = first_iter  # 通常为0或1
    decay_end_iter = opt.iterations  # 衰减到最后的迭代次数

    for iteration in range(first_iter, opt.iterations + 1):
        # 计算衰减因子（从1线性衰减到0）
        if iteration < decay_end_iter:
            decay_factor = 1.0 - (iteration - decay_start_iter) / (decay_end_iter - decay_start_iter)
            decay_factor = max(0.0, decay_factor)  # 确保不小于0
        else:
            decay_factor = 0.0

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

        # 渲染热图 T*
        render_pkg_2 = render(viewpoint_cam_2, gaussians_2, pipe, bg)
        image_2 = render_pkg_2["render"]
        viewspace_point_tensor_2 = render_pkg_2["viewspace_points"]
        visibility_filter_2 = render_pkg_2["visibility_filter"]
        radii_2 = render_pkg_2["radii"]

        # 先获取配对的 RGB 和深度图像
        rgb_img, d_img = _fetch_pair_images(dataset, viewpoint_cam_2, image_2)

        # 新增：渲染深度图（使用安全的方式）
        loss_depth_render = torch.tensor(0.0, device="cuda")
        if d_img is not None:
            try:
                # 使用 torch.no_grad() 和异常处理来避免 CUDA 错误
                with torch.no_grad():
                    depth_render_pkg = render_depth(viewpoint_cam_2, gaussians_2, pipe, bg)
                    rendered_depth = depth_render_pkg["render"].detach()  # [1, H, W]

                # 检查并处理异常值
                if torch.isnan(rendered_depth).any() or torch.isinf(rendered_depth).any():
                    print(f"Warning: Rendered depth contains NaN or Inf values at iteration {iteration}")
                    rendered_depth = torch.nan_to_num(rendered_depth, nan=0.0, posinf=1.0, neginf=0.0)

                # 调整深度图像尺寸以匹配渲染深度
                d_img_resized = _maybe_resize_like(d_img, rendered_depth)

                # 计算 L1 + SSIM 损失
                loss_depth_render = l1_loss(rendered_depth, d_img_resized) + \
                                    (1.0 - ssim(rendered_depth, d_img_resized))

            except RuntimeError as e:
                if "CUDA" in str(e):
                    print(f"CUDA error in depth rendering at iteration {iteration}: {e}")
                    print("Skipping depth rendering for this iteration")
                else:
                    print(f"Other error in depth rendering: {e}")
                loss_depth_render = torch.tensor(0.0, device="cuda")
            except Exception as e:
                print(f"Unexpected error in depth rendering: {e}")
                loss_depth_render = torch.tensor(0.0, device="cuda")

        # GT 热图
        gt_image_2 = viewpoint_cam_2.original_image.cuda()

        # 损失 1: 热图重建
        smoothloss_thermal = smoothness_loss(image_2)
        Ll1_2 = l1_loss(image_2, gt_image_2)
        loss_Trec = (1.0 - opt.lambda_dssim) * Ll1_2 + opt.lambda_dssim * (1.0 - ssim(image_2, gt_image_2))
        loss_Trec = loss_Trec + opt.lambda_smooth * smoothloss_thermal

        # # RGB / Depth 结构一致 提前定义了
        # rgb_img, d_img = _fetch_pair_images(dataset, viewpoint_cam_2, image_2)

        loss_TRGB = torch.tensor(0.0, device="cuda")
        if rgb_img is not None:
            loss_TRGB = structural_consistency_loss(image_2.detach(), rgb_img,
                                                    w_edge=opt.w_edge, w_gradcos=opt.w_gradcos)

        loss_TD = torch.tensor(0.0, device="cuda")
        if d_img is not None:
            loss_TD = structural_consistency_loss(image_2.detach(), d_img,
                                                  w_edge=opt.w_edge, w_gradcos=opt.w_gradcos)

            # # --------- DispNet 深度估计 loss ----------thermal渲染和thermal GT的深度估计差值
            # loss_dispdepth = torch.tensor(0.0, device="cuda")
            # if depth_estimator is not None:
            #     # 对渲染的热成像进行深度估计
            #     pred_gray = _to_gray_tensor(image_2)  # 渲染结果转灰度
            #     pred_depth = depth_estimator(pred_gray)
            #     pred_depth_norm = thermal_histogram_normalization_tensor(pred_depth)
            #
            #     # 从depthesti文件夹中读取预计算的深度估计图
            #     image_name = getattr(viewpoint_cam_2, "image_name", None)
            #     if image_name is None and hasattr(viewpoint_cam_2, "image_path"):
            #         image_name = os.path.basename(viewpoint_cam_2.image_path)
            #
            #     gt_depth_norm = None
            #     if image_name:
            #         # 构建depthesti文件夹路径
            #         base_path = dataset.source_path if hasattr(dataset, "source_path") else None
            #         if base_path:
            #             # 尝试在depthesti/train和depthesti/test中查找
            #             possible_paths = [
            #                 os.path.join(base_path, "depthesti", "train", image_name),
            #                 os.path.join(base_path, "depthesti", "test", image_name),
            #                 os.path.join(base_path, "depthesti", image_name),
            #             ]
            #
            #             # 确保文件扩展名是png
            #             for path in possible_paths:
            #                 if not path.lower().endswith('.png'):
            #                     path = os.path.splitext(path)[0] + '.png'
            #
            #                 if os.path.isfile(path):
            #                     # 读取深度估计图
            #                     depth_data = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            #                     if depth_data is not None:
            #                         # 处理三通道图像：转换为单通道
            #                         if depth_data.ndim == 3:
            #                             # 如果是RGB图像，转换为灰度图
            #                             depth_data = cv2.cvtColor(depth_data, cv2.COLOR_BGR2GRAY)
            #
            #                         # 转换为tensor并归一化
            #                         depth_tensor = torch.from_numpy(depth_data.astype(np.float32)).to("cuda")
            #                         if depth_tensor.max() > 1.0:
            #                             depth_tensor = depth_tensor / 255.0
            #
            #                         # 确保形状匹配 [1, H, W]
            #                         if depth_tensor.dim() == 2:
            #                             depth_tensor = depth_tensor.unsqueeze(0)
            #
            #                         # 调整尺寸以匹配预测深度
            #                         gt_depth_norm = _maybe_resize_like(depth_tensor, pred_depth_norm)
            #                         break
            #
            #     # 如果找到了预计算的深度估计图，使用它；否则回退到实时估计
            #     if gt_depth_norm is not None:
            #         # 对预计算的深度图也进行直方图归一化
            #         gt_depth_norm = thermal_histogram_normalization_tensor(gt_depth_norm)
            #     else:
            #         # 回退到实时深度估计
            #         gt_gray = _to_gray_tensor(gt_image_2)  # GT 热图转灰度
            #         gt_depth = depth_estimator(gt_gray)
            #         gt_depth_norm = thermal_histogram_normalization_tensor(gt_depth)
            #
            #     loss_dispdepth = l1_loss(pred_depth_norm, gt_depth_norm) + (1.0 - ssim(pred_depth_norm, gt_depth_norm))

        # # 修改总损失计算，添加衰减因子
        # total_loss = (loss_Trec +
        #               decay_factor * opt.lambda_tr * loss_TRGB +
        #               decay_factor * opt.lambda_td * loss_TD +
        #               opt.lambda_disp * loss_dispdepth +
        #               decay_factor * opt.lambda_depth_render * loss_depth_render)
        total_loss = (loss_Trec +
                      decay_factor * opt.lambda_tr * loss_TRGB +
                      decay_factor * opt.lambda_td * loss_TD +
                      decay_factor * opt.lambda_depth_render * loss_depth_render)

        total_loss.backward()
        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * total_loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                postfix = {
                    "Loss": f"{ema_loss_for_log:.6f}",
                    "Trec": f"{loss_Trec.item():.4f}",
                    "TRGB": f"{loss_TRGB.item():.4f}",
                    "TD": f"{loss_TD.item():.4f}",
                    # "DispDepth": f"{loss_dispdepth.item():.4f}",
                }
                progress_bar.set_postfix(postfix)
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


def training_report(tb_writer, iteration, Ll1_1, loss_1, Ll1_2, loss_2,
                    l1_loss_func, elapsed, testing_iterations, scene_2,
                    renderFunc, renderArgs):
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

    # 🔹 新增：DispNet 相关参数（默认值与你之前命令一致）
    parser.add_argument("--pretrained-dispnet", type=str,
                        default="indoor_model/dispnet_disp_model_best.pth.tar",
                        help="pretrained DispNet path")
    parser.add_argument("--dataset-dir", type=str, default="my_data/train",
                        help="Dataset directory (仅保留以兼容 test_disp 参数)")
    parser.add_argument("--output-dir", type=str, default="depth_result",
                        help="Output directory (仅保留以兼容 test_disp 参数)")
    parser.add_argument('--resnet-layers', type=int, default=18, choices=[18, 50],
                        help="Depth network architecture.")
    parser.add_argument("--img-height", type=int, default=480)
    parser.add_argument("--img-width", type=int, default=640)
    parser.add_argument("--lambda-disp", type=float, default=0.5,
                        help="Weight for DispNet-based depth loss")

    # 新增：深度渲染损失权重
    parser.add_argument("--lambda-depth-render", type=float, default=0.5,
                        help="Weight for depth rendering loss (L1 + SSIM with GT depth)")

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # 初始化 DispNet
    depth_estimator = DepthEstimator(args.pretrained_dispnet, args.resnet_layers, device="cuda")

    training(lp.extract(args), op.extract(args), pp.extract(args),
             args.test_iterations, args.save_iterations,
             args.checkpoint_iterations, args.start_checkpoint,
             args.debug_from, depth_estimator)

    print("\nTraining complete.")
=======
import os
import io
import cv2
import math
import torch
import time
import sys
import uuid
import numpy as np
from typing import Optional, Tuple
from random import randint
from tqdm import tqdm
from argparse import ArgumentParser, Namespace

from utils.loss_utils import l1_loss, ssim, smoothness_loss
from gaussian_renderer import render, render_depth, network_gui
from scene import Scene_2, GaussianModel
from utils.general_utils import safe_state
from utils.image_utils import psnr
from lpipsPyTorch import lpips
from arguments import ModelParams, PipelineParams, OptimizationParams

#对两种深度估计图进行归一化处理，放大细节
def thermal_histogram_normalization_tensor(depth_tensor, Nbin=60):
    """
    对深度张量应用直方图归一化处理
    输入: depth_tensor [1, H, W] 或 [H, W]
    输出: 归一化后的深度张量，形状相同
    """
    # 转换为numpy数组处理
    if depth_tensor.dim() == 3:
        depth_np = depth_tensor.squeeze(0).cpu().numpy()
    else:
        depth_np = depth_tensor.cpu().numpy()

    # 应用直方图归一化
    depth_np_normalized = thermal_histogram_normalization(depth_np, Nbin)

    # 转换回tensor
    depth_normalized = torch.from_numpy(depth_np_normalized).float().to(depth_tensor.device)

    if depth_tensor.dim() == 3:
        depth_normalized = depth_normalized.unsqueeze(0)

    return depth_normalized


def thermal_histogram_normalization(I, Nbin=60):
    """
    应用直方图归一化处理，支持单通道图像
    """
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

    # 转换到0-255范围并应用CLAHE
    y_new = (y_new * 255).clip(0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(16, 16))
    y_new = clahe.apply(y_new)

    return y_new.astype(np.float32) / 255.0  # 归一化到[0,1]


# -------------------------
# 引入 DispNet 模型
# -------------------------
sys.path.append("./common/")
import models


class DepthEstimator:
    """包装 DispNet，用于热图深度估计"""
    def __init__(self, pretrained_path: str, resnet_layers: int = 18, device="cuda"):
        self.device = device
        disp_pose_net = models.DispPoseResNet(resnet_layers, False, num_channel=1).to(device)
        self.disp_net = disp_pose_net.DispResNet
        weights = torch.load(pretrained_path, map_location="cpu")
        self.disp_net.load_state_dict(weights["state_dict"])
        self.disp_net.eval().to(device)

    @torch.no_grad()
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """
        输入: [C,H,W] 热图，float [0,1]
        输出: [1,H,W] 深度图
        """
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


#新增转化灰度
def _to_gray_tensor(img: torch.Tensor) -> torch.Tensor:
    """确保 [C,H,W] → [1,H,W]"""
    if img.shape[0] == 3:
        r, g, b = img[0:1], img[1:2], img[2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
    else:
        y = img[0:1]
    return y
# ------------------------------
# 工具：张量/图像预处理与结构一致损失
# ------------------------------

def _to_gray01(img: torch.Tensor) -> torch.Tensor:
    assert img.dim() == 3, "expect [C,H,W]"
    if img.shape[0] == 3:
        r, g, b = img[0:1], img[1:2], img[2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
    else:
        y = img[0:1]
    ymin, ymax = torch.quantile(y, torch.tensor(0.01, device=y.device)), torch.quantile(y, torch.tensor(0.99, device=y.device))
    y = (y - ymin) / (ymax - ymin + 1e-6)
    y = y.clamp(0.0, 1.0)
    return y


def _sobel_kernels(device):
    kx = torch.tensor([[1, 0, -1],
                       [2, 0, -2],
                       [1, 0, -1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    ky = torch.tensor([[1,  2,  1],
                       [0,  0,  0],
                       [-1, -2, -1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    return kx, ky


def _grad_and_edge(img_gray01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    C, H, W = img_gray01.shape
    kx, ky = _sobel_kernels(img_gray01.device)
    gx = torch.nn.functional.conv2d(img_gray01.unsqueeze(0), kx, padding=1).squeeze(0)
    gy = torch.nn.functional.conv2d(img_gray01.unsqueeze(0), ky, padding=1).squeeze(0)
    edge = torch.sqrt(gx * gx + gy * gy + 1e-6)
    return gx, gy, edge


def structural_consistency_loss(pred: torch.Tensor, target: torch.Tensor,
                                w_edge: float = 1.0, w_gradcos: float = 0.5) -> torch.Tensor:
    gp = _to_gray01(pred)
    gt = _to_gray01(target)
    gpx, gpy, ep = _grad_and_edge(gp)
    gtx, gty, et = _grad_and_edge(gt)
    edge_l1 = torch.mean(torch.abs(ep - et))
    dot = gpx * gtx + gpy * gty
    np_ = torch.sqrt(gpx * gpx + gpy * gpy + 1e-6)
    nt = torch.sqrt(gtx * gtx + gty * gty + 1e-6)
    cos_sim = dot / (np_ * nt + 1e-6)
    grad_cos = torch.mean(1.0 - cos_sim)
    return w_edge * edge_l1 + w_gradcos * grad_cos


def _maybe_resize_like(img: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if img.shape[-2:] == ref.shape[-2:]:
        return img
    img = img.unsqueeze(0)
    out = torch.nn.functional.interpolate(img, size=ref.shape[-2:], mode="bilinear", align_corners=False)
    return out.squeeze(0)


def _try_load_image_from_disk(path: str) -> Optional[torch.Tensor]:
    if not os.path.isfile(path):
        return None
    data = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if data is None:
        return None
    if data.ndim == 2:
        img = torch.from_numpy(data.astype(np.float32))
        if img.max() > 1.0:
            img = img / float(np.iinfo(data.dtype).max)
        return img.unsqueeze(0)
    else:
        data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB).astype(np.float32)
        if data.max() > 1.0:
            data = data / 255.0
        t = torch.from_numpy(np.transpose(data, (2, 0, 1)))
        return t


def _fetch_pair_images(dataset, cam, pred_Tstar: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    device = pred_Tstar.device
    rgb, dep = None, None
    if hasattr(cam, "rgb_image") and cam.rgb_image is not None:
        rgb = cam.rgb_image.cuda()
    if hasattr(cam, "depth_image") and cam.depth_image is not None:
        dep = cam.depth_image.cuda()
    image_name = getattr(cam, "image_name", None)
    if image_name is None and hasattr(cam, "image_path"):
        image_name = os.path.basename(cam.image_path)
    base = dataset.source_path if hasattr(dataset, "source_path") else None
    if base and image_name:
        rgb_paths = [
            os.path.join(base, "rgb", image_name),
            os.path.join(base, "raw_images", image_name),
        ]
        dep_paths = [
            os.path.join(base, "depth", image_name),
            os.path.join(base, "rgbdepth", image_name),
            os.path.join(base, "thermaldepth", image_name),
        ]
        if rgb is None:
            for p in rgb_paths:
                t = _try_load_image_from_disk(p)
                if t is not None:
                    rgb = t
                    break
        if dep is None:
            for p in dep_paths:
                t = _try_load_image_from_disk(p)
                if t is not None:
                    dep = t
                    break
    if rgb is not None:
        rgb = _maybe_resize_like(rgb, pred_Tstar).to(device)
    if dep is not None:
        dep = _maybe_resize_like(dep, pred_Tstar).to(device)
    return rgb, dep


# ------------------------------
# 训练主逻辑
# ------------------------------

def training(dataset, opt, pipe, testing_iterations, saving_iterations,
             checkpoint_iterations, checkpoint, debug_from, depth_estimator):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)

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

    # 在训练循环开始前添加衰减相关的参数
    total_iterations = opt.iterations
    decay_start_iter = first_iter  # 通常为0或1
    decay_end_iter = opt.iterations  # 衰减到最后的迭代次数

    for iteration in range(first_iter, opt.iterations + 1):
        # 计算衰减因子（从1线性衰减到0）
        if iteration < decay_end_iter:
            decay_factor = 1.0 - (iteration - decay_start_iter) / (decay_end_iter - decay_start_iter)
            decay_factor = max(0.0, decay_factor)  # 确保不小于0
        else:
            decay_factor = 0.0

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

        # 渲染热图 T*
        render_pkg_2 = render(viewpoint_cam_2, gaussians_2, pipe, bg)
        image_2 = render_pkg_2["render"]
        viewspace_point_tensor_2 = render_pkg_2["viewspace_points"]
        visibility_filter_2 = render_pkg_2["visibility_filter"]
        radii_2 = render_pkg_2["radii"]

        # 先获取配对的 RGB 和深度图像
        rgb_img, d_img = _fetch_pair_images(dataset, viewpoint_cam_2, image_2)

        # 新增：渲染深度图（使用安全的方式）
        loss_depth_render = torch.tensor(0.0, device="cuda")
        if d_img is not None:
            try:
                # 使用 torch.no_grad() 和异常处理来避免 CUDA 错误
                with torch.no_grad():
                    depth_render_pkg = render_depth(viewpoint_cam_2, gaussians_2, pipe, bg)
                    rendered_depth = depth_render_pkg["render"].detach()  # [1, H, W]

                # 检查并处理异常值
                if torch.isnan(rendered_depth).any() or torch.isinf(rendered_depth).any():
                    print(f"Warning: Rendered depth contains NaN or Inf values at iteration {iteration}")
                    rendered_depth = torch.nan_to_num(rendered_depth, nan=0.0, posinf=1.0, neginf=0.0)

                # 调整深度图像尺寸以匹配渲染深度
                d_img_resized = _maybe_resize_like(d_img, rendered_depth)

                # 计算 L1 + SSIM 损失
                loss_depth_render = l1_loss(rendered_depth, d_img_resized) + \
                                    (1.0 - ssim(rendered_depth, d_img_resized))

            except RuntimeError as e:
                if "CUDA" in str(e):
                    print(f"CUDA error in depth rendering at iteration {iteration}: {e}")
                    print("Skipping depth rendering for this iteration")
                else:
                    print(f"Other error in depth rendering: {e}")
                loss_depth_render = torch.tensor(0.0, device="cuda")
            except Exception as e:
                print(f"Unexpected error in depth rendering: {e}")
                loss_depth_render = torch.tensor(0.0, device="cuda")

        # GT 热图
        gt_image_2 = viewpoint_cam_2.original_image.cuda()

        # 损失 1: 热图重建
        smoothloss_thermal = smoothness_loss(image_2)
        Ll1_2 = l1_loss(image_2, gt_image_2)
        loss_Trec = (1.0 - opt.lambda_dssim) * Ll1_2 + opt.lambda_dssim * (1.0 - ssim(image_2, gt_image_2))
        loss_Trec = loss_Trec + opt.lambda_smooth * smoothloss_thermal

        # # RGB / Depth 结构一致 提前定义了
        # rgb_img, d_img = _fetch_pair_images(dataset, viewpoint_cam_2, image_2)

        loss_TRGB = torch.tensor(0.0, device="cuda")
        if rgb_img is not None:
            loss_TRGB = structural_consistency_loss(image_2.detach(), rgb_img,
                                                    w_edge=opt.w_edge, w_gradcos=opt.w_gradcos)

        loss_TD = torch.tensor(0.0, device="cuda")
        if d_img is not None:
            loss_TD = structural_consistency_loss(image_2.detach(), d_img,
                                                  w_edge=opt.w_edge, w_gradcos=opt.w_gradcos)

            # # --------- DispNet 深度估计 loss ----------thermal渲染和thermal GT的深度估计差值
            # loss_dispdepth = torch.tensor(0.0, device="cuda")
            # if depth_estimator is not None:
            #     # 对渲染的热成像进行深度估计
            #     pred_gray = _to_gray_tensor(image_2)  # 渲染结果转灰度
            #     pred_depth = depth_estimator(pred_gray)
            #     pred_depth_norm = thermal_histogram_normalization_tensor(pred_depth)
            #
            #     # 从depthesti文件夹中读取预计算的深度估计图
            #     image_name = getattr(viewpoint_cam_2, "image_name", None)
            #     if image_name is None and hasattr(viewpoint_cam_2, "image_path"):
            #         image_name = os.path.basename(viewpoint_cam_2.image_path)
            #
            #     gt_depth_norm = None
            #     if image_name:
            #         # 构建depthesti文件夹路径
            #         base_path = dataset.source_path if hasattr(dataset, "source_path") else None
            #         if base_path:
            #             # 尝试在depthesti/train和depthesti/test中查找
            #             possible_paths = [
            #                 os.path.join(base_path, "depthesti", "train", image_name),
            #                 os.path.join(base_path, "depthesti", "test", image_name),
            #                 os.path.join(base_path, "depthesti", image_name),
            #             ]
            #
            #             # 确保文件扩展名是png
            #             for path in possible_paths:
            #                 if not path.lower().endswith('.png'):
            #                     path = os.path.splitext(path)[0] + '.png'
            #
            #                 if os.path.isfile(path):
            #                     # 读取深度估计图
            #                     depth_data = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            #                     if depth_data is not None:
            #                         # 处理三通道图像：转换为单通道
            #                         if depth_data.ndim == 3:
            #                             # 如果是RGB图像，转换为灰度图
            #                             depth_data = cv2.cvtColor(depth_data, cv2.COLOR_BGR2GRAY)
            #
            #                         # 转换为tensor并归一化
            #                         depth_tensor = torch.from_numpy(depth_data.astype(np.float32)).to("cuda")
            #                         if depth_tensor.max() > 1.0:
            #                             depth_tensor = depth_tensor / 255.0
            #
            #                         # 确保形状匹配 [1, H, W]
            #                         if depth_tensor.dim() == 2:
            #                             depth_tensor = depth_tensor.unsqueeze(0)
            #
            #                         # 调整尺寸以匹配预测深度
            #                         gt_depth_norm = _maybe_resize_like(depth_tensor, pred_depth_norm)
            #                         break
            #
            #     # 如果找到了预计算的深度估计图，使用它；否则回退到实时估计
            #     if gt_depth_norm is not None:
            #         # 对预计算的深度图也进行直方图归一化
            #         gt_depth_norm = thermal_histogram_normalization_tensor(gt_depth_norm)
            #     else:
            #         # 回退到实时深度估计
            #         gt_gray = _to_gray_tensor(gt_image_2)  # GT 热图转灰度
            #         gt_depth = depth_estimator(gt_gray)
            #         gt_depth_norm = thermal_histogram_normalization_tensor(gt_depth)
            #
            #     loss_dispdepth = l1_loss(pred_depth_norm, gt_depth_norm) + (1.0 - ssim(pred_depth_norm, gt_depth_norm))

        # # 修改总损失计算，添加衰减因子
        # total_loss = (loss_Trec +
        #               decay_factor * opt.lambda_tr * loss_TRGB +
        #               decay_factor * opt.lambda_td * loss_TD +
        #               opt.lambda_disp * loss_dispdepth +
        #               decay_factor * opt.lambda_depth_render * loss_depth_render)
        total_loss = (loss_Trec +
                      decay_factor * opt.lambda_tr * loss_TRGB +
                      decay_factor * opt.lambda_td * loss_TD +
                      decay_factor * opt.lambda_depth_render * loss_depth_render)

        total_loss.backward()
        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * total_loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                postfix = {
                    "Loss": f"{ema_loss_for_log:.6f}",
                    "Trec": f"{loss_Trec.item():.4f}",
                    "TRGB": f"{loss_TRGB.item():.4f}",
                    "TD": f"{loss_TD.item():.4f}",
                    # "DispDepth": f"{loss_dispdepth.item():.4f}",
                }
                progress_bar.set_postfix(postfix)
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


def training_report(tb_writer, iteration, Ll1_1, loss_1, Ll1_2, loss_2,
                    l1_loss_func, elapsed, testing_iterations, scene_2,
                    renderFunc, renderArgs):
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

    # 🔹 新增：DispNet 相关参数（默认值与你之前命令一致）
    parser.add_argument("--pretrained-dispnet", type=str,
                        default="indoor_model/dispnet_disp_model_best.pth.tar",
                        help="pretrained DispNet path")
    parser.add_argument("--dataset-dir", type=str, default="my_data/train",
                        help="Dataset directory (仅保留以兼容 test_disp 参数)")
    parser.add_argument("--output-dir", type=str, default="depth_result",
                        help="Output directory (仅保留以兼容 test_disp 参数)")
    parser.add_argument('--resnet-layers', type=int, default=18, choices=[18, 50],
                        help="Depth network architecture.")
    parser.add_argument("--img-height", type=int, default=480)
    parser.add_argument("--img-width", type=int, default=640)
    parser.add_argument("--lambda-disp", type=float, default=0.5,
                        help="Weight for DispNet-based depth loss")

    # 新增：深度渲染损失权重
    parser.add_argument("--lambda-depth-render", type=float, default=0.5,
                        help="Weight for depth rendering loss (L1 + SSIM with GT depth)")

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # 初始化 DispNet
    depth_estimator = DepthEstimator(args.pretrained_dispnet, args.resnet_layers, device="cuda")

    training(lp.extract(args), op.extract(args), pp.extract(args),
             args.test_iterations, args.save_iterations,
             args.checkpoint_iterations, args.start_checkpoint,
             args.debug_from, depth_estimator)

    print("\nTraining complete.")
>>>>>>> 387d0d2 (updated)
