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
# from gaussian_renderer import render, network_gui
from gaussian_renderer import render, render_depth, network_gui
from scene import Scene_2, GaussianModel
from utils.general_utils import safe_state
from utils.image_utils import psnr
from lpipsPyTorch import lpips
from arguments import ModelParams, PipelineParams, OptimizationParams

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


# ------------------------------
# 工具：张量/图像预处理与结构一致损失
# ------------------------------

def _to_gray01(img: torch.Tensor) -> torch.Tensor:
    """
    将 [C,H,W] 图像转为单通道 [1,H,W]，并归一化到 [0,1]。
    - 对 3 通道按亮度: 0.299R+0.587G+0.114B
    - 对 1 通道：线性缩放到 [0,1]
    """
    assert img.dim() == 3, "expect [C,H,W]"
    if img.shape[0] == 3:
        r, g, b = img[0:1], img[1:2], img[2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
    else:
        y = img[0:1]
    # 归一化（鲁棒 min-max）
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
    """
    输入: [1,H,W] in [0,1]
    输出:
      gx, gy: [1,H,W]
      edge:   [1,H,W] = sqrt(gx^2 + gy^2)
    """
    C, H, W = img_gray01.shape
    kx, ky = _sobel_kernels(img_gray01.device)
    gx = torch.nn.functional.conv2d(img_gray01.unsqueeze(0), kx, padding=1).squeeze(0)
    gy = torch.nn.functional.conv2d(img_gray01.unsqueeze(0), ky, padding=1).squeeze(0)
    edge = torch.sqrt(gx * gx + gy * gy + 1e-6)
    return gx, gy, edge


def structural_consistency_loss(pred: torch.Tensor, target: torch.Tensor,
                                w_edge: float = 1.0, w_gradcos: float = 0.5) -> torch.Tensor:
    """
    结构一致性：边缘强度 L1 + 梯度方向余弦损失
    输入:
      pred   - [C,H,W] 任意通道数（会转灰度）
      target - [C,H,W] 任意通道数
    返回:
      标量 loss
    """
    gp = _to_gray01(pred)    # [1,H,W]
    gt = _to_gray01(target)  # [1,H,W]

    gpx, gpy, ep = _grad_and_edge(gp)
    gtx, gty, et = _grad_and_edge(gt)

    # 边缘强度 L1
    edge_l1 = torch.mean(torch.abs(ep - et))

    # 梯度方向余弦
    dot = gpx * gtx + gpy * gty
    np_ = torch.sqrt(gpx * gpx + gpy * gpy + 1e-6)
    nt = torch.sqrt(gtx * gtx + gty * gty + 1e-6)
    cos_sim = dot / (np_ * nt + 1e-6)
    grad_cos = torch.mean(1.0 - cos_sim)  # 1 - cos

    return w_edge * edge_l1 + w_gradcos * grad_cos


# ------------------------------
# 工具：RGB / D 的抓取（来自 Scene_2 或磁盘）
# ------------------------------

def _maybe_resize_like(img: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """把 img 双线性缩放到 ref 的 HxW；img/refs 是 [C,H,W]"""
    if img.shape[-2:] == ref.shape[-2:]:
        return img
    img = img.unsqueeze(0)
    out = torch.nn.functional.interpolate(img, size=ref.shape[-2:], mode="bilinear", align_corners=False)
    return out.squeeze(0)


def _try_load_image_from_disk(path: str) -> Optional[torch.Tensor]:
    """加载为 [C,H,W], float32 [0,1]；失败则返回 None"""
    if not os.path.isfile(path):
        return None
    data = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if data is None:
        return None
    if data.ndim == 2:
        img = torch.from_numpy(data.astype(np.float32))
        # 热/深度等 16 位：统一归一化
        if img.max() > 1.0:
            img = img / float(np.iinfo(data.dtype).max)
        return img.unsqueeze(0)
    else:
        # BGR -> RGB
        data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB).astype(np.float32)
        if data.max() > 1.0:
            data = data / 255.0
        t = torch.from_numpy(np.transpose(data, (2, 0, 1)))
        return t


def _fetch_pair_images(dataset, cam, pred_Tstar: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    返回 (rgb_tensor, depth_tensor)，均为 [C,H,W], float [0,1] on CUDA；若不存在则 None
    优先使用 cam.rgb_image / cam.depth_image，否则尝试从磁盘：
      - {source_path}/rgb/{cam.image_name}
      - {source_path}/depth/{cam.image_name}
      - 备选：rgbdepth/, thermaldepth/
    """
    device = pred_Tstar.device
    rgb, dep = None, None

    # 1) Scene_2 相机里已经有
    if hasattr(cam, "rgb_image") and cam.rgb_image is not None:
        rgb = cam.rgb_image.cuda()
    if hasattr(cam, "depth_image") and cam.depth_image is not None:
        dep = cam.depth_image.cuda()

    # 2) 从磁盘尝试按同名取
    image_name = getattr(cam, "image_name", None)
    if image_name is None and hasattr(cam, "image_path"):
        image_name = os.path.basename(cam.image_path)

    base = dataset.source_path if hasattr(dataset, "source_path") else None
    if base and image_name:
        rgb_paths = [
            os.path.join(base, "rgb", image_name),
            os.path.join(base, "raw_images", image_name),  # 兜底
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

    # 3) 调整大小并上 CUDA
    if rgb is not None:
        rgb = _maybe_resize_like(rgb, pred_Tstar).to(device)
    if dep is not None:
        dep = _maybe_resize_like(dep, pred_Tstar).to(device)

    return rgb, dep


# ------------------------------
# 训练主逻辑
# ------------------------------

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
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

        # 渲染热图 T*
        render_pkg_2 = render(viewpoint_cam_2, gaussians_2, pipe, bg)
        image_2 = render_pkg_2["render"]                  # T*
        viewspace_point_tensor_2 = render_pkg_2["viewspace_points"]
        visibility_filter_2 = render_pkg_2["visibility_filter"]
        radii_2 = render_pkg_2["radii"]

        # GT 热图（T）
        gt_image_2 = viewpoint_cam_2.original_image.cuda()

        # --------- 损失 1：热图重建 (T vs T*) ----------
        smoothloss_thermal = smoothness_loss(image_2)
        Ll1_2 = l1_loss(image_2, gt_image_2)
        loss_Trec = (1.0 - opt.lambda_dssim) * Ll1_2 + opt.lambda_dssim * (1.0 - ssim(image_2, gt_image_2))
        loss_Trec = loss_Trec + opt.lambda_smooth * smoothloss_thermal

        # --------- 取配对的 RGB / D（若有） ----------
        rgb_img, d_img = _fetch_pair_images(dataset, viewpoint_cam_2, image_2)

        # --------- 损失 2：T* vs RGB 结构一致 ----------
        loss_TRGB = torch.tensor(0.0, device="cuda")
        if rgb_img is not None:
            loss_TRGB = structural_consistency_loss(image_2.detach(), rgb_img,
                                                    w_edge=opt.w_edge, w_gradcos=opt.w_gradcos)

        # --------- 损失 3：T* vs D 结构一致 ----------
        loss_TD = torch.tensor(0.0, device="cuda")
        if d_img is not None:
            # D 可能是 16-bit 单通道，上一节 _to_gray01 会处理
            loss_TD = structural_consistency_loss(image_2.detach(), d_img,
                                                  w_edge=opt.w_edge, w_gradcos=opt.w_gradcos)

        # --------- 总损失 ----------
        total_loss = loss_Trec + opt.lambda_tr * loss_TRGB + opt.lambda_td * loss_TD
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
                }
                progress_bar.set_postfix(postfix)
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            training_report(tb_writer, iteration, Ll1_2, total_loss, Ll1_2, total_loss, l1_loss,
                            iter_start.elapsed_time(iter_end), testing_iterations, scene_2, render, (pipe, background))

            # densify / prune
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

    # 原有参数
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7000, 30000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7000, 30000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)

    # # 新增：损失权重
    # parser.add_argument("--lambda_smooth", type=float, default=0.6, help="smoothness weight for thermal")
    # parser.add_argument("--lambda_tr", type=float, default=0.3, help="weight for T* vs RGB structural consistency")
    # parser.add_argument("--lambda_td", type=float, default=0.3, help="weight for T* vs D structural consistency")
    # parser.add_argument("--w_edge", type=float, default=1.0, help="edge L1 weight in structural loss")
    # parser.add_argument("--w_gradcos", type=float, default=0.5, help="grad-direction cosine weight in structural loss")

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations,
             args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)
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
# from gaussian_renderer import render, network_gui
from gaussian_renderer import render, render_depth, network_gui
from scene import Scene_2, GaussianModel
from utils.general_utils import safe_state
from utils.image_utils import psnr
from lpipsPyTorch import lpips
from arguments import ModelParams, PipelineParams, OptimizationParams

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


# ------------------------------
# 工具：张量/图像预处理与结构一致损失
# ------------------------------

def _to_gray01(img: torch.Tensor) -> torch.Tensor:
    """
    将 [C,H,W] 图像转为单通道 [1,H,W]，并归一化到 [0,1]。
    - 对 3 通道按亮度: 0.299R+0.587G+0.114B
    - 对 1 通道：线性缩放到 [0,1]
    """
    assert img.dim() == 3, "expect [C,H,W]"
    if img.shape[0] == 3:
        r, g, b = img[0:1], img[1:2], img[2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
    else:
        y = img[0:1]
    # 归一化（鲁棒 min-max）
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
    """
    输入: [1,H,W] in [0,1]
    输出:
      gx, gy: [1,H,W]
      edge:   [1,H,W] = sqrt(gx^2 + gy^2)
    """
    C, H, W = img_gray01.shape
    kx, ky = _sobel_kernels(img_gray01.device)
    gx = torch.nn.functional.conv2d(img_gray01.unsqueeze(0), kx, padding=1).squeeze(0)
    gy = torch.nn.functional.conv2d(img_gray01.unsqueeze(0), ky, padding=1).squeeze(0)
    edge = torch.sqrt(gx * gx + gy * gy + 1e-6)
    return gx, gy, edge


def structural_consistency_loss(pred: torch.Tensor, target: torch.Tensor,
                                w_edge: float = 1.0, w_gradcos: float = 0.5) -> torch.Tensor:
    """
    结构一致性：边缘强度 L1 + 梯度方向余弦损失
    输入:
      pred   - [C,H,W] 任意通道数（会转灰度）
      target - [C,H,W] 任意通道数
    返回:
      标量 loss
    """
    gp = _to_gray01(pred)    # [1,H,W]
    gt = _to_gray01(target)  # [1,H,W]

    gpx, gpy, ep = _grad_and_edge(gp)
    gtx, gty, et = _grad_and_edge(gt)

    # 边缘强度 L1
    edge_l1 = torch.mean(torch.abs(ep - et))

    # 梯度方向余弦
    dot = gpx * gtx + gpy * gty
    np_ = torch.sqrt(gpx * gpx + gpy * gpy + 1e-6)
    nt = torch.sqrt(gtx * gtx + gty * gty + 1e-6)
    cos_sim = dot / (np_ * nt + 1e-6)
    grad_cos = torch.mean(1.0 - cos_sim)  # 1 - cos

    return w_edge * edge_l1 + w_gradcos * grad_cos


# ------------------------------
# 工具：RGB / D 的抓取（来自 Scene_2 或磁盘）
# ------------------------------

def _maybe_resize_like(img: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """把 img 双线性缩放到 ref 的 HxW；img/refs 是 [C,H,W]"""
    if img.shape[-2:] == ref.shape[-2:]:
        return img
    img = img.unsqueeze(0)
    out = torch.nn.functional.interpolate(img, size=ref.shape[-2:], mode="bilinear", align_corners=False)
    return out.squeeze(0)


def _try_load_image_from_disk(path: str) -> Optional[torch.Tensor]:
    """加载为 [C,H,W], float32 [0,1]；失败则返回 None"""
    if not os.path.isfile(path):
        return None
    data = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if data is None:
        return None
    if data.ndim == 2:
        img = torch.from_numpy(data.astype(np.float32))
        # 热/深度等 16 位：统一归一化
        if img.max() > 1.0:
            img = img / float(np.iinfo(data.dtype).max)
        return img.unsqueeze(0)
    else:
        # BGR -> RGB
        data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB).astype(np.float32)
        if data.max() > 1.0:
            data = data / 255.0
        t = torch.from_numpy(np.transpose(data, (2, 0, 1)))
        return t


def _fetch_pair_images(dataset, cam, pred_Tstar: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    返回 (rgb_tensor, depth_tensor)，均为 [C,H,W], float [0,1] on CUDA；若不存在则 None
    优先使用 cam.rgb_image / cam.depth_image，否则尝试从磁盘：
      - {source_path}/rgb/{cam.image_name}
      - {source_path}/depth/{cam.image_name}
      - 备选：rgbdepth/, thermaldepth/
    """
    device = pred_Tstar.device
    rgb, dep = None, None

    # 1) Scene_2 相机里已经有
    if hasattr(cam, "rgb_image") and cam.rgb_image is not None:
        rgb = cam.rgb_image.cuda()
    if hasattr(cam, "depth_image") and cam.depth_image is not None:
        dep = cam.depth_image.cuda()

    # 2) 从磁盘尝试按同名取
    image_name = getattr(cam, "image_name", None)
    if image_name is None and hasattr(cam, "image_path"):
        image_name = os.path.basename(cam.image_path)

    base = dataset.source_path if hasattr(dataset, "source_path") else None
    if base and image_name:
        rgb_paths = [
            os.path.join(base, "rgb", image_name),
            os.path.join(base, "raw_images", image_name),  # 兜底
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

    # 3) 调整大小并上 CUDA
    if rgb is not None:
        rgb = _maybe_resize_like(rgb, pred_Tstar).to(device)
    if dep is not None:
        dep = _maybe_resize_like(dep, pred_Tstar).to(device)

    return rgb, dep


# ------------------------------
# 训练主逻辑
# ------------------------------

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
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

        # 渲染热图 T*
        render_pkg_2 = render(viewpoint_cam_2, gaussians_2, pipe, bg)
        image_2 = render_pkg_2["render"]                  # T*
        viewspace_point_tensor_2 = render_pkg_2["viewspace_points"]
        visibility_filter_2 = render_pkg_2["visibility_filter"]
        radii_2 = render_pkg_2["radii"]

        # GT 热图（T）
        gt_image_2 = viewpoint_cam_2.original_image.cuda()

        # --------- 损失 1：热图重建 (T vs T*) ----------
        smoothloss_thermal = smoothness_loss(image_2)
        Ll1_2 = l1_loss(image_2, gt_image_2)
        loss_Trec = (1.0 - opt.lambda_dssim) * Ll1_2 + opt.lambda_dssim * (1.0 - ssim(image_2, gt_image_2))
        loss_Trec = loss_Trec + opt.lambda_smooth * smoothloss_thermal

        # --------- 取配对的 RGB / D（若有） ----------
        rgb_img, d_img = _fetch_pair_images(dataset, viewpoint_cam_2, image_2)

        # --------- 损失 2：T* vs RGB 结构一致 ----------
        loss_TRGB = torch.tensor(0.0, device="cuda")
        if rgb_img is not None:
            loss_TRGB = structural_consistency_loss(image_2.detach(), rgb_img,
                                                    w_edge=opt.w_edge, w_gradcos=opt.w_gradcos)

        # --------- 损失 3：T* vs D 结构一致 ----------
        loss_TD = torch.tensor(0.0, device="cuda")
        if d_img is not None:
            # D 可能是 16-bit 单通道，上一节 _to_gray01 会处理
            loss_TD = structural_consistency_loss(image_2.detach(), d_img,
                                                  w_edge=opt.w_edge, w_gradcos=opt.w_gradcos)

        # --------- 总损失 ----------
        total_loss = loss_Trec + opt.lambda_tr * loss_TRGB + opt.lambda_td * loss_TD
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
                }
                progress_bar.set_postfix(postfix)
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            training_report(tb_writer, iteration, Ll1_2, total_loss, Ll1_2, total_loss, l1_loss,
                            iter_start.elapsed_time(iter_end), testing_iterations, scene_2, render, (pipe, background))

            # densify / prune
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

    # 原有参数
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7000, 30000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7000, 30000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)

    # # 新增：损失权重
    # parser.add_argument("--lambda_smooth", type=float, default=0.6, help="smoothness weight for thermal")
    # parser.add_argument("--lambda_tr", type=float, default=0.3, help="weight for T* vs RGB structural consistency")
    # parser.add_argument("--lambda_td", type=float, default=0.3, help="weight for T* vs D structural consistency")
    # parser.add_argument("--w_edge", type=float, default=1.0, help="edge L1 weight in structural loss")
    # parser.add_argument("--w_gradcos", type=float, default=0.5, help="grad-direction cosine weight in structural loss")

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations,
             args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)
    print("\nTraining complete.")
>>>>>>> 387d0d2 (updated)
