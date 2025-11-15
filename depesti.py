<<<<<<< HEAD
import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
import argparse
import sys
from typing import Optional, List, Tuple

# 添加 common 路径以导入 DispNet 模型
sys.path.append("./common/")
import models


class DepthEstimationProcessor:
    """深度估计处理器，用于处理整个文件夹的图片"""

    def __init__(self, pretrained_path: str, resnet_layers: int = 18, device="cuda"):
        self.device = device
        # 初始化 DispNet 模型
        disp_pose_net = models.DispPoseResNet(resnet_layers, False, num_channel=1).to(device)
        self.disp_net = disp_pose_net.DispResNet
        weights = torch.load(pretrained_path, map_location="cpu")
        self.disp_net.load_state_dict(weights["state_dict"])
        self.disp_net.eval().to(device)
        print(f"Depth estimator loaded from {pretrained_path}")

    def _to_gray_tensor(self, img: torch.Tensor) -> torch.Tensor:
        """将图像转换为灰度张量 [C,H,W] → [1,H,W]"""
        if img.shape[0] == 3:
            r, g, b = img[0:1], img[1:2], img[2:3]
            y = 0.299 * r + 0.587 * g + 0.114 * b
        else:
            y = img[0:1]
        return y

    def _thermal_histogram_normalization(self, I, Nbin=60):
        """
        应用直方图归一化处理，支持单通道图像
        与 SCG.py 中的实现完全一致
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
        y_new = (y_new * 255).clip(0, 255).ast(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(16, 16))
        y_new = clahe.apply(y_new)

        return y_new.astype(np.float32) / 255.0  # 归一化到[0,1]

    def _thermal_histogram_normalization_tensor(self, depth_tensor, Nbin=60):
        """
        对深度张量应用直方图归一化处理
        输入: depth_tensor [1, H, W] 或 [H, W]
        输出: 归一化后的深度张量，形状相同
        """
        # 转换为numpy数组处理
        if depth_tensor.dim() == 3:
            depth_np = depth_tensor.squeeze(0).detach().cpu().numpy()
        else:
            depth_np = depth_tensor.detach().cpu().numpy()

        # 应用直方图归一化
        depth_np_normalized = self._thermal_histogram_normalization(depth_np, Nbin)

        # 转换回tensor
        depth_normalized = torch.from_numpy(depth_np_normalized).float().to(depth_tensor.device)

        if depth_tensor.dim() == 3:
            depth_normalized = depth_normalized.unsqueeze(0)

        return depth_normalized

    def _load_image(self, image_path: str) -> Optional[torch.Tensor]:
        """加载图像并转换为张量"""
        if not os.path.isfile(image_path):
            return None

        data = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if data is None:
            return None

        if data.ndim == 2:
            # 单通道图像
            img = torch.from_numpy(data.astype(np.float32))
            if img.max() > 1.0:
                img = img / float(np.iinfo(data.dtype).max)
            return img.unsqueeze(0)
        else:
            # 多通道图像
            data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB).astype(np.float32)
            if data.max() > 1.0:
                data = data / 255.0
            t = torch.from_numpy(np.transpose(data, (2, 0, 1)))
            return t

    def _get_image_files(self, folder_path: str) -> List[str]:
        """获取文件夹中的所有图像文件"""
        image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif']
        image_files = []
        for root, _, files in os.walk(folder_path):
            for file in files:
                if any(file.lower().endswith(ext) for ext in image_extensions):
                    image_files.append(os.path.join(root, file))
        return image_files

    def _save_tensor_as_image(self, tensor: torch.Tensor, output_path: str, is_gray: bool = True):
        """保存张量为图像文件"""
        if tensor.dim() == 3:
            tensor = tensor.squeeze(0)

        # 使用 detach() 分离梯度计算
        tensor_np = tensor.detach().cpu().numpy()

        if is_gray:
            # 保存为16位灰度图像
            tensor_np = (tensor_np * 65535).astype(np.uint16)
        else:
            # 保存为16位灰度图像
            tensor_np = (tensor_np * 65535).astype(np.uint16)

        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, tensor_np)

    @torch.no_grad()
    def process_single_image(self, image_path: str) -> Tuple[
        Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """处理单张图像：灰度转换、深度估计、归一化，返回三个结果"""
        # 加载图像
        img_tensor = self._load_image(image_path)
        if img_tensor is None:
            print(f"无法加载图像: {image_path}")
            return None, None, None

        # 第一步：转换为灰度图
        gray_tensor = self._to_gray_tensor(img_tensor)

        # 第二步：深度估计
        if gray_tensor.dim() == 3:
            gray_input = gray_tensor.unsqueeze(0)  # [1,1,H,W]
        else:
            gray_input = gray_tensor.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]

        x = (gray_input - 0.45) / 0.225
        x = x.to(self.device)
        disp = self.disp_net(x)  # [1,1,H,W]
        depth = 1.0 / (disp + 1e-6)  # [1,1,H,W]
        depth_tensor = depth.squeeze(0)  # [1,H,W]

        # 第三步：直方图归一化
        depth_normalized = self._thermal_histogram_normalization_tensor(depth_tensor)

        return gray_tensor, depth_tensor, depth_normalized

    def process_folder_structure(self, input_folder: str, output_base_folder: str = None):
        """
        处理包含test和train子文件夹的结构，分别保存灰度图、深度图和归一化结果

        Args:
            input_folder: 输入文件夹路径（包含thermal/test和thermal/train子文件夹）
            output_base_folder: 输出基础文件夹路径，默认为input_folder同级目录
        """
        # 设置输出基础文件夹
        if output_base_folder is None:
            base_dir = os.path.dirname(input_folder.rstrip('/'))
            output_base_folder = base_dir

        # 创建三个输出文件夹
        gray_output_folder = os.path.join(output_base_folder, "gray")
        depth_output_folder = os.path.join(output_base_folder, "depth")
        norm_output_folder = os.path.join(output_base_folder, "norm")

        # 检查输入文件夹结构
        train_input_dir = os.path.join(input_folder, "train")
        test_input_dir = os.path.join(input_folder, "test")

        if not os.path.exists(train_input_dir) and not os.path.exists(test_input_dir):
            print(f"警告: 未找到train或test子文件夹，将直接处理 {input_folder}")
            self.process_single_folder(input_folder, gray_output_folder, depth_output_folder, norm_output_folder)
            return

        # 处理train文件夹
        if os.path.exists(train_input_dir):
            train_gray_dir = os.path.join(gray_output_folder, "train")
            train_depth_dir = os.path.join(depth_output_folder, "train")
            train_norm_dir = os.path.join(norm_output_folder, "train")

            print(f"处理train文件夹:")
            print(f"  灰度图: {train_input_dir} -> {train_gray_dir}")
            print(f"  深度图: {train_input_dir} -> {train_depth_dir}")
            print(f"  归一化: {train_input_dir} -> {train_norm_dir}")

            self.process_single_folder(train_input_dir, train_gray_dir, train_depth_dir, train_norm_dir)

        # 处理test文件夹
        if os.path.exists(test_input_dir):
            test_gray_dir = os.path.join(gray_output_folder, "test")
            test_depth_dir = os.path.join(depth_output_folder, "test")
            test_norm_dir = os.path.join(norm_output_folder, "test")

            print(f"处理test文件夹:")
            print(f"  灰度图: {test_input_dir} -> {test_gray_dir}")
            print(f"  深度图: {test_input_dir} -> {test_depth_dir}")
            print(f"  归一化: {test_input_dir} -> {test_norm_dir}")

            self.process_single_folder(test_input_dir, test_gray_dir, test_depth_dir, test_norm_dir)

        print(f"处理完成！结果保存在:")
        print(f"  灰度图: {gray_output_folder}")
        print(f"  深度图: {depth_output_folder}")
        print(f"  归一化: {norm_output_folder}")

    def process_single_folder(self, input_folder: str, gray_output_folder: str,
                              depth_output_folder: str, norm_output_folder: str):
        """处理单个文件夹中的所有图像，分别保存三个步骤的结果"""
        # 创建输出文件夹
        os.makedirs(gray_output_folder, exist_ok=True)
        os.makedirs(depth_output_folder, exist_ok=True)
        os.makedirs(norm_output_folder, exist_ok=True)

        # 获取所有图像文件
        image_files = self._get_image_files(input_folder)

        if not image_files:
            print(f"在文件夹 {input_folder} 中未找到图像文件")
            return

        print(f"找到 {len(image_files)} 个图像文件")

        # 处理每个图像
        success_count = 0
        for image_path in tqdm(image_files, desc=f"处理 {os.path.basename(input_folder)}"):
            try:
                # 保持相对路径结构
                relative_path = os.path.relpath(image_path, input_folder)
                gray_output_path = os.path.join(gray_output_folder, relative_path)
                depth_output_path = os.path.join(depth_output_folder, relative_path)
                norm_output_path = os.path.join(norm_output_folder, relative_path)

                # 处理图像
                gray_result, depth_result, norm_result = self.process_single_image(image_path)

                if gray_result is not None and depth_result is not None and norm_result is not None:
                    # 保存灰度图
                    self._save_tensor_as_image(gray_result, gray_output_path, is_gray=True)

                    # 保存深度图
                    self._save_tensor_as_image(depth_result, depth_output_path, is_gray=True)

                    # 保存归一化结果
                    self._save_tensor_as_image(norm_result, norm_output_path, is_gray=True)

                    success_count += 1
                else:
                    print(f"处理失败: {image_path}")
            except Exception as e:
                print(f"处理 {image_path} 时出错: {e}")

        print(f"{os.path.basename(input_folder)} 处理完成！成功处理 {success_count}/{len(image_files)} 个图像")


def main():
    parser = argparse.ArgumentParser(description="批量处理图像深度估计和归一化")
    parser.add_argument("--input-folder", type=str, required=True,
                        help="输入文件夹路径（包含thermal图像，可以有test/train子文件夹）")
    parser.add_argument("--output-base-folder", type=str, default=None,
                        help="输出基础文件夹路径，默认为输入文件夹同级目录，将在其下创建gray/depth/norm三个文件夹")
    parser.add_argument("--pretrained-dispnet", type=str,
                        default="indoor_model/dispnet_disp_model_best.pth.tar",
                        help="预训练的DispNet模型路径")
    parser.add_argument("--resnet-layers", type=int, default=18, choices=[18, 50],
                        help="ResNet层数")
    parser.add_argument("--device", type=str, default="cuda",
                        help="计算设备 (cuda/cpu)")

    args = parser.parse_args()

    # 检查输入文件夹是否存在
    if not os.path.exists(args.input_folder):
        print(f"错误: 输入文件夹不存在: {args.input_folder}")
        return

    # 初始化处理器
    try:
        processor = DepthEstimationProcessor(
            pretrained_path=args.pretrained_dispnet,
            resnet_layers=args.resnet_layers,
            device=args.device
        )
    except Exception as e:
        print(f"初始化深度估计器失败: {e}")
        print("请确保:")
        print("1. common/ 文件夹存在且包含 models.py")
        print("2. 预训练模型路径正确")
        print("3. 依赖库已安装")
        return

    # 处理文件夹结构
    processor.process_folder_structure(args.input_folder, args.output_base_folder)


if __name__ == "__main__":
=======
import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
import argparse
import sys
from typing import Optional, List, Tuple

# 添加 common 路径以导入 DispNet 模型
sys.path.append("./common/")
import models


class DepthEstimationProcessor:
    """深度估计处理器，用于处理整个文件夹的图片"""

    def __init__(self, pretrained_path: str, resnet_layers: int = 18, device="cuda"):
        self.device = device
        # 初始化 DispNet 模型
        disp_pose_net = models.DispPoseResNet(resnet_layers, False, num_channel=1).to(device)
        self.disp_net = disp_pose_net.DispResNet
        weights = torch.load(pretrained_path, map_location="cpu")
        self.disp_net.load_state_dict(weights["state_dict"])
        self.disp_net.eval().to(device)
        print(f"Depth estimator loaded from {pretrained_path}")

    def _to_gray_tensor(self, img: torch.Tensor) -> torch.Tensor:
        """将图像转换为灰度张量 [C,H,W] → [1,H,W]"""
        if img.shape[0] == 3:
            r, g, b = img[0:1], img[1:2], img[2:3]
            y = 0.299 * r + 0.587 * g + 0.114 * b
        else:
            y = img[0:1]
        return y

    def _thermal_histogram_normalization(self, I, Nbin=60):
        """
        应用直方图归一化处理，支持单通道图像
        与 SCG.py 中的实现完全一致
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
        y_new = (y_new * 255).clip(0, 255).ast(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(16, 16))
        y_new = clahe.apply(y_new)

        return y_new.astype(np.float32) / 255.0  # 归一化到[0,1]

    def _thermal_histogram_normalization_tensor(self, depth_tensor, Nbin=60):
        """
        对深度张量应用直方图归一化处理
        输入: depth_tensor [1, H, W] 或 [H, W]
        输出: 归一化后的深度张量，形状相同
        """
        # 转换为numpy数组处理
        if depth_tensor.dim() == 3:
            depth_np = depth_tensor.squeeze(0).detach().cpu().numpy()
        else:
            depth_np = depth_tensor.detach().cpu().numpy()

        # 应用直方图归一化
        depth_np_normalized = self._thermal_histogram_normalization(depth_np, Nbin)

        # 转换回tensor
        depth_normalized = torch.from_numpy(depth_np_normalized).float().to(depth_tensor.device)

        if depth_tensor.dim() == 3:
            depth_normalized = depth_normalized.unsqueeze(0)

        return depth_normalized

    def _load_image(self, image_path: str) -> Optional[torch.Tensor]:
        """加载图像并转换为张量"""
        if not os.path.isfile(image_path):
            return None

        data = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if data is None:
            return None

        if data.ndim == 2:
            # 单通道图像
            img = torch.from_numpy(data.astype(np.float32))
            if img.max() > 1.0:
                img = img / float(np.iinfo(data.dtype).max)
            return img.unsqueeze(0)
        else:
            # 多通道图像
            data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB).astype(np.float32)
            if data.max() > 1.0:
                data = data / 255.0
            t = torch.from_numpy(np.transpose(data, (2, 0, 1)))
            return t

    def _get_image_files(self, folder_path: str) -> List[str]:
        """获取文件夹中的所有图像文件"""
        image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif']
        image_files = []
        for root, _, files in os.walk(folder_path):
            for file in files:
                if any(file.lower().endswith(ext) for ext in image_extensions):
                    image_files.append(os.path.join(root, file))
        return image_files

    def _save_tensor_as_image(self, tensor: torch.Tensor, output_path: str, is_gray: bool = True):
        """保存张量为图像文件"""
        if tensor.dim() == 3:
            tensor = tensor.squeeze(0)

        # 使用 detach() 分离梯度计算
        tensor_np = tensor.detach().cpu().numpy()

        if is_gray:
            # 保存为16位灰度图像
            tensor_np = (tensor_np * 65535).astype(np.uint16)
        else:
            # 保存为16位灰度图像
            tensor_np = (tensor_np * 65535).astype(np.uint16)

        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, tensor_np)

    @torch.no_grad()
    def process_single_image(self, image_path: str) -> Tuple[
        Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """处理单张图像：灰度转换、深度估计、归一化，返回三个结果"""
        # 加载图像
        img_tensor = self._load_image(image_path)
        if img_tensor is None:
            print(f"无法加载图像: {image_path}")
            return None, None, None

        # 第一步：转换为灰度图
        gray_tensor = self._to_gray_tensor(img_tensor)

        # 第二步：深度估计
        if gray_tensor.dim() == 3:
            gray_input = gray_tensor.unsqueeze(0)  # [1,1,H,W]
        else:
            gray_input = gray_tensor.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]

        x = (gray_input - 0.45) / 0.225
        x = x.to(self.device)
        disp = self.disp_net(x)  # [1,1,H,W]
        depth = 1.0 / (disp + 1e-6)  # [1,1,H,W]
        depth_tensor = depth.squeeze(0)  # [1,H,W]

        # 第三步：直方图归一化
        depth_normalized = self._thermal_histogram_normalization_tensor(depth_tensor)

        return gray_tensor, depth_tensor, depth_normalized

    def process_folder_structure(self, input_folder: str, output_base_folder: str = None):
        """
        处理包含test和train子文件夹的结构，分别保存灰度图、深度图和归一化结果

        Args:
            input_folder: 输入文件夹路径（包含thermal/test和thermal/train子文件夹）
            output_base_folder: 输出基础文件夹路径，默认为input_folder同级目录
        """
        # 设置输出基础文件夹
        if output_base_folder is None:
            base_dir = os.path.dirname(input_folder.rstrip('/'))
            output_base_folder = base_dir

        # 创建三个输出文件夹
        gray_output_folder = os.path.join(output_base_folder, "gray")
        depth_output_folder = os.path.join(output_base_folder, "depth")
        norm_output_folder = os.path.join(output_base_folder, "norm")

        # 检查输入文件夹结构
        train_input_dir = os.path.join(input_folder, "train")
        test_input_dir = os.path.join(input_folder, "test")

        if not os.path.exists(train_input_dir) and not os.path.exists(test_input_dir):
            print(f"警告: 未找到train或test子文件夹，将直接处理 {input_folder}")
            self.process_single_folder(input_folder, gray_output_folder, depth_output_folder, norm_output_folder)
            return

        # 处理train文件夹
        if os.path.exists(train_input_dir):
            train_gray_dir = os.path.join(gray_output_folder, "train")
            train_depth_dir = os.path.join(depth_output_folder, "train")
            train_norm_dir = os.path.join(norm_output_folder, "train")

            print(f"处理train文件夹:")
            print(f"  灰度图: {train_input_dir} -> {train_gray_dir}")
            print(f"  深度图: {train_input_dir} -> {train_depth_dir}")
            print(f"  归一化: {train_input_dir} -> {train_norm_dir}")

            self.process_single_folder(train_input_dir, train_gray_dir, train_depth_dir, train_norm_dir)

        # 处理test文件夹
        if os.path.exists(test_input_dir):
            test_gray_dir = os.path.join(gray_output_folder, "test")
            test_depth_dir = os.path.join(depth_output_folder, "test")
            test_norm_dir = os.path.join(norm_output_folder, "test")

            print(f"处理test文件夹:")
            print(f"  灰度图: {test_input_dir} -> {test_gray_dir}")
            print(f"  深度图: {test_input_dir} -> {test_depth_dir}")
            print(f"  归一化: {test_input_dir} -> {test_norm_dir}")

            self.process_single_folder(test_input_dir, test_gray_dir, test_depth_dir, test_norm_dir)

        print(f"处理完成！结果保存在:")
        print(f"  灰度图: {gray_output_folder}")
        print(f"  深度图: {depth_output_folder}")
        print(f"  归一化: {norm_output_folder}")

    def process_single_folder(self, input_folder: str, gray_output_folder: str,
                              depth_output_folder: str, norm_output_folder: str):
        """处理单个文件夹中的所有图像，分别保存三个步骤的结果"""
        # 创建输出文件夹
        os.makedirs(gray_output_folder, exist_ok=True)
        os.makedirs(depth_output_folder, exist_ok=True)
        os.makedirs(norm_output_folder, exist_ok=True)

        # 获取所有图像文件
        image_files = self._get_image_files(input_folder)

        if not image_files:
            print(f"在文件夹 {input_folder} 中未找到图像文件")
            return

        print(f"找到 {len(image_files)} 个图像文件")

        # 处理每个图像
        success_count = 0
        for image_path in tqdm(image_files, desc=f"处理 {os.path.basename(input_folder)}"):
            try:
                # 保持相对路径结构
                relative_path = os.path.relpath(image_path, input_folder)
                gray_output_path = os.path.join(gray_output_folder, relative_path)
                depth_output_path = os.path.join(depth_output_folder, relative_path)
                norm_output_path = os.path.join(norm_output_folder, relative_path)

                # 处理图像
                gray_result, depth_result, norm_result = self.process_single_image(image_path)

                if gray_result is not None and depth_result is not None and norm_result is not None:
                    # 保存灰度图
                    self._save_tensor_as_image(gray_result, gray_output_path, is_gray=True)

                    # 保存深度图
                    self._save_tensor_as_image(depth_result, depth_output_path, is_gray=True)

                    # 保存归一化结果
                    self._save_tensor_as_image(norm_result, norm_output_path, is_gray=True)

                    success_count += 1
                else:
                    print(f"处理失败: {image_path}")
            except Exception as e:
                print(f"处理 {image_path} 时出错: {e}")

        print(f"{os.path.basename(input_folder)} 处理完成！成功处理 {success_count}/{len(image_files)} 个图像")


def main():
    parser = argparse.ArgumentParser(description="批量处理图像深度估计和归一化")
    parser.add_argument("--input-folder", type=str, required=True,
                        help="输入文件夹路径（包含thermal图像，可以有test/train子文件夹）")
    parser.add_argument("--output-base-folder", type=str, default=None,
                        help="输出基础文件夹路径，默认为输入文件夹同级目录，将在其下创建gray/depth/norm三个文件夹")
    parser.add_argument("--pretrained-dispnet", type=str,
                        default="indoor_model/dispnet_disp_model_best.pth.tar",
                        help="预训练的DispNet模型路径")
    parser.add_argument("--resnet-layers", type=int, default=18, choices=[18, 50],
                        help="ResNet层数")
    parser.add_argument("--device", type=str, default="cuda",
                        help="计算设备 (cuda/cpu)")

    args = parser.parse_args()

    # 检查输入文件夹是否存在
    if not os.path.exists(args.input_folder):
        print(f"错误: 输入文件夹不存在: {args.input_folder}")
        return

    # 初始化处理器
    try:
        processor = DepthEstimationProcessor(
            pretrained_path=args.pretrained_dispnet,
            resnet_layers=args.resnet_layers,
            device=args.device
        )
    except Exception as e:
        print(f"初始化深度估计器失败: {e}")
        print("请确保:")
        print("1. common/ 文件夹存在且包含 models.py")
        print("2. 预训练模型路径正确")
        print("3. 依赖库已安装")
        return

    # 处理文件夹结构
    processor.process_folder_structure(args.input_folder, args.output_base_folder)


if __name__ == "__main__":
>>>>>>> 387d0d2 (updated)
    main()