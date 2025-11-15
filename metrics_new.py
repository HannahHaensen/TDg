<<<<<<< HEAD
from pathlib import Path
import os
from PIL import Image
import torch
import torchvision.transforms.functional as tf
from utils.loss_utils import ssim
from lpipsPyTorch import lpips
import json
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser

def readImages(renders_dir, gt_dir):
    renders = []
    gts = []
    image_names = []
    for fname in os.listdir(renders_dir):
        render = Image.open(renders_dir / fname)
        gt = Image.open(gt_dir / fname)
        renders.append(tf.to_tensor(render).unsqueeze(0)[:, :3, :, :].cuda())
        gts.append(tf.to_tensor(gt).unsqueeze(0)[:, :3, :, :].cuda())
        image_names.append(fname)
    return renders, gts, image_names

def evaluate(model_paths):
    full_dict = {}
    per_view_dict = {}

    print("")

    for scene_dir in model_paths:
        try:
            print("Scene:", scene_dir)
            full_dict[scene_dir] = {}
            per_view_dict[scene_dir] = {}

            thermal_test_dir = Path(scene_dir) / "thermal_test"

            for method in os.listdir(thermal_test_dir):
                print("Method:", method)

                method_dir = thermal_test_dir / method
                print("method_dir is:", method_dir)

                thermal_gt_dir = method_dir / "gt"
                thermal_renders_dir = method_dir / "renders"
                thermal_renders, thermal_gts, image_names = readImages(thermal_renders_dir, thermal_gt_dir)

                thermal_ssims = []
                thermal_psnrs = []
                thermal_lpipss = []

                for idx in tqdm(range(len(thermal_renders)), desc="Metric evaluation progress"):
                    thermal_ssims.append(ssim(thermal_renders[idx], thermal_gts[idx]))
                    thermal_psnrs.append(psnr(thermal_renders[idx], thermal_gts[idx]))
                    thermal_lpipss.append(lpips(thermal_renders[idx], thermal_gts[idx], net_type='vgg'))

                print(" thermal SSIM : {:>12.7f}".format(torch.tensor(thermal_ssims).mean()))
                print(" thermal PSNR : {:>12.7f}".format(torch.tensor(thermal_psnrs).mean()))
                print(" thermal LPIPS: {:>12.7f}".format(torch.tensor(thermal_lpipss).mean()))
                print("")

                full_dict[scene_dir][method] = {
                    "thermal SSIM": torch.tensor(thermal_ssims).mean().item(),
                    "thermal PSNR": torch.tensor(thermal_psnrs).mean().item(),
                    "thermal LPIPS": torch.tensor(thermal_lpipss).mean().item()
                }

                per_view_dict[scene_dir][method] = {
                    "thermal SSIM": {name: s for s, name in zip(torch.tensor(thermal_ssims).tolist(), image_names)},
                    "thermal PSNR": {name: p for p, name in zip(torch.tensor(thermal_psnrs).tolist(), image_names)},
                    "thermal LPIPS": {name: l for l, name in zip(torch.tensor(thermal_lpipss).tolist(), image_names)}
                }

            with open(Path(scene_dir) / "results.json", 'w') as fp:
                json.dump(full_dict[scene_dir], fp, indent=True)
            with open(Path(scene_dir) / "per_view.json", 'w') as fp:
                json.dump(per_view_dict[scene_dir], fp, indent=True)
        except Exception as e:
            print("Unable to compute metrics for model", scene_dir)
            print("Error:", e)

if __name__ == "__main__":
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    parser = ArgumentParser(description="Thermal-only metric evaluation")
    parser.add_argument('--model_paths', '-m', required=True, nargs="+", type=str, default=[])
    args = parser.parse_args()
    evaluate(args.model_paths)
=======
from pathlib import Path
import os
from PIL import Image
import torch
import torchvision.transforms.functional as tf
from utils.loss_utils import ssim
from lpipsPyTorch import lpips
import json
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser

def readImages(renders_dir, gt_dir):
    renders = []
    gts = []
    image_names = []
    for fname in os.listdir(renders_dir):
        render = Image.open(renders_dir / fname)
        gt = Image.open(gt_dir / fname)
        renders.append(tf.to_tensor(render).unsqueeze(0)[:, :3, :, :].cuda())
        gts.append(tf.to_tensor(gt).unsqueeze(0)[:, :3, :, :].cuda())
        image_names.append(fname)
    return renders, gts, image_names

def evaluate(model_paths):
    full_dict = {}
    per_view_dict = {}

    print("")

    for scene_dir in model_paths:
        try:
            print("Scene:", scene_dir)
            full_dict[scene_dir] = {}
            per_view_dict[scene_dir] = {}

            thermal_test_dir = Path(scene_dir) / "thermal_test"

            for method in os.listdir(thermal_test_dir):
                print("Method:", method)

                method_dir = thermal_test_dir / method
                print("method_dir is:", method_dir)

                thermal_gt_dir = method_dir / "gt"
                thermal_renders_dir = method_dir / "renders"
                thermal_renders, thermal_gts, image_names = readImages(thermal_renders_dir, thermal_gt_dir)

                thermal_ssims = []
                thermal_psnrs = []
                thermal_lpipss = []

                for idx in tqdm(range(len(thermal_renders)), desc="Metric evaluation progress"):
                    thermal_ssims.append(ssim(thermal_renders[idx], thermal_gts[idx]))
                    thermal_psnrs.append(psnr(thermal_renders[idx], thermal_gts[idx]))
                    thermal_lpipss.append(lpips(thermal_renders[idx], thermal_gts[idx], net_type='vgg'))

                print(" thermal SSIM : {:>12.7f}".format(torch.tensor(thermal_ssims).mean()))
                print(" thermal PSNR : {:>12.7f}".format(torch.tensor(thermal_psnrs).mean()))
                print(" thermal LPIPS: {:>12.7f}".format(torch.tensor(thermal_lpipss).mean()))
                print("")

                full_dict[scene_dir][method] = {
                    "thermal SSIM": torch.tensor(thermal_ssims).mean().item(),
                    "thermal PSNR": torch.tensor(thermal_psnrs).mean().item(),
                    "thermal LPIPS": torch.tensor(thermal_lpipss).mean().item()
                }

                per_view_dict[scene_dir][method] = {
                    "thermal SSIM": {name: s for s, name in zip(torch.tensor(thermal_ssims).tolist(), image_names)},
                    "thermal PSNR": {name: p for p, name in zip(torch.tensor(thermal_psnrs).tolist(), image_names)},
                    "thermal LPIPS": {name: l for l, name in zip(torch.tensor(thermal_lpipss).tolist(), image_names)}
                }

            with open(Path(scene_dir) / "results.json", 'w') as fp:
                json.dump(full_dict[scene_dir], fp, indent=True)
            with open(Path(scene_dir) / "per_view.json", 'w') as fp:
                json.dump(per_view_dict[scene_dir], fp, indent=True)
        except Exception as e:
            print("Unable to compute metrics for model", scene_dir)
            print("Error:", e)

if __name__ == "__main__":
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    parser = ArgumentParser(description="Thermal-only metric evaluation")
    parser.add_argument('--model_paths', '-m', required=True, nargs="+", type=str, default=[])
    args = parser.parse_args()
    evaluate(args.model_paths)
>>>>>>> 387d0d2 (updated)
