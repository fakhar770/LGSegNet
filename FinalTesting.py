#!/usr/bin/env python3
"""
PerfLite TEST Script (Strong + Accurate)

Your request (applied):
1) Title on EVERY tile of the visualization (always visible; drawn inside tile).
2) GradCAM++ focuses on ALL tumor regions (WT+TC+ET together), NOT only one class.

Other preserved requirements:
- 4-row layout (NO probability row)
- WHITE figure background, BLACK tile backgrounds
- Overlays colors fixed:
    WT = GREEN, TC = YELLOW, ET = RED
- Safe pairing of images/masks by filename stem (prevents silent mismatch)
- GradCAM++ target layer: prefers decoder fuse3/fuse2 for better localization
- ROI focus source: gt/pred/none (default gt)
- Metrics: Dice/IoU/Sen/Spec/VOE/RVD/AUC/Precision/Recall/F1 (no HD95/ASSD)

Run:
  python testlite.py --save_visuals
  python testlite.py --save_visuals --thresholds 0.5 0.5 0.7
  python testlite.py --save_visuals --focus_source pred
  python testlite.py --save_visuals --cam_vmax 0.25 --cam_support 0.12
"""

import time
import os
import argparse
from glob import glob
import warnings
import numpy as np
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
import json
import csv
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from mpl_toolkits.axes_grid1 import make_axes_locatable
from typing import Optional, List

from dataset import Dataset
from models.attention_unet2d import AttentionUNet2D

warnings.filterwarnings('ignore')
plt.style.use('default')

local_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


# =============================================================================
# ARGPARSE
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--experiment', default='perflite_test_evaluation', type=str)
    parser.add_argument('--date', default=local_time.split(' ')[0], type=str)

    parser.add_argument('--testImage_paths_root', default='processed_data/testImage', type=str)
    parser.add_argument('--testMask_paths_root', default='processed_data/testMask', type=str)
    parser.add_argument('--fallback_trainImage_paths_root', default='processed_data/trainImage', type=str)
    parser.add_argument('--fallback_trainMask_paths_root', default='processed_data/trainMask', type=str)

    parser.add_argument('--output_dir', default='evaluation_results_Attention_Unet/', type=str)
    parser.add_argument('--model_path', default='checkpoint_perflite/perflite_seg/best_model.pth', type=str)

    # Dataset(args, ...) compatibility
    parser.add_argument('--roi_height', default=192, type=int)
    parser.add_argument('--roi_width', default=192, type=int)
    parser.add_argument('--num_class', default=3, type=int)

    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--seed', default=1000, type=int)

    # thresholds
    parser.add_argument('--threshold', default=0.5, type=float)
    parser.add_argument('--thresholds', nargs=3, type=float, default=[0.5, 0.5, 0.5],
                        help="Per-class thresholds: WT TC ET. Example: --thresholds 0.5 0.5 0.7")

    parser.add_argument('--amp', action='store_true')

    # visuals
    parser.add_argument('--save_visuals', action='store_true')
    parser.add_argument('--max_visuals', default=-1, type=int,
                        help="Max samples to visualize. -1 means ALL samples in test set.")

    # ROI focus for CAM objective + masking
    parser.add_argument('--focus_source', default='gt', choices=['gt', 'pred', 'none'],
                        help="Tumor ROI used for CAM focus+masking.")

    # GradCAM++
    parser.add_argument('--no_gradcampp', action='store_true')
    parser.add_argument('--campp_alpha', default=0.65, type=float)
    parser.add_argument('--cam_vmax', default=0.25, type=float, help="Try 0.10~0.35")
    parser.add_argument('--cam_base_gamma', default=0.90, type=float)
    parser.add_argument('--cam_roi_only', action='store_true')
    parser.set_defaults(cam_roi_only=True)

    # cleaner hotspot (strongest CAM)
    parser.add_argument('--cam_support', default=0.12, type=float,
                        help="Higher = tighter hotspot. (0.10~0.20)")

    # ROI dilation iterations
    parser.add_argument('--roi_dilate', default=5, type=int)

    return parser.parse_args()


# =============================================================================
# BASIC HELPERS
# =============================================================================
def unwrap_logits(out):
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def resolve_thresholds(args):
    thr_list = list(args.thresholds)
    if thr_list != [0.5, 0.5, 0.5]:
        return thr_list
    return [args.threshold, args.threshold, args.threshold]


def normalize01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def add_cbar(fig, ax, mappable, ticks=None, label_color='black'):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.05)
    cb = fig.colorbar(mappable, cax=cax)
    if ticks is not None:
        cb.set_ticks(ticks)
        cb.set_ticklabels([f'{t:.2f}' for t in ticks])
    cb.ax.tick_params(labelsize=10, colors=label_color, width=1)
    cb.outline.set_edgecolor(label_color)
    cb.outline.set_linewidth(1.0)
    return cb


def set_ax_black(ax):
    ax.set_facecolor('black')
    ax.axis('off')


def draw_tile_title(ax, text: str, color: str = "white"):
    # Title INSIDE tile -> never cropped
    ax.text(
        0.5, 0.98, text,
        transform=ax.transAxes,
        ha='center', va='top',
        fontsize=12, fontweight='bold',
        color=color,
        bbox=dict(facecolor='black', alpha=0.55, edgecolor='none', pad=3.0)
    )


# =============================================================================
# SAFE PAIRING (stem-based)
# =============================================================================
def _stem(p: str) -> str:
    return os.path.splitext(os.path.basename(p))[0]


def build_aligned_pairs(img_root: str, mask_root: str, ext: str = ".npy"):
    img_paths = sorted(glob(os.path.join(img_root, f"*{ext}")))
    mask_paths = sorted(glob(os.path.join(mask_root, f"*{ext}")))
    img_map = {_stem(p): p for p in img_paths}
    mask_map = {_stem(p): p for p in mask_paths}

    keys = sorted(set(img_map.keys()) & set(mask_map.keys()))
    if not keys:
        return [], [], sorted(list(img_map.keys())), sorted(list(mask_map.keys()))

    aligned_imgs = [img_map[k] for k in keys]
    aligned_masks = [mask_map[k] for k in keys]
    missing_imgs = sorted(set(mask_map.keys()) - set(img_map.keys()))
    missing_masks = sorted(set(img_map.keys()) - set(mask_map.keys()))
    return aligned_imgs, aligned_masks, missing_imgs, missing_masks


# =============================================================================
# CHECKPOINT LOADING
# =============================================================================
def _strip_module_prefix(state_dict):
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k.replace("module.", "", 1): v for k, v in state_dict.items()}


def load_checkpoint(model, model_path, device):
    if not os.path.exists(model_path):
        print(f"[WARN] Checkpoint not found: {model_path} (using untrained weights)")
        return None

    print(f"=> Loading checkpoint: {model_path}")
    ckpt = torch.load(model_path, map_location=device)

    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state = _strip_module_prefix(ckpt['state_dict'])
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"=> Loaded checkpoint from epoch {ckpt.get('epoch', 'unknown')}")
        print(f"=> Best IoU from training: {ckpt.get('best_iou', 'N/A')}")
        if missing:
            print(f"[WARN] Missing keys ({len(missing)}): {missing[:10]}{'...' if len(missing) > 10 else ''}")
        if unexpected:
            print(f"[WARN] Unexpected keys ({len(unexpected)}): {unexpected[:10]}{'...' if len(unexpected) > 10 else ''}")
        return ckpt

    state = _strip_module_prefix(ckpt)
    model.load_state_dict(state, strict=False)
    print("=> Loaded checkpoint (raw state_dict)")
    return {'state_dict': ckpt}


# =============================================================================
# ROI DILATION
# =============================================================================
def dilate_mask(mask_np: np.ndarray, iterations: int = 5) -> np.ndarray:
    from scipy import ndimage
    if mask_np.sum() == 0:
        return mask_np.astype(np.float32)
    return ndimage.binary_dilation(mask_np > 0, iterations=iterations).astype(np.float32)


# =============================================================================
# GRADCAM++ (ALL tumor classes objective)
# =============================================================================
def _minmax_norm_2d(cam_bhw: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    out = torch.zeros_like(cam_bhw)
    for b in range(cam_bhw.shape[0]):
        c = cam_bhw[b]
        mn = c.min()
        mx = c.max()
        if (mx - mn) > eps:
            out[b] = (c - mn) / (mx - mn + eps)
        else:
            out[b] = torch.zeros_like(c)
    return out


class GradCAMPlusPlus:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out

        def backward_hook(module, grad_inp, grad_out):
            self.gradients = grad_out[0]

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def generate_all_classes(self, x: torch.Tensor, focus_mask: Optional[torch.Tensor] = None,
                             classes: List[int] = [0, 1, 2]) -> torch.Tensor:
        """
        Strongest for "ALL tumor regions":
        score = sum_c sum( sigmoid(logits_c) * focus_mask )
        """
        self.model.eval()
        xin = x.clone().detach().requires_grad_(True)

        out = unwrap_logits(self.model(xin))  # (B,3,H,W)
        self.model.zero_grad(set_to_none=True)

        score = 0.0
        for c in classes:
            prob = torch.sigmoid(out[:, c, :, :])  # (B,H,W)
            if focus_mask is not None:
                score = score + (prob * focus_mask).sum()
            else:
                score = score + prob.sum()

        score.backward(retain_graph=False)

        grads = self.gradients
        acts = self.activations

        grad_2 = grads ** 2
        grad_3 = grads ** 3
        sum_acts = acts.sum(dim=(2, 3), keepdim=True)

        eps = 1e-8
        alpha = grad_2 / (2 * grad_2 + sum_acts * grad_3 + eps)
        weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)

        cam = (weights * acts).sum(dim=1)
        cam = F.relu(cam)
        cam = F.interpolate(cam.unsqueeze(1), size=xin.shape[2:], mode='bilinear', align_corners=False).squeeze(1)
        cam = _minmax_norm_2d(cam)
        return cam.detach()


def get_gradcam_target_layer(model):
    # Best localization: decoder layers if available
    try:
        return model.decoder.fuse3[0]  # H/2
    except Exception:
        pass
    try:
        return model.decoder.fuse2[0]  # H/4
    except Exception:
        pass
    try:
        return model.encoder.stage3[-1]  # fallback
    except Exception:
        return model.encoder.stage3


# =============================================================================
# OVERLAYS (WT green, TC yellow, ET red)
# =============================================================================
WT_COLOR = np.array([0.20, 0.85, 0.35], dtype=np.float32)  # green
TC_COLOR = np.array([0.98, 0.82, 0.10], dtype=np.float32)  # yellow
ET_COLOR = np.array([0.95, 0.20, 0.15], dtype=np.float32)  # red


def create_segmentation_rgb(mask3: np.ndarray) -> np.ndarray:
    h, w = mask3.shape[1], mask3.shape[2]
    rgb = np.zeros((h, w, 3), dtype=np.float32)

    wt = (mask3[0] > 0.5)
    tc = (mask3[1] > 0.5)
    et = (mask3[2] > 0.5)

    rgb[wt] = WT_COLOR
    rgb[tc] = TC_COLOR  # overrides WT
    rgb[et] = ET_COLOR  # overrides all
    return np.clip(rgb, 0, 1)


def overlay_combined_on_mri(base01: np.ndarray, mask3: np.ndarray, alpha: float = 0.60) -> np.ndarray:
    base = np.clip(base01, 0, 1).astype(np.float32)
    base_rgb = np.stack([base, base, base], axis=-1)
    seg_rgb = create_segmentation_rgb(mask3)
    mask_any = (mask3.sum(axis=0) > 0)[..., None].astype(np.float32)
    out = base_rgb * (1.0 - mask_any) + ((1.0 - alpha) * base_rgb + alpha * seg_rgb) * mask_any
    return np.clip(out, 0, 1)


# =============================================================================
# CAM DISPLAY
# =============================================================================
def show_gradcam_overlay(fig, ax, base_gray01, cam01,
                         alpha=0.65, base_gamma=0.90, vmax=0.25,
                         roi_mask: Optional[np.ndarray] = None,
                         roi_only: bool = True,
                         cam_support: float = 0.12):
    base = np.clip(base_gray01, 0, 1).astype(np.float32)
    cam = np.clip(cam01.astype(np.float32), 0, 1)

    base_adj = np.clip(base ** base_gamma, 0, 1)
    base_rgb = np.stack([base_adj, base_adj, base_adj], axis=-1)

    cam_scaled = cam * vmax
    cam_rgb = plt.get_cmap('jet')(np.clip(cam_scaled / max(vmax, 1e-8), 0, 1))[..., :3].astype(np.float32)

    support = (cam > cam_support).astype(np.float32)
    if roi_only and roi_mask is not None:
        support *= (roi_mask > 0).astype(np.float32)

    m = support[..., None]
    out = base_rgb * (1.0 - m) + ((1.0 - alpha) * base_rgb + alpha * cam_rgb) * m
    ax.imshow(out, interpolation='bilinear')

    sm = ScalarMappable(norm=Normalize(0, vmax), cmap=plt.get_cmap('jet'))
    sm.set_array([])
    add_cbar(fig, ax, sm, ticks=[0.0, vmax*0.25, vmax*0.50, vmax*0.75, vmax], label_color='black')


# =============================================================================
# METRICS (dataset-level)
# =============================================================================
def _binarize(prob: torch.Tensor, thr: float) -> torch.Tensor:
    return (prob > thr).float()

def dice_from_bin(pred_bin, target, smooth=1e-5):
    intersection = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum()
    return ((2.0 * intersection + smooth) / (union + smooth)).item()

def iou_from_bin(pred_bin, target, smooth=1e-5):
    intersection = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum() - intersection
    return ((intersection + smooth) / (union + smooth)).item()

def sensitivity_from_bin(pred_bin, target, smooth=1e-5):
    tp = (pred_bin * target).sum()
    fn = ((1 - pred_bin) * target).sum()
    return ((tp + smooth) / (tp + fn + smooth)).item()

def specificity_from_bin(pred_bin, target, smooth=1e-5):
    tn = ((1 - pred_bin) * (1 - target)).sum()
    fp = (pred_bin * (1 - target)).sum()
    return ((tn + smooth) / (tn + fp + smooth)).item()

def voe_from_bin(pred_bin, target, smooth=1e-5):
    return 1.0 - iou_from_bin(pred_bin, target, smooth)

def rvd_from_bin(pred_bin, target, smooth=1e-5):
    pred_vol = pred_bin.sum()
    target_vol = target.sum()
    if target_vol < smooth:
        return 0.0
    return (abs(pred_vol - target_vol) / target_vol).item()

def calculate_auc(pred_probs, target):
    try:
        pred_np = pred_probs.flatten().detach().cpu().numpy()
        target_np = target.flatten().detach().cpu().numpy().astype(int)
        if len(np.unique(target_np)) < 2:
            return 0.5
        return roc_auc_score(target_np, pred_np)
    except Exception:
        return 0.5

def calculate_precision(pred_bin, target):
    try:
        pred_np = pred_bin.flatten().detach().cpu().numpy().astype(int)
        target_np = target.flatten().detach().cpu().numpy().astype(int)
        return precision_score(target_np, pred_np, zero_division=0)
    except Exception:
        return 0.0

def calculate_recall(pred_bin, target):
    try:
        pred_np = pred_bin.flatten().detach().cpu().numpy().astype(int)
        target_np = target.flatten().detach().cpu().numpy().astype(int)
        return recall_score(target_np, pred_np, zero_division=0)
    except Exception:
        return 0.0

def calculate_f1(pred_bin, target):
    try:
        pred_np = pred_bin.flatten().detach().cpu().numpy().astype(int)
        target_np = target.flatten().detach().cpu().numpy().astype(int)
        return f1_score(target_np, pred_np, zero_division=0)
    except Exception:
        return 0.0


def calculate_all_metrics(model, dataloader, device, thresholds, amp=False):
    model.eval()
    labels = ['WT', 'TC', 'ET']

    metrics = {label: {
        'dice': [], 'iou': [], 'sensitivity': [], 'specificity': [],
        'voe': [], 'rvd': [],
        'auc': [], 'precision': [], 'recall': [], 'f1': []
    } for label in labels}

    print(f"\nEvaluating model on TEST set...")

    with torch.no_grad():
        for _, (x, y) in enumerate(tqdm(dataloader, desc="Evaluating")):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            if amp and device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    out = model(x)
            else:
                out = model(x)

            logits = unwrap_logits(out)
            probs = torch.sigmoid(logits)

            for i, label in enumerate(labels):
                thr = thresholds[i]
                prob_class = probs[:, i:i+1, :, :]
                target_class = y[:, i:i+1, :, :]

                pred_bin = _binarize(prob_class, thr)

                metrics[label]['dice'].append(dice_from_bin(pred_bin, target_class))
                metrics[label]['iou'].append(iou_from_bin(pred_bin, target_class))
                metrics[label]['sensitivity'].append(sensitivity_from_bin(pred_bin, target_class))
                metrics[label]['specificity'].append(specificity_from_bin(pred_bin, target_class))
                metrics[label]['voe'].append(voe_from_bin(pred_bin, target_class))
                metrics[label]['rvd'].append(rvd_from_bin(pred_bin, target_class))
                metrics[label]['auc'].append(calculate_auc(prob_class, target_class))
                metrics[label]['precision'].append(calculate_precision(pred_bin, target_class))
                metrics[label]['recall'].append(calculate_recall(pred_bin, target_class))
                metrics[label]['f1'].append(calculate_f1(pred_bin, target_class))

    aggregated = {}
    for label in labels:
        aggregated[label] = {}
        for metric_name, values in metrics[label].items():
            values = np.array(values, dtype=np.float32)
            aggregated[label][metric_name] = {'mean': float(np.nanmean(values)), 'std': float(np.nanstd(values))}

    aggregated['average'] = {}
    for metric_name in metrics['WT'].keys():
        all_values = []
        for label in labels:
            all_values.extend(metrics[label][metric_name])
        all_values = np.array(all_values, dtype=np.float32)
        aggregated['average'][metric_name] = {'mean': float(np.nanmean(all_values)), 'std': float(np.nanstd(all_values))}
    return aggregated


def format_results_table(metrics, phase_name="Test"):
    print("\n" + "=" * 120)
    print(f"COMPREHENSIVE EVALUATION RESULTS - {phase_name.upper()}")
    print("=" * 120)

    labels = ['WT', 'TC', 'ET', 'average']
    all_metrics = ['dice', 'iou', 'sensitivity', 'specificity', 'voe', 'rvd',
                   'auc', 'precision', 'recall', 'f1']
    names = ['Dice', 'IoU', 'Sensitivity', 'Specificity', 'VOE', 'RVD',
             'AUC', 'Precision', 'Recall', 'F1']

    print(f"{'Metric':<20} {'WT':<18} {'TC':<18} {'ET':<18} {'Average':<18}")
    print("-" * 90)
    for metric, name in zip(all_metrics, names):
        row = f"{name:<20}"
        for label in labels:
            val = metrics.get(label, {}).get(metric, {'mean': 0, 'std': 0})
            row += f"{val['mean']:.4f}±{val['std']:.4f}  "
        print(row)
    print("=" * 120)


def save_results_csv(metrics, save_path):
    labels = ['WT', 'TC', 'ET', 'average']
    all_metrics = ['dice', 'iou', 'sensitivity', 'specificity', 'voe', 'rvd',
                   'auc', 'precision', 'recall', 'f1']
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Label', 'Metric', 'Mean', 'Std'])
        for label in labels:
            for metric in all_metrics:
                val = metrics.get(label, {}).get(metric, {'mean': 0, 'std': 0})
                writer.writerow([label, metric, f"{val['mean']:.6f}", f"{val['std']:.6f}"])


# =============================================================================
# VISUALIZATION (Titles on all tiles + CAM focuses ALL tumor)
# =============================================================================
def save_sample_visualizations(model, dataloader, device, save_dir,
                               thresholds,
                               max_samples=-1, amp=False,
                               focus_source='gt',
                               show_gradcampp=True,
                               campp_alpha=0.65,
                               cam_vmax=0.25,
                               cam_base_gamma=0.90,
                               cam_roi_only=True,
                               cam_support=0.12,
                               roi_dilate=5):
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    gradcam_pp = None
    if show_gradcampp:
        target_layer = get_gradcam_target_layer(model)
        gradcam_pp = GradCAMPlusPlus(model, target_layer)

    sample_count = 0
    total_samples = len(dataloader.dataset)
    if max_samples < 0:
        max_samples = total_samples

    modality_names = ['T1', 'T1CE', 'T2', 'FLAIR']
    modality_indices = [1, 2, 3, 0]  # FLAIR=0

    for _, (x, y) in enumerate(tqdm(dataloader, desc="Visualizing")):
        if sample_count >= max_samples:
            break

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.no_grad():
            if amp and device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    out = model(x)
            else:
                out = model(x)

            logits = unwrap_logits(out)
            probs = torch.sigmoid(logits)

            preds = torch.zeros_like(probs)
            for i in range(3):
                preds[:, i:i+1] = (probs[:, i:i+1] > thresholds[i]).float()

        B = x.shape[0]
        for b in range(B):
            if sample_count >= max_samples:
                break

            img = x[b].detach().cpu().numpy()     # (4,H,W)
            gt = y[b].detach().cpu().numpy()      # (3,H,W)
            pred = preds[b].detach().cpu().numpy()

            # ROI = ALL tumor regions (union), from chosen source
            if focus_source == 'pred':
                roi_mask_np = (pred.sum(axis=0) > 0).astype(np.float32)
            elif focus_source == 'none':
                roi_mask_np = np.ones_like(gt[0], dtype=np.float32)
            else:
                roi_mask_np = (gt.sum(axis=0) > 0).astype(np.float32)

            roi_mask_dilated = dilate_mask(roi_mask_np, iterations=roi_dilate)
            focus_t = torch.from_numpy(roi_mask_dilated).to(device)[None, :, :]

            # CAM focuses ALL tumor classes
            cam_map = None
            if show_gradcampp:
                in1 = x[b:b+1]
                cam_map = gradcam_pp.generate_all_classes(in1, focus_mask=focus_t, classes=[0, 1, 2])[0].detach().cpu().numpy()

            # per-sample dice/iou
            dice_list, iou_list = [], []
            for i in range(3):
                pb = (pred[i] > 0.5)
                gb = (gt[i] > 0.5)
                inter = (pb & gb).sum()
                den = pb.sum() + gb.sum()
                dice_list.append(float((2 * inter + 1e-5) / (den + 1e-5)))
                union = pb.sum() + gb.sum() - inter
                iou_list.append(float((inter + 1e-5) / (union + 1e-5)))

            fig = plt.figure(figsize=(20, 16))
            fig.patch.set_facecolor('white')
            from matplotlib.gridspec import GridSpec
            gs = GridSpec(4, 5, figure=fig, width_ratios=[1, 1, 1, 1, 0.45], wspace=0.08, hspace=0.18)

            # Row 1: Input
            for col, (mn, mi) in enumerate(zip(modality_names, modality_indices)):
                ax = fig.add_subplot(gs[0, col])
                set_ax_black(ax)
                ax.imshow(normalize01(img[mi]), cmap='gray', vmin=0, vmax=1, interpolation='bilinear')
                draw_tile_title(ax, f"Input {mn}")

            # Row 2: GT
            for col, (mn, mi) in enumerate(zip(modality_names, modality_indices)):
                ax = fig.add_subplot(gs[1, col])
                set_ax_black(ax)
                ax.imshow(overlay_combined_on_mri(normalize01(img[mi]), gt, alpha=0.60), interpolation='bilinear')
                draw_tile_title(ax, f"GT {mn}")

            # Row 3: Pred
            for col, (mn, mi) in enumerate(zip(modality_names, modality_indices)):
                ax = fig.add_subplot(gs[2, col])
                set_ax_black(ax)
                ax.imshow(overlay_combined_on_mri(normalize01(img[mi]), pred, alpha=0.60), interpolation='bilinear')
                draw_tile_title(ax, f"Pred {mn}")

            # Row 4: GradCAM++ (ALL tumor)
            if show_gradcampp and cam_map is not None:
                for col, (mn, mi) in enumerate(zip(modality_names, modality_indices)):
                    ax = fig.add_subplot(gs[3, col])
                    set_ax_black(ax)
                    show_gradcam_overlay(
                        fig, ax,
                        base_gray01=normalize01(img[mi]),
                        cam01=cam_map,
                        alpha=campp_alpha,
                        base_gamma=cam_base_gamma,
                        vmax=cam_vmax,
                        roi_mask=roi_mask_dilated,   # display uses SAME dilated ROI
                        roi_only=cam_roi_only,
                        cam_support=cam_support
                    )
                    draw_tile_title(ax, f"GradCAM++ (ALL) {mn}")
            else:
                for col, (mn, _) in enumerate(zip(modality_names, modality_indices)):
                    ax = fig.add_subplot(gs[3, col])
                    set_ax_black(ax)
                    draw_tile_title(ax, f"GradCAM OFF {mn}")

            # Metrics panel
            axm = fig.add_subplot(gs[:, 4])
            axm.set_facecolor('white')
            axm.axis('off')

            wt_col = tuple(WT_COLOR.tolist())
            tc_col = tuple(TC_COLOR.tolist())
            et_col = tuple(ET_COLOR.tolist())

            ytxt = 0.95
            lh = 0.07
            axm.text(0.5, ytxt, 'METRICS', fontsize=16, fontweight='bold', ha='center', va='top', color='black', transform=axm.transAxes)
            ytxt -= lh * 1.6
            axm.text(0.5, ytxt, 'Dice / IoU', fontsize=13, fontweight='bold', ha='center', va='top', color='black', transform=axm.transAxes)
            ytxt -= lh * 1.4

            axm.text(0.1, ytxt, f'WT: {dice_list[0]:.3f} / {iou_list[0]:.3f}', fontsize=12, fontweight='bold',
                     ha='left', va='top', color=wt_col, transform=axm.transAxes)
            ytxt -= lh
            axm.text(0.1, ytxt, f'TC: {dice_list[1]:.3f} / {iou_list[1]:.3f}', fontsize=12, fontweight='bold',
                     ha='left', va='top', color=tc_col, transform=axm.transAxes)
            ytxt -= lh
            axm.text(0.1, ytxt, f'ET: {dice_list[2]:.3f} / {iou_list[2]:.3f}', fontsize=12, fontweight='bold',
                     ha='left', va='top', color=et_col, transform=axm.transAxes)
            ytxt -= lh * 1.2

            axm.text(0.1, ytxt, f'AVG: {np.mean(dice_list):.3f} / {np.mean(iou_list):.3f}', fontsize=12, fontweight='bold',
                     ha='left', va='top', color='black', transform=axm.transAxes)

            ytxt -= lh * 1.7
            axm.text(0.5, ytxt, 'LEGEND', fontsize=14, fontweight='bold', ha='center', va='top', color='black', transform=axm.transAxes)
            ytxt -= lh * 1.2

            box_w, box_h = 0.12, 0.035
            axm.add_patch(plt.Rectangle((0.12, ytxt - box_h), box_w, box_h, facecolor=WT_COLOR, edgecolor='black', linewidth=1,
                                        transform=axm.transAxes))
            axm.text(0.30, ytxt - box_h/2, 'WT (Whole Tumor)', fontsize=10, fontweight='bold',
                     ha='left', va='center', color=wt_col, transform=axm.transAxes)
            ytxt -= lh

            axm.add_patch(plt.Rectangle((0.12, ytxt - box_h), box_w, box_h, facecolor=TC_COLOR, edgecolor='black', linewidth=1,
                                        transform=axm.transAxes))
            axm.text(0.30, ytxt - box_h/2, 'TC (Tumor Core)', fontsize=10, fontweight='bold',
                     ha='left', va='center', color=tc_col, transform=axm.transAxes)
            ytxt -= lh

            axm.add_patch(plt.Rectangle((0.12, ytxt - box_h), box_w, box_h, facecolor=ET_COLOR, edgecolor='black', linewidth=1,
                                        transform=axm.transAxes))
            axm.text(0.30, ytxt - box_h/2, 'ET (Enhancing)', fontsize=10, fontweight='bold',
                     ha='left', va='center', color=et_col, transform=axm.transAxes)

            out_path = os.path.join(save_dir, f"sample_{sample_count:04d}.png")
            plt.savefig(out_path, dpi=200, bbox_inches='tight', pad_inches=0.20, facecolor='white')
            plt.close(fig)

            sample_count += 1

    if gradcam_pp is not None:
        gradcam_pp.close()

    print(f"✅ Saved {sample_count} visualizations to: {save_dir}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = AttentionUNet2D().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    _ = load_checkpoint(model, args.model_path, device)

    # Safe pairing for test set
    test_imgs, test_masks, miss_img, miss_mask = build_aligned_pairs(args.testImage_paths_root, args.testMask_paths_root, ext=".npy")

    if not test_imgs:
        print("[WARN] No paired test set found. Using split from fallback train roots.")
        fb_imgs, fb_masks, _, _ = build_aligned_pairs(args.fallback_trainImage_paths_root, args.fallback_trainMask_paths_root, ext=".npy")
        if not fb_imgs:
            raise RuntimeError("No data found in fallback roots either.")
        _, test_imgs, _, test_masks = train_test_split(fb_imgs, fb_masks, test_size=0.2, random_state=args.seed)
    else:
        if miss_img:
            print(f"[WARN] Masks without images (up to 10): {miss_img[:10]}")
        if miss_mask:
            print(f"[WARN] Images without masks (up to 10): {miss_mask[:10]}")

    test_dataset = Dataset(args, test_imgs, test_masks, aug=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    thresholds = resolve_thresholds(args)
    print(f"Thresholds WT/TC/ET: {thresholds}")
    print(f"GradCAM++: vmax={args.cam_vmax}, support={args.cam_support}, roi_only={args.cam_roi_only}, focus_source={args.focus_source}")

    # dataset-level metrics
    test_metrics = calculate_all_metrics(model, test_loader, device, thresholds=thresholds, amp=args.amp)
    format_results_table(test_metrics, "Test")

    # save results
    results = {'test': test_metrics}
    results_file = os.path.join(args.output_dir, f"evaluation_results_{args.date}.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✅ Results saved: {results_file}")

    csv_file = os.path.join(args.output_dir, f"test_results_{args.date}.csv")
    save_results_csv(test_metrics, csv_file)
    print(f"✅ CSV saved: {csv_file}")

    # visuals
    if args.save_visuals:
        vis_dir = os.path.join(args.output_dir, "sample_visualizations")
        save_sample_visualizations(
            model, test_loader, device, vis_dir,
            thresholds=thresholds,
            max_samples=args.max_visuals,
            amp=args.amp,
            focus_source=args.focus_source,
            show_gradcampp=(not args.no_gradcampp),
            campp_alpha=args.campp_alpha,
            cam_vmax=args.cam_vmax,
            cam_base_gamma=args.cam_base_gamma,
            cam_roi_only=args.cam_roi_only,
            cam_support=args.cam_support,
            roi_dilate=args.roi_dilate
        )


if __name__ == "__main__":
    main()
