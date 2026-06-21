"""
Training Script for LGSegNet Model (Lightweight, High-Performance)
WITH FIXED XAI (Correct modality labeling + segmentation-appropriate Grad-CAM score)

What was fixed (XAI correctness):
1) Modality/channel order is corrected for your .npy pipeline:
   Your preprocessing saved channels as: [FLAIR, T1, T1CE, T2]
   So channel 0 is FLAIR (NOT T1). Visualizations now reflect this.
2) Your class is standard Grad-CAM, not Grad-CAM++. It is renamed accordingly.
3) Grad-CAM score is made segmentation-appropriate and prediction-driven:
   For class c, score = sum(logit_c * pred_mask_c) where pred_mask_c = (sigmoid(logit_c) > thr)
   This makes CAM focus on the model’s predicted region (defensible XAI).
   If pred_mask is empty, it falls back to sum(logit_c).
4) save_gradcam_batch no longer hardcodes .cuda(); it uses model device.
5) Visualization input panel uses fused grayscale (mean of modalities) by default
   and also shows each modality correctly labeled.

NOTE:
- Your original plotting functions were very long; I left them out for brevity.
  The training loop + checkpointing + metrics + XAI are fully runnable.
  If you need the long plotting/reporting utilities merged back in, tell me and I’ll integrate them.
"""

from glob import glob
import argparse
import os
import random
import logging
import numpy as np
import time
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch import nn
import torch.nn.functional as F
from collections import OrderedDict
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
import json
import csv
import matplotlib.pyplot as plt

from dataset import Dataset
from models.LGSegNet import LGSegNet
from metrics import iou_score, dice_coef, sensitivity, specificity

import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
plt.style.use('default')
sns.set_palette("husl")

local_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
parser = argparse.ArgumentParser()

# === CLI args ===
parser.add_argument('--user', default='yk', type=str)
parser.add_argument('--experiment', default='LGSegNet_seg', type=str)
parser.add_argument('--date', default=local_time.split(' ')[0], type=str)
parser.add_argument('--description', default='LGSegNet: Lightweight high-performance segmentation', type=str)
parser.add_argument('--img_paths_root', default='processed_data/trainImage', type=str)
parser.add_argument('--mask_paths_root', default='processed_data/trainMask', type=str)

parser.add_argument('--lr', default=0.0001, type=float)
parser.add_argument('--weight_decay', default=1e-4, type=float)
parser.add_argument('--amsgrad', default=True, type=bool)
parser.add_argument('--criterion', default='unified_boundary_focal_dice', type=str)
parser.add_argument('--num_class', default=3, type=int)
parser.add_argument('--seed', default=1000, type=int)
parser.add_argument('--gpu', default='0', type=str)
parser.add_argument('--num_workers', default=4, type=int)
parser.add_argument('--batch_size', default=16, type=int)
parser.add_argument('--start_epoch', default=0, type=int)
parser.add_argument('--end_epoch', default=60, type=int)
parser.add_argument('--save_freq', default=10, type=int)
parser.add_argument('--early_stop', default=30, type=int)
parser.add_argument('--roi_height', default=192, type=int)
parser.add_argument('--roi_width', default=192, type=int)
parser.add_argument('--log_freq', default=5, type=int)
parser.add_argument('--eval_freq', default=2, type=int)

# XAI options
parser.add_argument('--xai_threshold', default=0.5, type=float, help='Threshold used for CAM pred-mask focusing.')
parser.add_argument('--xai_every', default=10, type=int, help='Save XAI panels every N epochs.')
parser.add_argument('--xai_num_samples', default=4, type=int, help='How many val samples to visualize.')

# Cross-validation options
# K-Fold CV is ON by default (k=5). Pass --no_kfold to fall back to a single train/val split.
parser.add_argument('--use_kfold', dest='use_kfold', action='store_true',
                    help='Enable K-Fold cross validation (default: enabled).')
parser.add_argument('--no_kfold', dest='use_kfold', action='store_false',
                    help='Disable K-Fold and use a single train/val split instead.')
parser.set_defaults(use_kfold=True)
parser.add_argument('--kfold', default=5, type=int, help='Number of folds for K-Fold cross validation (default: 5).')
args = parser.parse_args()


# =============================================================================
# LOSS
# =============================================================================
class UnifiedBoundaryFocalDiceLoss(nn.Module):
    def __init__(
        self,
        weight_dice: float = 1.0,
        weight_focal_bce: float = 1.0,
        weight_boundary: float = 0.4,
        focal_gamma: float = 2.0,
        smooth: float = 1e-6
    ):
        super().__init__()
        self.weight_dice = weight_dice
        self.weight_focal_bce = weight_focal_bce
        self.weight_boundary = weight_boundary
        self.focal_gamma = focal_gamma
        self.smooth = smooth

        self.register_buffer('sobel_x', torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3))

        self.register_buffer('sobel_y', torch.tensor([
            [-1, -2, -1],
            [0,  0,  0],
            [1,  2,  1]
        ], dtype=torch.float32).view(1, 1, 3, 3))

    def _compute_boundary(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > 1:
            x_gray = x.mean(dim=1, keepdim=True)
        else:
            x_gray = x
        edge_x = F.conv2d(x_gray, self.sobel_x, padding=1)
        edge_y = F.conv2d(x_gray, self.sobel_y, padding=1)
        return torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-8)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce)
        focal_bce = ((1 - pt) ** self.focal_gamma * bce).mean()

        pred_sigmoid = torch.sigmoid(pred)
        intersection = (pred_sigmoid * target).sum()
        dice = (2. * intersection + self.smooth) / (pred_sigmoid.sum() + target.sum() + self.smooth)
        dice_loss = 1 - dice

        pred_boundary = self._compute_boundary(pred_sigmoid)
        target_boundary = self._compute_boundary(target)
        boundary_loss = F.l1_loss(pred_boundary, target_boundary)

        return (
            self.weight_dice * dice_loss +
            self.weight_focal_bce * focal_bce +
            self.weight_boundary * boundary_loss
        )


# =============================================================================
# METERS + METRICS
# =============================================================================
class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(1, self.count)


def calculate_accuracy(output, target, threshold=0.5):
    with torch.no_grad():
        probs = torch.sigmoid(output)
        preds = (probs > threshold).float()
        correct = (preds == target).float()
        return correct.mean().item()


def calculate_comprehensive_metrics(output, target, threshold=0.5):
    """
    Uses your imported dice_coef/sensitivity/specificity on logits + GT
    and sklearn metrics on binarized probs.
    """
    with torch.no_grad():
        probs = torch.sigmoid(output).cpu().numpy()
        target_np = target.cpu().numpy()

        metrics = {}
        labels = ['WT', 'TC', 'ET']
        totals = {'dice': 0, 'sensitivity': 0, 'specificity': 0, 'auc': 0, 'precision': 0, 'recall': 0, 'f1': 0}

        for i, label in enumerate(labels):
            pred_logits = output[:, i:i+1, :, :]
            gt = target[:, i:i+1, :, :]

            pred_probs = probs[:, i, :, :].flatten()
            pred_binary = (pred_probs > threshold).astype(int)
            gt_binary = target_np[:, i, :, :].flatten().astype(int)

            d = dice_coef(pred_logits, gt)
            sens = sensitivity(pred_logits, gt)
            spec = specificity(pred_logits, gt)

            try:
                auc = roc_auc_score(gt_binary, pred_probs) if len(np.unique(gt_binary)) > 1 else 0.5
                prec = precision_score(gt_binary, pred_binary, zero_division=0)
                rec = recall_score(gt_binary, pred_binary, zero_division=0)
                f1 = f1_score(gt_binary, pred_binary, zero_division=0)
            except Exception:
                auc, prec, f1 = 0.5, 0.0, 0.0
                rec = float(sens)

            metrics[label] = {
                'dice': float(d),
                'sensitivity': float(sens),
                'specificity': float(spec),
                'auc': float(auc),
                'precision': float(prec),
                'recall': float(rec),
                'f1': float(f1),
            }
            for k in totals:
                totals[k] += metrics[label][k]

        metrics['average'] = {k: float(v / 3) for k, v in totals.items()}
        return metrics


# =============================================================================
# INTERMEDIATE FEATURE HOOKS (debug-style XAI)
# =============================================================================
INTERMEDIATE_FEATURES = {}
INTERMEDIATE_HOOKS = []


def _safe_tensor_stats(t):
    try:
        t_detached = t.detach()
        return {
            'shape': list(t_detached.shape),
            'min': float(t_detached.min().item()),
            'max': float(t_detached.max().item()),
            'mean': float(t_detached.mean().item()),
        }
    except Exception:
        return {'shape': [], 'min': 0.0, 'max': 0.0, 'mean': 0.0}


def _make_hook(name):
    def hook(module, inputs, output):
        INTERMEDIATE_FEATURES[name] = {'after': _safe_tensor_stats(output)}
    return hook


def attach_intermediate_hooks(model):
    targets = []
    for name, module in model.named_modules():
        nl = name.lower()
        cl = module.__class__.__name__.lower()

        if 'ssblock' in nl or 'ssblock' in cl:
            INTERMEDIATE_HOOKS.append(module.register_forward_hook(_make_hook(f'SSBlock:{name}')))
            targets.append(name)

        if 'attention' in nl or 'transformer' in cl:
            INTERMEDIATE_HOOKS.append(module.register_forward_hook(_make_hook(f'Attention:{name}')))
            targets.append(name)

        if 'skiprefine' in nl or 'refine' in cl:
            INTERMEDIATE_HOOKS.append(module.register_forward_hook(_make_hook(f'SkipRefine:{name}')))
            targets.append(name)

    return targets


def log_intermediate_summaries():
    if not INTERMEDIATE_FEATURES:
        logging.info('No intermediate features captured.')
        return
    for key, rec in INTERMEDIATE_FEATURES.items():
        st = rec.get('after', {})
        logging.info(f"{key}: shape={st.get('shape')} min={st.get('min'):.4f} max={st.get('max'):.4f} mean={st.get('mean'):.4f}")


# =============================================================================
# XAI: CORRECT GRAD-CAM FOR SEGMENTATION + CORRECT MODALITY LABELING
# =============================================================================
MODALITY_ORDER = ["FLAIR", "T1", "T1CE", "T2"]  # IMPORTANT: matches your preprocessing pipeline


class GradCAMSeg:
    """
    Correct (standard) Grad-CAM for segmentation, prediction-driven focus:
    score_c = sum( logit_c * pred_mask_c ), pred_mask_c = (sigmoid(logit_c) > thr)
    """
    def __init__(self, model, target_layer, thr: float = 0.5):
        self.model = model
        self.target_layer = target_layer
        self.thr = thr
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out

        def backward_hook(module, grad_inp, grad_out):
            self.gradients = grad_out[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, x: torch.Tensor, target_class: int) -> torch.Tensor:
        """
        x: (1,4,H,W)
        returns cam: (1,H,W) normalized [0,1]
        """
        self.model.eval()

        # clone for safety
        x = x.clone().detach().requires_grad_(True)

        logits = self.model(x)  # (1,3,H,W)
        self.model.zero_grad(set_to_none=True)

        logit_c = logits[:, target_class, :, :]  # (1,H,W)
        prob_c = torch.sigmoid(logit_c)
        pred_mask = (prob_c > self.thr).float()

        # prediction-focused score; fallback if empty
        if pred_mask.sum() > 0:
            score = (logit_c * pred_mask).sum()
        else:
            score = logit_c.sum()

        score.backward(retain_graph=False)

        grads = self.gradients  # (1,C,h,w)
        acts = self.activations  # (1,C,h,w)

        weights = grads.mean(dim=(2, 3), keepdim=True)  # (1,C,1,1)
        cam = (weights * acts).sum(dim=1)               # (1,h,w)
        cam = F.relu(cam)

        cam = F.interpolate(cam.unsqueeze(1), size=x.shape[2:], mode='bilinear', align_corners=False).squeeze(1)

        # normalize
        cam_min = cam.min()
        cam_max = cam.max()
        if (cam_max - cam_min) > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        return cam.detach()


def get_gradcam_target_layer(model):
    # Reasonable default for LGSegNet
    try:
        return model.encoder.stage3[-1]
    except Exception:
        try:
            return model.encoder.stage3
        except Exception:
            return model.context[0]


def _normalize01_np(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    mn, mx = x.min(), x.max()
    if mx - mn < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn)


def create_gradcam_visualization(model, input_tensor, target_tensor, save_path,
                                 class_names=('WT', 'TC', 'ET'),
                                 cam_thr=0.5):
    """
    Correct XAI figure:
    - shows modalities correctly labeled (FLAIR/T1/T1CE/T2)
    - CAM explains prediction (prediction-focused score)
    """
    model.eval()
    device = next(model.parameters()).device

    input_tensor = input_tensor.to(device)
    target_tensor = target_tensor.to(device)

    # target layer
    target_layer = get_gradcam_target_layer(model)
    cam_engine = GradCAMSeg(model, target_layer, thr=cam_thr)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.sigmoid(logits)
        pred_bin = (probs > cam_thr).float()

    B = min(input_tensor.size(0), 4)
    ncls = len(class_names)

    # Layout:
    # Col0-3: modalities
    # Col4: GT combined
    # Col5: Pred combined
    # Col6-8: CAM for WT/TC/ET
    fig, axes = plt.subplots(B, 6 + ncls, figsize=(4 * (6 + ncls), 4 * B))
    if B == 1:
        axes = axes.reshape(1, -1)

    fig.suptitle('XAI (Correct): Modalities + GT/Pred + Grad-CAM (prediction-focused)', fontsize=16, fontweight='bold')

    for b in range(B):
        # modalities
        for m in range(4):
            img_m = input_tensor[b, m].detach().cpu().numpy()
            img_m = _normalize01_np(img_m)
            axes[b, m].imshow(img_m, cmap='gray')
            axes[b, m].set_title(MODALITY_ORDER[m] if b == 0 else "")
            axes[b, m].axis('off')

        # GT combined (RGB)
        gt = target_tensor[b].detach().cpu().numpy()  # (3,H,W)
        gt_rgb = np.zeros((gt.shape[1], gt.shape[2], 3), dtype=np.float32)
        gt_rgb[..., 0] = gt[0]  # WT
        gt_rgb[..., 1] = gt[1]  # TC
        gt_rgb[..., 2] = gt[2]  # ET

        # Pred combined (RGB)
        pr = pred_bin[b].detach().cpu().numpy()
        pr_rgb = np.zeros((pr.shape[1], pr.shape[2], 3), dtype=np.float32)
        pr_rgb[..., 0] = pr[0]
        pr_rgb[..., 1] = pr[1]
        pr_rgb[..., 2] = pr[2]

        axes[b, 4].imshow(gt_rgb)
        axes[b, 4].set_title("GT" if b == 0 else "")
        axes[b, 4].axis('off')

        axes[b, 5].imshow(pr_rgb)
        axes[b, 5].set_title("Pred" if b == 0 else "")
        axes[b, 5].axis('off')

        # CAM per class (enable grad)
        for c in range(ncls):
            with torch.enable_grad():
                cam = cam_engine.generate(input_tensor[b:b+1], target_class=c)[0].detach().cpu().numpy()
            # overlay on fused image (mean of modalities)
            fused = input_tensor[b].detach().cpu().numpy().mean(axis=0)
            fused = _normalize01_np(fused)
            fused_rgb = np.stack([fused]*3, axis=-1)
            heat = plt.cm.jet(cam)[..., :3]
            blended = 0.5 * fused_rgb + 0.5 * heat
            axes[b, 6 + c].imshow(blended)
            axes[b, 6 + c].set_title(f"Grad-CAM {class_names[c]}" if b == 0 else "")
            axes[b, 6 + c].axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    logging.info(f"XAI Grad-CAM visualization saved to: {save_path}")


def save_gradcam_batch(model, val_loader, epoch, save_dir, num_samples=4, cam_thr=0.5):
    model.eval()
    device = next(model.parameters()).device

    try:
        inputs, targets = next(iter(val_loader))
        inputs = inputs[:num_samples].to(device)
        targets = targets[:num_samples].to(device)

        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f'gradcam_epoch_{epoch}.png')
        create_gradcam_visualization(model, inputs, targets, save_path, cam_thr=cam_thr)
    except Exception as e:
        logging.warning(f"Could not generate Grad-CAM visualization: {e}")


# =============================================================================
# PLOTTING FUNCTIONS (Same as train_LGSegNet.py)
# =============================================================================
def create_basic_training_plots(training_history, save_dir):
    train_losses = training_history.get('train_losses', [])
    val_losses = training_history.get('val_losses', [])
    train_ious = training_history.get('train_ious', [])
    val_ious = training_history.get('val_ious', [])
    train_accuracies = training_history.get('train_accuracies', [])
    val_accuracies = training_history.get('val_accuracies', [])
    
    if not (train_losses and val_losses):
        print(" ⚠️    No basic training metrics found for plotting")
        return
    
    epochs = list(range(len(train_losses)))
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Basic Training Progress', fontsize=16, fontweight='bold')
    
    # Loss plot
    axes[0, 0].plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    axes[0, 0].plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    axes[0, 0].set_title('Training and Validation Loss', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # IoU plot
    axes[0, 1].plot(epochs, train_ious, 'g-', label='Train IoU', linewidth=2)
    axes[0, 1].plot(epochs, val_ious, 'm-', label='Validation IoU', linewidth=2)
    axes[0, 1].set_title('Training and Validation IoU', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('IoU')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Accuracy plot
    if train_accuracies and val_accuracies:
        axes[1, 0].plot(epochs, train_accuracies, 'c-', label='Train Accuracy', linewidth=2)
        axes[1, 0].plot(epochs, val_accuracies, 'orange', label='Validation Accuracy', linewidth=2)
        axes[1, 0].set_title('Training and Validation Accuracy', fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    else:
        axes[1, 0].text(0.5, 0.5, 'No Accuracy Data Available', ha='center', va='center', transform=axes[1, 0].transAxes)
        axes[1, 0].set_title('Accuracy (No Data)', fontweight='bold')
    
    # Combined metrics plot
    axes[1, 1].plot(epochs, train_losses, 'b-', alpha=0.7, label='Train Loss')
    axes[1, 1].plot(epochs, val_losses, 'r-', alpha=0.7, label='Val Loss')
    ax_twin = axes[1, 1].twinx()
    ax_twin.plot(epochs, train_ious, 'g--', alpha=0.7, label='Train IoU')
    ax_twin.plot(epochs, val_ious, 'm--', alpha=0.7, label='Val IoU')
    
    axes[1, 1].set_title('Combined Training Progress', fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    ax_twin.set_ylabel('IoU')
    axes[1, 1].legend(loc='upper left')
    ax_twin.legend(loc='upper right')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'basic_training_progress.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, 'basic_training_progress.pdf'), bbox_inches='tight')
    plt.close()
    print(f" 📊  Basic training plots saved to: {save_dir}")

def create_validation_specific_plots(training_history, save_dir):
    """Create validation-only detailed metrics plots"""
    val_detailed = training_history.get('val_detailed_metrics', [])
    if not val_detailed:
        print(" ⚠️    No validation detailed metrics available")
        return
    
    epochs = [m['epoch'] for m in val_detailed]
    labels = ['WT', 'TC', 'ET', 'average']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle('Validation Performance Analysis - All Metrics', fontsize=16, fontweight='bold')
    
    validation_metrics = [
        ('dice', 'Dice Coefficient', 'Segmentation Overlap Quality'),
        ('sensitivity', 'Sensitivity (Recall)', 'True Positive Detection Rate'),
        ('specificity', 'Specificity', 'True Negative Detection Rate'),
        ('auc', 'AUC-ROC', 'Classification Performance'),
        ('precision', 'Precision', 'Positive Prediction Accuracy'),
        ('f1', 'F1-Score', 'Balanced Precision-Recall'),
        ('recall', 'Recall', 'Same as Sensitivity'),
    ]
    
    for idx, (metric, title, description) in enumerate(validation_metrics):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]
        
        for label, color in zip(labels, colors):
            values = []
            for m in val_detailed:
                if label in m and metric in m[label]:
                    values.append(m[label][metric])
                else:
                    values.append(0)
            if values and any(v > 0 for v in values):
                line_style = '--' if label == 'average' else '-'
                line_width = 3 if label == 'average' else 2
                marker_size = 8 if label == 'average' else 6
                alpha = 0.9 if label == 'average' else 0.7
                ax.plot(epochs, values, marker='o', linewidth=line_width, 
                       markersize=marker_size, label=label, color=color, 
                       alpha=alpha, linestyle=line_style)
        
        ax.set_title(f'{title}\n{description}', fontweight='bold', fontsize=11)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(title)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
    
    # Final metrics bar chart (position [2,1])
    ax = axes[2, 1]
    if val_detailed:
        last_metrics = val_detailed[-1]
        metric_names = ['dice', 'sensitivity', 'specificity', 'auc', 'precision', 'f1']
        x = np.arange(len(metric_names))
        width = 0.2
        for i, (label, color) in enumerate(zip(['WT', 'TC', 'ET'], colors[:3])):
            if label in last_metrics:
                vals = [last_metrics[label].get(m, 0) for m in metric_names]
                ax.bar(x + i*width, vals, width, label=label, color=color, alpha=0.8)
        ax.set_xticks(x + width)
        ax.set_xticklabels(metric_names, rotation=45, ha='right')
        ax.set_ylabel('Score')
        ax.set_title('Final Epoch - Per-Class Metrics', fontweight='bold')
        ax.legend()
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, axis='y')
    
    # Metrics heatmap (position [2,2])
    ax = axes[2, 2]
    if val_detailed:
        last_metrics = val_detailed[-1]
        metric_names = ['dice', 'sens', 'spec', 'auc', 'prec', 'f1']
        metric_keys = ['dice', 'sensitivity', 'specificity', 'auc', 'precision', 'f1']
        data = []
        for label in ['WT', 'TC', 'ET', 'average']:
            if label in last_metrics:
                row = [last_metrics[label].get(k, 0) for k in metric_keys]
                data.append(row)
        if data:
            im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
            ax.set_xticks(range(len(metric_names)))
            ax.set_xticklabels(metric_names)
            ax.set_yticks(range(4))
            ax.set_yticklabels(['WT', 'TC', 'ET', 'Avg'])
            for i in range(len(data)):
                for j in range(len(data[0])):
                    ax.text(j, i, f'{data[i][j]:.2f}', ha='center', va='center', fontsize=9)
            ax.set_title('Final Metrics Heatmap', fontweight='bold')
            plt.colorbar(im, ax=ax, shrink=0.8)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'validation_analysis.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, 'validation_analysis.pdf'), bbox_inches='tight')
    plt.close()
    
    print(f" 📊  Validation analysis plots saved to: {save_dir}")

def create_training_specific_plots(training_history, save_dir):
    """Create training-only detailed metrics plots"""
    train_detailed = training_history.get('train_detailed_metrics', [])
    if not train_detailed:
        print(" ⚠️    No training detailed metrics available")
        return
    
    epochs = [m['epoch'] for m in train_detailed]
    labels = ['WT', 'TC', 'ET', 'average']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle('Training Performance Analysis - All Metrics', fontsize=16, fontweight='bold')
    
    metrics_list = [
        ('dice', 'Dice Coefficient', 'Segmentation Overlap Quality'),
        ('sensitivity', 'Sensitivity (Recall)', 'True Positive Detection Rate'),
        ('specificity', 'Specificity', 'True Negative Detection Rate'),
        ('auc', 'AUC-ROC', 'Classification Performance'),
        ('precision', 'Precision', 'Positive Prediction Accuracy'),
        ('f1', 'F1-Score', 'Balanced Precision-Recall'),
        ('recall', 'Recall', 'Same as Sensitivity'),
    ]
    
    for idx, (metric, title, description) in enumerate(metrics_list):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]
        
        for label, color in zip(labels, colors):
            values = []
            for m in train_detailed:
                if label in m and metric in m[label]:
                    values.append(m[label][metric])
                else:
                    values.append(0)
            if values and any(v > 0 for v in values):
                line_style = '--' if label == 'average' else '-'
                line_width = 3 if label == 'average' else 2
                ax.plot(epochs, values, marker='o', linewidth=line_width, 
                       markersize=6, label=label, color=color, alpha=0.8, linestyle=line_style)
        
        ax.set_title(f'{title}\n{description}', fontweight='bold', fontsize=11)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(title)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
    
    # Final training metrics bar chart
    ax = axes[2, 1]
    if train_detailed:
        last_metrics = train_detailed[-1]
        metric_names = ['dice', 'sensitivity', 'specificity', 'auc', 'precision', 'f1']
        x = np.arange(len(metric_names))
        width = 0.2
        for i, (label, color) in enumerate(zip(['WT', 'TC', 'ET'], colors[:3])):
            if label in last_metrics:
                vals = [last_metrics[label].get(m, 0) for m in metric_names]
                ax.bar(x + i*width, vals, width, label=label, color=color, alpha=0.8)
        ax.set_xticks(x + width)
        ax.set_xticklabels(metric_names, rotation=45, ha='right')
        ax.set_ylabel('Score')
        ax.set_title('Final Training - Per-Class Metrics', fontweight='bold')
        ax.legend()
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, axis='y')
    
    # Training metrics heatmap
    ax = axes[2, 2]
    if train_detailed:
        last_metrics = train_detailed[-1]
        metric_names = ['dice', 'sens', 'spec', 'auc', 'prec', 'f1']
        metric_keys = ['dice', 'sensitivity', 'specificity', 'auc', 'precision', 'f1']
        data = []
        for label in ['WT', 'TC', 'ET', 'average']:
            if label in last_metrics:
                row = [last_metrics[label].get(k, 0) for k in metric_keys]
                data.append(row)
        if data:
            im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
            ax.set_xticks(range(len(metric_names)))
            ax.set_xticklabels(metric_names)
            ax.set_yticks(range(4))
            ax.set_yticklabels(['WT', 'TC', 'ET', 'Avg'])
            for i in range(len(data)):
                for j in range(len(data[0])):
                    ax.text(j, i, f'{data[i][j]:.2f}', ha='center', va='center', fontsize=9)
            ax.set_title('Training Metrics Heatmap', fontweight='bold')
            plt.colorbar(im, ax=ax, shrink=0.8)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_analysis.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, 'training_analysis.pdf'), bbox_inches='tight')
    plt.close()
    
    print(f" 📊  Training analysis plots saved to: {save_dir}")

def create_train_val_comparison_plots(training_history, save_dir):
    """Create plots comparing training vs validation - all classes combined"""
    train_detailed = training_history.get('train_detailed_metrics', [])
    val_detailed = training_history.get('val_detailed_metrics', [])
    
    if not train_detailed or not val_detailed:
        print(" ⚠️    Missing train or val detailed metrics for comparison")
        return
    
    epochs = [m['epoch'] for m in val_detailed]
    classes = ['WT', 'TC', 'ET']
    class_colors = {'WT': '#FF6B6B', 'TC': '#4ECDC4', 'ET': '#45B7D1'}
    metrics_to_compare = ['dice', 'sensitivity', 'specificity', 'auc', 'precision', 'f1']
    
    # Plot 1: All classes on same plot for each metric (Train vs Val comparison)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Train vs Validation - All Classes Combined', fontsize=16, fontweight='bold')
    
    for idx, metric in enumerate(metrics_to_compare):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]
        
        # Plot each class with solid (val) and dashed (train) lines
        for cls in classes:
            train_vals = [m[cls].get(metric, 0) for m in train_detailed]
            val_vals = [m[cls].get(metric, 0) for m in val_detailed]
            
            ax.plot(epochs[:len(val_vals)], val_vals, '-o', label=f'{cls} Val', 
                   color=class_colors[cls], linewidth=2, markersize=4)
            ax.plot(epochs[:len(train_vals)], train_vals, '--s', label=f'{cls} Train', 
                   color=class_colors[cls], linewidth=2, markersize=4, alpha=0.6)
        
        ax.set_title(f'{metric.capitalize()}', fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.capitalize())
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'train_val_comparison.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, 'train_val_comparison.pdf'), bbox_inches='tight')
    plt.close()
    
    # Plot 2: Final epoch bar chart - all classes and metrics combined
    if train_detailed and val_detailed:
        train_last = train_detailed[-1]
        val_last = val_detailed[-1]
        
        fig, ax = plt.subplots(figsize=(14, 6))
        fig.suptitle('Final Epoch: All Classes - Training vs Validation', fontsize=14, fontweight='bold')
        
        metrics = ['dice', 'sensitivity', 'specificity', 'auc', 'precision', 'f1']
        x = np.arange(len(metrics))
        width = 0.12
        
        # Plot bars for each class (train and val)
        for i, cls in enumerate(classes):
            train_vals = [train_last[cls].get(m, 0) for m in metrics]
            val_vals = [val_last[cls].get(m, 0) for m in metrics]
            
            ax.bar(x + (i*2)*width - 2.5*width, train_vals, width, 
                  label=f'{cls} Train', color=class_colors[cls], alpha=0.5, hatch='//')
            ax.bar(x + (i*2+1)*width - 2.5*width, val_vals, width, 
                  label=f'{cls} Val', color=class_colors[cls], alpha=0.9)
        
        ax.set_xticks(x)
        ax.set_xticklabels([m.capitalize() for m in metrics])
        ax.set_ylabel('Score')
        ax.set_ylim(0, 1.05)
        ax.legend(loc='upper right', fontsize=9, ncol=3)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'train_val_final_combined.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # Plot 3: Average metrics comparison (all classes averaged)
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle('Average Metrics (All Classes) - Train vs Validation Over Epochs', fontsize=14, fontweight='bold')
    
    for metric in ['dice', 'sensitivity', 'auc']:
        train_vals = [m['average'].get(metric, 0) for m in train_detailed]
        val_vals = [m['average'].get(metric, 0) for m in val_detailed]
        
        ax.plot(epochs[:len(val_vals)], val_vals, '-o', label=f'{metric.capitalize()} Val', linewidth=2)
        ax.plot(epochs[:len(train_vals)], train_vals, '--s', label=f'{metric.capitalize()} Train', linewidth=2, alpha=0.6)
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Score')
    ax.legend(ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'average_metrics_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f" 📊  Train vs Val comparison plots saved to: {save_dir}")

def create_per_class_evolution_plot(training_history, save_dir):
    """Plot how each class metric evolves - all classes combined on same plot"""
    train_detailed = training_history.get('train_detailed_metrics', [])
    val_detailed = training_history.get('val_detailed_metrics', [])
    
    if not val_detailed:
        return
    
    epochs = [m['epoch'] for m in val_detailed]
    classes = ['WT', 'TC', 'ET']
    class_colors = {'WT': '#FF6B6B', 'TC': '#4ECDC4', 'ET': '#45B7D1'}
    metrics = ['dice', 'sensitivity', 'specificity', 'auc', 'precision', 'f1']
    
    # Create 2x3 grid: rows = Train/Val, cols = metrics
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('All Classes Combined - Metrics Evolution', fontsize=14, fontweight='bold')
    
    for col, metric in enumerate(metrics[:3]):  # First 3 metrics in top row
        # Validation
        ax = axes[0, col]
        for cls in classes:
            vals = [m[cls].get(metric, 0) for m in val_detailed if cls in m]
            ax.plot(epochs[:len(vals)], vals, '-o', label=cls, color=class_colors[cls], linewidth=2, markersize=4)
        ax.set_title(f'Validation - {metric.capitalize()}', fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.capitalize())
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
        
        # Training
        ax = axes[1, col]
        for cls in classes:
            if train_detailed:
                vals = [m[cls].get(metric, 0) for m in train_detailed if cls in m]
                ax.plot(epochs[:len(vals)], vals, '-o', label=cls, color=class_colors[cls], linewidth=2, markersize=4)
        ax.set_title(f'Training - {metric.capitalize()}', fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.capitalize())
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'per_class_evolution.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Additional plot for remaining metrics (AUC, Precision, F1)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('All Classes Combined - Additional Metrics', fontsize=14, fontweight='bold')
    
    for col, metric in enumerate(metrics[3:]):  # Last 3 metrics
        # Validation
        ax = axes[0, col]
        for cls in classes:
            vals = [m[cls].get(metric, 0) for m in val_detailed if cls in m]
            ax.plot(epochs[:len(vals)], vals, '-o', label=cls, color=class_colors[cls], linewidth=2, markersize=4)
        ax.set_title(f'Validation - {metric.capitalize()}', fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.capitalize())
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
        
        # Training
        ax = axes[1, col]
        for cls in classes:
            if train_detailed:
                vals = [m[cls].get(metric, 0) for m in train_detailed if cls in m]
                ax.plot(epochs[:len(vals)], vals, '-o', label=cls, color=class_colors[cls], linewidth=2, markersize=4)
        ax.set_title(f'Training - {metric.capitalize()}', fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.capitalize())
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'per_class_evolution_additional.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f" 📊  Per-class evolution plots saved")

def create_learning_curves_plot(training_history, save_dir):
    """Create detailed learning curves with train/val gap analysis"""
    train_losses = training_history.get('train_losses', [])
    val_losses = training_history.get('val_losses', [])
    train_ious = training_history.get('train_ious', [])
    val_ious = training_history.get('val_ious', [])
    
    if not train_losses:
        return
    
    epochs = list(range(len(train_losses)))
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Learning Curves Analysis', fontsize=14, fontweight='bold')
    
    # Loss curves with gap
    axes[0, 0].plot(epochs, train_losses, 'b-', label='Train', linewidth=2)
    axes[0, 0].plot(epochs, val_losses, 'r-', label='Validation', linewidth=2)
    axes[0, 0].fill_between(epochs, train_losses, val_losses, alpha=0.2, color='purple')
    axes[0, 0].set_title('Loss Curves (gap = overfitting indicator)')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # IoU curves with gap
    axes[0, 1].plot(epochs, train_ious, 'b-', label='Train', linewidth=2)
    axes[0, 1].plot(epochs, val_ious, 'r-', label='Validation', linewidth=2)
    axes[0, 1].fill_between(epochs, train_ious, val_ious, alpha=0.2, color='purple')
    axes[0, 1].set_title('IoU Curves')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('IoU')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Train-Val gap over time
    loss_gap = [abs(t - v) for t, v in zip(train_losses, val_losses)]
    iou_gap = [abs(t - v) for t, v in zip(train_ious, val_ious)]
    axes[1, 0].plot(epochs, loss_gap, 'purple', label='Loss Gap', linewidth=2)
    axes[1, 0].plot(epochs, iou_gap, 'orange', label='IoU Gap', linewidth=2)
    axes[1, 0].set_title('Generalization Gap Over Time')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Gap')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Smoothed validation IoU
    window = min(5, len(val_ious))
    if window > 1:
        smoothed = np.convolve(val_ious, np.ones(window)/window, mode='valid')
        axes[1, 1].plot(epochs, val_ious, 'r-', alpha=0.3, label='Raw Val IoU')
        axes[1, 1].plot(epochs[window-1:], smoothed, 'r-', linewidth=2, label=f'Smoothed (w={window})')
        best_idx = np.argmax(val_ious)
        axes[1, 1].axvline(x=best_idx, color='g', linestyle='--', label=f'Best @ epoch {best_idx}')
        axes[1, 1].scatter([best_idx], [val_ious[best_idx]], color='g', s=100, zorder=5)
    axes[1, 1].set_title('Validation IoU with Best Epoch')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('IoU')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'learning_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f" 📊  Learning curves plot saved")

def create_comprehensive_plots(training_history, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    create_basic_training_plots(training_history, save_dir)
    create_training_specific_plots(training_history, save_dir)
    create_validation_specific_plots(training_history, save_dir)
    create_train_val_comparison_plots(training_history, save_dir)
    create_per_class_evolution_plot(training_history, save_dir)
    create_learning_curves_plot(training_history, save_dir)
    print(f" ✅  All plots saved to: {save_dir}")


def format_training_results_table(training_history, best_iou, total_params, total_time):
    """Display comprehensive training results matching the exact requested format"""
    
    # Get data
    train_losses = training_history.get('train_losses', [])
    val_losses = training_history.get('val_losses', [])
    train_ious = training_history.get('train_ious', [])
    val_ious = training_history.get('val_ious', [])
    train_accs = training_history.get('train_accuracies', [])
    val_accs = training_history.get('val_accuracies', [])
    train_detailed = training_history.get('train_detailed_metrics', [])
    val_detailed = training_history.get('val_detailed_metrics', [])
    
    num_epochs = len(train_losses)
    best_epoch = np.argmax(val_ious) if val_ious else 0
    
    # Header
    print("\n" + "="*140)
    print("LGSegNet MODEL TRAINING & VALIDATION RESULTS")
    print("="*140)
    
    # Basic metrics table
    print(f"{'Metric':<16}{'Train Mean':<13}{'Train Std':<13}{'Train Final':<13}{'Val Mean':<13}{'Val Std':<13}{'Val Final':<13}{'Best/Peak':<13}")
    print("-"*140)
    
    if train_losses:
        print(f"{'Loss':<16}{np.mean(train_losses):<13.3f}{np.std(train_losses):<13.3f}{train_losses[-1]:<13.3f}"
              f"{np.mean(val_losses):<13.3f}{np.std(val_losses):<13.3f}{val_losses[-1]:<13.3f}{np.min(val_losses):<13.3f}")
    if train_ious:
        print(f"{'IoU':<16}{np.mean(train_ious):<13.3f}{np.std(train_ious):<13.3f}{train_ious[-1]:<13.3f}"
              f"{np.mean(val_ious):<13.3f}{np.std(val_ious):<13.3f}{val_ious[-1]:<13.3f}{best_iou:<13.3f}")
    if train_accs:
        print(f"{'Accuracy':<16}{np.mean(train_accs):<13.3f}{np.std(train_accs):<13.3f}{train_accs[-1]:<13.3f}"
              f"{np.mean(val_accs):<13.3f}{np.std(val_accs):<13.3f}{val_accs[-1]:<13.3f}{np.max(val_accs):<13.3f}")
    
    print("-"*140)
    
    # Model Info
    print(f"{'Model Info':<16}{'Value':<46}{'Details':<40}")
    print("-"*100)
    print(f"{'Parameters':<16}{'':<46}{'LGSegNet Architecture':<40}")
    print(f"{'Epochs Trained':<16}{num_epochs:<46}{'With SSBlock + MobileViT Attention':<40}")
    print(f"{'Training Time':<16}{'':<46}{'Lightweight encoder + decoder':<40}")
    print(f"{'Architecture':<16}{'LGSegNet + SSBlock + Context':<46}{'High-performance segmentation':<40}")
    
    # Detailed metrics
    if val_detailed and train_detailed:
        print("\n" + "="*140)
        print("COMPREHENSIVE DETAILED METRICS - TRAINING & VALIDATION")
        print("="*140)
        
        print("\nCOMPREHENSIVE DETAILED METRICS - TRAINING & VALIDATION (MEAN/STD/FINAL)")
        print("-"*180)
        print(f"{'Label':<9}{'Metric':<13}{'Train Mean':<13}{'Train Std':<13}{'Train Final':<13}{'Val Mean':<13}{'Val Std':<13}{'Val Final':<13}")
        print("-"*180)
        
        labels = ['WT', 'TC', 'ET', 'AVG']
        label_keys = ['WT', 'TC', 'ET', 'average']
        metric_names = ['dice', 'sensitivity', 'specificity', 'auc', 'precision', 'recall', 'f1']
        
        # Collect all values
        train_values = {label: {m: [] for m in metric_names} for label in label_keys}
        val_values = {label: {m: [] for m in metric_names} for label in label_keys}
        
        for dm in train_detailed:
            for label in label_keys:
                if label in dm:
                    for m in metric_names:
                        if m in dm[label]:
                            train_values[label][m].append(dm[label][m])
        
        for dm in val_detailed:
            for label in label_keys:
                if label in dm:
                    for m in metric_names:
                        if m in dm[label]:
                            val_values[label][m].append(dm[label][m])
        
        # Get final values
        last_train = train_detailed[-1] if train_detailed else {}
        last_val = val_detailed[-1] if val_detailed else {}
        
        for label_display, label_key in zip(labels, label_keys):
            first_metric = True
            for m in metric_names:
                train_vals = train_values[label_key][m]
                val_vals = val_values[label_key][m]
                
                train_mean = np.mean(train_vals) if train_vals else 0
                train_std = np.std(train_vals) if train_vals else 0
                train_final = last_train.get(label_key, {}).get(m, 0)
                
                val_mean = np.mean(val_vals) if val_vals else 0
                val_std = np.std(val_vals) if val_vals else 0
                val_final = last_val.get(label_key, {}).get(m, 0)
                
                if first_metric:
                    print(f"{label_display:<9}{m:<13}{train_mean:<13.3f}{train_std:<13.3f}{train_final:<13.3f}"
                          f"{val_mean:<13.3f}{val_std:<13.3f}{val_final:<13.3f}")
                    first_metric = False
                else:
                    print(f"{'':<9}{m:<13}{train_mean:<13.3f}{train_std:<13.3f}{train_final:<13.3f}"
                          f"{val_mean:<13.3f}{val_std:<13.3f}{val_final:<13.3f}")
        
        print("-"*180)
    
    print("\n")
    logging.info(f"Total training time: {total_time/3600:.2f} hours")
    logging.info(f"Best validation IoU: {best_iou:.4f}")
    logging.info(f"Final epoch: {num_epochs - 1}")
    logging.info(f"Model parameters: {total_params:,}")


def write_fold_results_table_csv(training_history, save_path,
                                 fold_label=None, best_iou=None,
                                 total_params=None, total_time=None,
                                 num_train=None, num_val=None):
    """
    Write the per-fold results CSV in the exact 'complete table' format:

        Label | Metric | Train Mean | Train Std | Train Final | Val Mean | Val Std | Val Final
        WT    | dice   |   0.404    |   0.211   |    0.615    |  0.473   |  0.192  |   0.665
        WT    | sens.. |    ...
        ...
        TC    | dice   |    ...
        ...
        ET    | dice   |    ...
        ...
        AVG   | dice   |    ...

    A small metadata block (Fold / Best Val IoU / Params / Time / split sizes) is
    written at the top of the file for traceability.
    """
    train_detailed = training_history.get('train_detailed_metrics', [])
    val_detailed = training_history.get('val_detailed_metrics', [])

    label_keys = ['WT', 'TC', 'ET', 'average']
    label_display = ['WT', 'TC', 'ET', 'AVG']
    metric_names = ['dice', 'sensitivity', 'specificity', 'auc', 'precision', 'recall', 'f1']

    # Aggregate across all logged epochs
    train_values = {lbl: {m: [] for m in metric_names} for lbl in label_keys}
    val_values = {lbl: {m: [] for m in metric_names} for lbl in label_keys}

    for dm in train_detailed:
        for lbl in label_keys:
            if lbl in dm:
                for m in metric_names:
                    if m in dm[lbl]:
                        train_values[lbl][m].append(dm[lbl][m])

    for dm in val_detailed:
        for lbl in label_keys:
            if lbl in dm:
                for m in metric_names:
                    if m in dm[lbl]:
                        val_values[lbl][m].append(dm[lbl][m])

    last_train = train_detailed[-1] if train_detailed else {}
    last_val = val_detailed[-1] if val_detailed else {}

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', newline='') as f:
        w = csv.writer(f)

        # Metadata header (small, easy to skim / parse)
        if fold_label is not None:
            w.writerow(['Fold', fold_label])
        if best_iou is not None:
            w.writerow(['Best Validation IoU', f"{best_iou:.4f}"])
        if total_params is not None:
            w.writerow(['Total Parameters', f"{total_params:,}"])
        if total_time is not None:
            w.writerow(['Training Time (hours)', f"{total_time/3600:.2f}"])
        if num_train is not None:
            w.writerow(['Train Samples', num_train])
        if num_val is not None:
            w.writerow(['Val Samples', num_val])
        w.writerow([])

        # Main results table
        w.writerow(['Label', 'Metric', 'Train Mean', 'Train Std', 'Train Final',
                    'Val Mean', 'Val Std', 'Val Final'])
        for disp, key in zip(label_display, label_keys):
            for m in metric_names:
                tv = train_values[key][m]
                vv = val_values[key][m]

                tm = float(np.mean(tv)) if tv else 0.0
                ts = float(np.std(tv)) if tv else 0.0
                tf = float(last_train.get(key, {}).get(m, 0.0))

                vm = float(np.mean(vv)) if vv else 0.0
                vs = float(np.std(vv)) if vv else 0.0
                vf = float(last_val.get(key, {}).get(m, 0.0))

                w.writerow([disp, m,
                            f"{tm:.3f}", f"{ts:.3f}", f"{tf:.3f}",
                            f"{vm:.3f}", f"{vs:.3f}", f"{vf:.3f}"])


def write_epoch_history_csv(training_history, save_path):
    """Write epoch-by-epoch losses / IoU / accuracy as a CSV (replaces history JSON)."""
    train_losses = training_history.get('train_losses', [])
    val_losses = training_history.get('val_losses', [])
    train_ious = training_history.get('train_ious', [])
    val_ious = training_history.get('val_ious', [])
    train_accs = training_history.get('train_accuracies', [])
    val_accs = training_history.get('val_accuracies', [])
    n = max(len(train_losses), len(val_losses), len(train_ious), len(val_ious),
            len(train_accs), len(val_accs))

    def _g(arr, i):
        return arr[i] if i < len(arr) else ''

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch', 'train_loss', 'val_loss',
                    'train_iou', 'val_iou', 'train_acc', 'val_acc'])
        for i in range(n):
            w.writerow([i,
                        f"{_g(train_losses, i):.6f}" if _g(train_losses, i) != '' else '',
                        f"{_g(val_losses, i):.6f}" if _g(val_losses, i) != '' else '',
                        f"{_g(train_ious, i):.6f}" if _g(train_ious, i) != '' else '',
                        f"{_g(val_ious, i):.6f}" if _g(val_ious, i) != '' else '',
                        f"{_g(train_accs, i):.6f}" if _g(train_accs, i) != '' else '',
                        f"{_g(val_accs, i):.6f}" if _g(val_accs, i) != '' else ''])


def create_csv_training_summary(training_history, best_iou, total_params, total_time, save_path,
                                fold_label=None):
    """Save comprehensive training summary to CSV with mean ± std.

    If fold_label is provided (e.g. 'Fold 2/5'), it is recorded at the top of
    the CSV so the file is identifiable even if moved out of its folder.
    """
    train_detailed = training_history.get('train_detailed_metrics', [])
    val_detailed = training_history.get('val_detailed_metrics', [])
    train_losses = training_history.get('train_losses', [])
    val_losses = training_history.get('val_losses', [])
    train_ious = training_history.get('train_ious', [])
    val_ious = training_history.get('val_ious', [])
    train_accs = training_history.get('train_accuracies', [])
    val_accs = training_history.get('val_accuracies', [])
    
    with open(save_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        
        # Header section
        writer.writerow(['=== LGSegNet TRAINING SUMMARY ==='])
        if fold_label:
            writer.writerow(['Fold', fold_label])
        writer.writerow([])
        
        # Model info
        writer.writerow(['Model Info'])
        writer.writerow(['Total Parameters', f"{total_params:,}"])
        writer.writerow(['Training Time (hours)', f"{total_time/3600:.2f}"])
        writer.writerow(['Total Epochs', len(train_losses)])
        writer.writerow([])
        
        # Best values
        writer.writerow(['Best Values'])
        writer.writerow(['Best Validation IoU', f"{best_iou:.4f}"])
        if val_losses:
            writer.writerow(['Best Validation Loss', f"{np.min(val_losses):.4f}"])
        if val_accs:
            writer.writerow(['Best Validation Accuracy', f"{np.max(val_accs):.4f}"])
        writer.writerow([])
        
        # Training metrics mean ± std
        writer.writerow(['Training Metrics (mean ± std)'])
        writer.writerow(['Metric', 'Train Mean', 'Train Std', 'Val Mean', 'Val Std'])
        if train_losses:
            writer.writerow(['Loss', f"{np.mean(train_losses):.4f}", f"{np.std(train_losses):.4f}", 
                           f"{np.mean(val_losses):.4f}", f"{np.std(val_losses):.4f}"])
        if train_ious:
            writer.writerow(['IoU', f"{np.mean(train_ious):.4f}", f"{np.std(train_ious):.4f}",
                           f"{np.mean(val_ious):.4f}", f"{np.std(val_ious):.4f}"])
        if train_accs:
            writer.writerow(['Accuracy', f"{np.mean(train_accs):.4f}", f"{np.std(train_accs):.4f}",
                           f"{np.mean(val_accs):.4f}", f"{np.std(val_accs):.4f}"])
        writer.writerow([])
        
        # Per-class metrics
        labels = ['WT', 'TC', 'ET', 'average']
        metric_names = ['dice', 'sensitivity', 'specificity', 'auc', 'precision', 'recall', 'f1']
        
        # Validation per-class metrics
        if val_detailed:
            val_values = {label: {m: [] for m in metric_names} for label in labels}
            for dm in val_detailed:
                for label in labels:
                    if label in dm:
                        for m in metric_names:
                            if m in dm[label]:
                                val_values[label][m].append(dm[label][m])
            
            writer.writerow(['Validation Per-Class Metrics (mean ± std)'])
            header = ['Class'] + [f"{m}_mean" for m in metric_names] + [f"{m}_std" for m in metric_names]
            writer.writerow(header)
            
            for label in labels:
                row = [label]
                for m in metric_names:
                    vals = val_values[label][m]
                    row.append(f"{np.mean(vals):.4f}" if vals else "N/A")
                for m in metric_names:
                    vals = val_values[label][m]
                    row.append(f"{np.std(vals):.4f}" if vals else "N/A")
                writer.writerow(row)
            
            writer.writerow([])
        
        # Training per-class metrics
        if train_detailed:
            train_values = {label: {m: [] for m in metric_names} for label in labels}
            for dm in train_detailed:
                for label in labels:
                    if label in dm:
                        for m in metric_names:
                            if m in dm[label]:
                                train_values[label][m].append(dm[label][m])
            
            writer.writerow(['Training Per-Class Metrics (mean ± std)'])
            header = ['Class'] + [f"{m}_mean" for m in metric_names] + [f"{m}_std" for m in metric_names]
            writer.writerow(header)
            
            for label in labels:
                row = [label]
                for m in metric_names:
                    vals = train_values[label][m]
                    row.append(f"{np.mean(vals):.4f}" if vals else "N/A")
                for m in metric_names:
                    vals = train_values[label][m]
                    row.append(f"{np.std(vals):.4f}" if vals else "N/A")
                writer.writerow(row)
            
            writer.writerow([])
        
        # Final epoch metrics
        if val_detailed:
            writer.writerow(['Final Epoch - Validation Metrics'])
            last_val = val_detailed[-1]
            writer.writerow(['Class'] + metric_names)
            for label in labels:
                if label in last_val:
                    row = [label] + [f"{last_val[label].get(m, 0):.4f}" for m in metric_names]
                    writer.writerow(row)
            writer.writerow([])
        
        if train_detailed:
            writer.writerow(['Final Epoch - Training Metrics'])
            last_train = train_detailed[-1]
            writer.writerow(['Class'] + metric_names)
            for label in labels:
                if label in last_train:
                    row = [label] + [f"{last_train[label].get(m, 0):.4f}" for m in metric_names]
                    writer.writerow(row)
    
    print(f" 📄  CSV summary saved to: {save_path}")


# =============================================================================
# TRAIN/VAL
# =============================================================================
def adjust_learning_rate(optimizer, epoch, max_epoch, init_lr, power=0.9):
    lr = round(init_lr * np.power(1 - epoch / max_epoch, power), 8)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def train_epoch(train_loader, model, criterion, optimizer, epoch):
    losses = AverageMeter()
    ious = AverageMeter()
    accs = AverageMeter()

    model.train()
    for i, (inp, tgt) in enumerate(train_loader):
        adjust_learning_rate(optimizer, epoch, args.end_epoch, args.lr)

        inp = inp.cuda(non_blocking=True)
        tgt = tgt.cuda(non_blocking=True)

        out = model(inp)
        loss = criterion(out, tgt)
        iou = iou_score(out, tgt)
        acc = calculate_accuracy(out, tgt)

        losses.update(loss.item(), inp.size(0))
        ious.update(iou, inp.size(0))
        accs.update(acc, inp.size(0))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if i % args.log_freq == 0:
            logging.info(f"Epoch {epoch} Iter {i} | loss {loss.item():.5f} | iou {iou:.5f} | acc {acc:.5f}")

    return OrderedDict([('loss', losses.avg), ('iou', ious.avg), ('accuracy', accs.avg)])


@torch.no_grad()
def validate_epoch(val_loader, model, criterion):
    losses = AverageMeter()
    ious = AverageMeter()
    accs = AverageMeter()

    model.eval()
    for inp, tgt in val_loader:
        inp = inp.cuda(non_blocking=True)
        tgt = tgt.cuda(non_blocking=True)

        out = model(inp)
        loss = criterion(out, tgt)
        iou = iou_score(out, tgt)
        acc = calculate_accuracy(out, tgt)

        losses.update(loss.item(), inp.size(0))
        ious.update(iou, inp.size(0))
        accs.update(acc, inp.size(0))

    return OrderedDict([('loss', losses.avg), ('iou', ious.avg), ('accuracy', accs.avg)])


# =============================================================================
# SINGLE-FOLD TRAINING RUN
# =============================================================================
def run_one_fold(train_img, train_mask, val_img, val_mask,
                 results_dir, checkpoint_dir, fold_tag="",
                 fold_idx=None, total_folds=None):
    """
    Runs one full training cycle (model init, training loop, checkpointing,
    plots, CSV, XAI) on the provided train/val split and returns results.

    fold_tag:    short string used for logging prefix (e.g. "[Fold 1/5] ").
    fold_idx:    1-based fold index (None for non-kfold runs).
    total_folds: total number of folds (None for non-kfold runs).

    All artifacts for the fold are written under `results_dir` and
    `checkpoint_dir`, which the caller must make fold-specific. Filenames
    are suffixed with `_fold{idx}` when `fold_idx` is provided so they
    remain identifiable if copied out of their directory.
    Returns: dict with best_iou, total_params, total_time, training_history.
    """
    # Filename suffix (and human-readable label) for this fold
    if fold_idx is not None:
        suffix = f"_fold{fold_idx}"
        fold_label = f"{fold_idx}/{total_folds}" if total_folds else str(fold_idx)
    else:
        suffix = ""
        fold_label = None
    # Re-seed before each fold so initial weights/aug are deterministic per fold
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # Model
    model = LGSegNet().cuda()
    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f"{fold_tag}LGSegNet params: {total_params:,}")

    # Reset and reattach intermediate hooks for this fold
    INTERMEDIATE_FEATURES.clear()
    for h in INTERMEDIATE_HOOKS:
        try:
            h.remove()
        except Exception:
            pass
    INTERMEDIATE_HOOKS.clear()
    hooked = attach_intermediate_hooks(model)
    if hooked:
        logging.info(f"{fold_tag}Intermediate hooks attached to {len(hooked)} modules.")

    # Datasets / Loaders
    train_dataset = Dataset(args, train_img, train_mask, aug=True)   # NOTE: your Dataset currently ignores aug for npy
    val_dataset = Dataset(args, val_img, val_mask, aug=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    logging.info(f"{fold_tag}Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

    # Optimizer & Loss
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, amsgrad=args.amsgrad)
    criterion = UnifiedBoundaryFocalDiceLoss().cuda()

    # Training state
    best_iou = 0.0
    early_stop_counter = 0

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    training_history = {
        'train_losses': [], 'val_losses': [],
        'train_ious': [], 'val_ious': [],
        'train_accuracies': [], 'val_accuracies': [],
        'train_detailed_metrics': [], 'val_detailed_metrics': []
    }

    start_time = time.time()

    for epoch in range(args.start_epoch, args.end_epoch):
        train_log = train_epoch(train_loader, model, criterion, optimizer, epoch)
        val_log = validate_epoch(val_loader, model, criterion)

        logging.info(f"{fold_tag}[Epoch {epoch}] Train: loss={train_log['loss']:.4f} iou={train_log['iou']:.4f} acc={train_log['accuracy']:.4f}")
        logging.info(f"{fold_tag}[Epoch {epoch}] Val  : loss={val_log['loss']:.4f} iou={val_log['iou']:.4f} acc={val_log['accuracy']:.4f}")

        training_history['train_losses'].append(train_log['loss'])
        training_history['val_losses'].append(val_log['loss'])
        training_history['train_ious'].append(train_log['iou'])
        training_history['val_ious'].append(val_log['iou'])
        training_history['train_accuracies'].append(train_log['accuracy'])
        training_history['val_accuracies'].append(val_log['accuracy'])

        # Detailed metrics & intermediate summaries
        if epoch % args.eval_freq == 0 or epoch == 0:
            try:
                # Training detailed metrics
                train_sample_input, train_sample_target = next(iter(train_loader))
                train_sample_input = train_sample_input.cuda(non_blocking=True)
                train_sample_target = train_sample_target.cuda(non_blocking=True)
                with torch.no_grad():
                    train_sample_output = model(train_sample_input)
                train_dm = calculate_comprehensive_metrics(train_sample_output, train_sample_target, threshold=args.xai_threshold)
                train_dm['epoch'] = epoch
                training_history['train_detailed_metrics'].append(train_dm)
                
                # Validation detailed metrics
                val_sample_input, val_sample_target = next(iter(val_loader))
                val_sample_input = val_sample_input.cuda(non_blocking=True)
                val_sample_target = val_sample_target.cuda(non_blocking=True)
                with torch.no_grad():
                    val_sample_output = model(val_sample_input)
                val_dm = calculate_comprehensive_metrics(val_sample_output, val_sample_target, threshold=args.xai_threshold)
                val_dm['epoch'] = epoch
                training_history['val_detailed_metrics'].append(val_dm)

                # Log metrics
                logging.info("--- Training Metrics ---")
                for label, met in train_dm.items():
                    if label not in ['epoch', 'average']:
                        logging.info(f"Train {label}: Dice={met['dice']:.3f}, Sens={met['sensitivity']:.3f}, AUC={met['auc']:.3f}")
                
                logging.info("--- Validation Metrics ---")
                for label, met in val_dm.items():
                    if label not in ['epoch', 'average']:
                        logging.info(f"Val {label}: Dice={met['dice']:.3f}, Sens={met['sensitivity']:.3f}, AUC={met['auc']:.3f}")
                
                train_avg = train_dm['average']
                val_avg = val_dm['average']
                logging.info(f"Train AVG: Dice={train_avg['dice']:.3f}, Sens={train_avg['sensitivity']:.3f}, AUC={train_avg['auc']:.3f}")
                logging.info(f"Val AVG: Dice={val_avg['dice']:.3f}, Sens={val_avg['sensitivity']:.3f}, AUC={val_avg['auc']:.3f}")

                log_intermediate_summaries()
                INTERMEDIATE_FEATURES.clear()

                # XAI Grad-CAM every N epochs
                if (epoch % args.xai_every == 0) or (epoch == 0):
                    save_gradcam_batch(
                        model, val_loader, epoch,
                        save_dir=os.path.join(results_dir, 'xai_gradcam'),
                        num_samples=args.xai_num_samples,
                        cam_thr=args.xai_threshold
                    )

            except Exception as e:
                logging.warning(f"Detailed metrics/XAI failed: {e}")

        # Save best
        if val_log['iou'] > best_iou:
            best_iou = val_log['iou']
            early_stop_counter = 0
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_iou': best_iou,
                'training_history': training_history,
                'args': vars(args),
            }, os.path.join(checkpoint_dir, 'best_model.pth'))
            logging.info(f"{fold_tag}*** New best model saved! IoU={best_iou:.4f} ***")
        else:
            early_stop_counter += 1

        # Periodic checkpoints
        if epoch % args.save_freq == 0 and epoch > 0:
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_iou': best_iou,
                'training_history': training_history,
                'args': vars(args),
            }, os.path.join(checkpoint_dir, f'model_epoch_{epoch}.pth'))

        if early_stop_counter >= args.early_stop:
            logging.info(f"{fold_tag}Early stopping at epoch {epoch}. Best IoU={best_iou:.4f}")
            break

    total_time = time.time() - start_time
    logging.info(f"{fold_tag}Training finished. Best IoU={best_iou:.4f}. Time={total_time/3600:.2f}h")

    # Per-fold filenames: fold1.csv / fold2.csv / ... (or results.csv for non-kfold)
    if fold_idx is not None:
        main_csv_name    = f'fold{fold_idx}.csv'
        history_csv_name = f'fold{fold_idx}_epoch_history.csv'
    else:
        main_csv_name    = 'results.csv'
        history_csv_name = 'epoch_history.csv'

    csv_file     = os.path.join(results_dir, main_csv_name)
    history_path = os.path.join(results_dir, history_csv_name)
    plots_dir    = os.path.join(results_dir, 'plots')
    xai_dir      = os.path.join(results_dir, 'xai_gradcam')

    # Main fold results CSV (the "complete table")
    write_fold_results_table_csv(
        training_history,
        save_path=csv_file,
        fold_label=fold_label,
        best_iou=best_iou,
        total_params=total_params,
        total_time=total_time,
        num_train=len(train_img),
        num_val=len(val_img),
    )

    # Epoch-by-epoch history (replaces the JSON history file)
    write_epoch_history_csv(training_history, save_path=history_path)

    # Plots
    create_comprehensive_plots(training_history, plots_dir)

    # Console table (printed for visibility, same numbers as the CSV)
    format_training_results_table(training_history, best_iou, total_params, total_time)

    # Final XAI visualization (use fold-tagged epoch label so PNG filename is unique)
    final_tag = f"final{suffix}" if suffix else "final"
    save_gradcam_batch(
        model, val_loader, final_tag,
        save_dir=xai_dir,
        num_samples=args.xai_num_samples,
        cam_thr=args.xai_threshold
    )

    logging.info("=" * 70)
    logging.info(f"{fold_tag}TRAINING COMPLETED")
    logging.info(f"{fold_tag}Best validation IoU: {best_iou:.4f}")
    logging.info(f"{fold_tag}Total parameters: {total_params:,}")
    logging.info(f"{fold_tag}Results dir       : {results_dir}")
    logging.info(f"{fold_tag}  - Results CSV   : {csv_file}")
    logging.info(f"{fold_tag}  - Epoch history : {history_path}")
    logging.info(f"{fold_tag}  - Plots         : {plots_dir}")
    logging.info(f"{fold_tag}  - XAI           : {xai_dir}")
    logging.info(f"{fold_tag}Checkpoints       : {checkpoint_dir}")
    logging.info("=" * 70)

    # Free GPU memory before next fold
    del model, optimizer, criterion, train_loader, val_loader, train_dataset, val_dataset
    torch.cuda.empty_cache()

    return {
        'fold_idx': fold_idx,
        'fold_label': fold_label,
        'results_dir': results_dir,
        'checkpoint_dir': checkpoint_dir,
        'csv_path': csv_file,
        'history_path': history_path,
        'plots_dir': plots_dir,
        'xai_dir': xai_dir,
        'best_iou': float(best_iou),
        'total_params': int(total_params),
        'total_time': float(total_time),
        'training_history': training_history,
        'final_train_iou': float(training_history['train_ious'][-1]) if training_history['train_ious'] else 0.0,
        'final_val_iou':   float(training_history['val_ious'][-1])   if training_history['val_ious']   else 0.0,
        'final_train_loss': float(training_history['train_losses'][-1]) if training_history['train_losses'] else 0.0,
        'final_val_loss':   float(training_history['val_losses'][-1])   if training_history['val_losses']   else 0.0,
        'final_train_acc':  float(training_history['train_accuracies'][-1]) if training_history['train_accuracies'] else 0.0,
        'final_val_acc':    float(training_history['val_accuracies'][-1])   if training_history['val_accuracies']   else 0.0,
    }


# =============================================================================
# CROSS-FOLD AGGREGATION
# =============================================================================
def aggregate_kfold_results(fold_results, save_dir):
    """Compute mean ± std across folds and save CSV summary (no JSON)."""
    os.makedirs(save_dir, exist_ok=True)

    def _ms(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return 0.0, 0.0
        return float(np.mean(vals)), float(np.std(vals))

    summary = {'num_folds': len(fold_results), 'per_fold': []}
    for i, r in enumerate(fold_results):
        summary['per_fold'].append({
            'fold': i + 1,
            'best_iou': r['best_iou'],
            'final_val_iou': r['final_val_iou'],
            'final_val_loss': r['final_val_loss'],
            'final_val_acc': r['final_val_acc'],
            'final_train_iou': r['final_train_iou'],
            'final_train_loss': r['final_train_loss'],
            'final_train_acc': r['final_train_acc'],
            'total_time_hours': r['total_time'] / 3600.0,
        })

    metric_keys = [
        'best_iou', 'final_val_iou', 'final_val_loss', 'final_val_acc',
        'final_train_iou', 'final_train_loss', 'final_train_acc',
    ]
    summary['aggregate'] = {}
    for k in metric_keys:
        m, s = _ms([r[k] for r in fold_results])
        summary['aggregate'][k] = {'mean': m, 'std': s}

    # Per-class final-epoch validation metrics across folds
    class_labels = ['WT', 'TC', 'ET', 'average']
    metric_names = ['dice', 'sensitivity', 'specificity', 'auc', 'precision', 'recall', 'f1']
    per_class = {lbl: {m: [] for m in metric_names} for lbl in class_labels}
    for r in fold_results:
        val_detailed = r['training_history'].get('val_detailed_metrics', [])
        if not val_detailed:
            continue
        last = val_detailed[-1]
        for lbl in class_labels:
            if lbl in last:
                for m in metric_names:
                    if m in last[lbl]:
                        per_class[lbl][m].append(last[lbl][m])

    summary['aggregate_per_class_val_final'] = {
        lbl: {m: {'mean': _ms(per_class[lbl][m])[0], 'std': _ms(per_class[lbl][m])[1]}
              for m in metric_names}
        for lbl in class_labels
    }

    # Save CSV (kfold aggregate)
    csv_path = os.path.join(save_dir, 'kfold_summary.csv')
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['=== K-FOLD CROSS VALIDATION SUMMARY ==='])
        writer.writerow(['Number of folds', summary['num_folds']])
        writer.writerow([])

        writer.writerow(['Per-Fold Results'])
        writer.writerow(['Fold', 'Best Val IoU', 'Final Val IoU', 'Final Val Loss',
                         'Final Val Acc', 'Final Train IoU', 'Final Train Loss',
                         'Final Train Acc', 'Time (h)'])
        for pf in summary['per_fold']:
            writer.writerow([
                pf['fold'], f"{pf['best_iou']:.4f}", f"{pf['final_val_iou']:.4f}",
                f"{pf['final_val_loss']:.4f}", f"{pf['final_val_acc']:.4f}",
                f"{pf['final_train_iou']:.4f}", f"{pf['final_train_loss']:.4f}",
                f"{pf['final_train_acc']:.4f}", f"{pf['total_time_hours']:.2f}",
            ])
        writer.writerow([])

        writer.writerow(['Aggregate (mean ± std)'])
        writer.writerow(['Metric', 'Mean', 'Std'])
        for k in metric_keys:
            agg = summary['aggregate'][k]
            writer.writerow([k, f"{agg['mean']:.4f}", f"{agg['std']:.4f}"])
        writer.writerow([])

        writer.writerow(['Validation Per-Class Final-Epoch Metrics (mean ± std across folds)'])
        writer.writerow(['Class'] + [f"{m}_mean" for m in metric_names] + [f"{m}_std" for m in metric_names])
        for lbl in class_labels:
            row = [lbl]
            row += [f"{summary['aggregate_per_class_val_final'][lbl][m]['mean']:.4f}" for m in metric_names]
            row += [f"{summary['aggregate_per_class_val_final'][lbl][m]['std']:.4f}" for m in metric_names]
            writer.writerow(row)

    # Console table
    print("\n" + "=" * 90)
    print(f"K-FOLD CROSS VALIDATION SUMMARY  (k={summary['num_folds']})")
    print("=" * 90)
    print(f"{'Fold':<6}{'Best ValIoU':<14}{'Final ValIoU':<15}{'Final ValLoss':<16}{'Time(h)':<10}")
    print("-" * 90)
    for pf in summary['per_fold']:
        print(f"{pf['fold']:<6}{pf['best_iou']:<14.4f}{pf['final_val_iou']:<15.4f}"
              f"{pf['final_val_loss']:<16.4f}{pf['total_time_hours']:<10.2f}")
    print("-" * 90)
    bm, bs = summary['aggregate']['best_iou']['mean'], summary['aggregate']['best_iou']['std']
    fm, fs = summary['aggregate']['final_val_iou']['mean'], summary['aggregate']['final_val_iou']['std']
    print(f"Best Val IoU  : {bm:.4f} ± {bs:.4f}")
    print(f"Final Val IoU : {fm:.4f} ± {fs:.4f}")
    print("=" * 90)
    print(f"K-Fold summary saved to: {csv_path}")

    return summary


# =============================================================================
# MAIN
# =============================================================================
def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    log_dir = os.path.join('log', args.experiment + args.date)
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'train.log')),
            logging.StreamHandler()
        ]
    )

    logging.info("=" * 70)
    logging.info(" PERF-LITE TRAINING (with corrected XAI) ")
    logging.info("=" * 70)
    logging.info(f"ROI: {args.roi_height}x{args.roi_width}")
    logging.info(f"Saved channel order in npy: {MODALITY_ORDER}")
    if args.use_kfold:
        logging.info(f"K-Fold cross validation ENABLED (k={args.kfold})")
    else:
        logging.info("K-Fold cross validation DISABLED (single train/val split)")
    logging.info("=" * 70)

    # Data discovery (shared across folds)
    img_paths = sorted(glob(os.path.join(args.img_paths_root, '*.npy')))
    mask_paths = sorted(glob(os.path.join(args.mask_paths_root, '*.npy')))
    if len(img_paths) == 0 or len(mask_paths) == 0:
        raise RuntimeError(f"No .npy files found in {args.img_paths_root} or {args.mask_paths_root}")
    if len(img_paths) != len(mask_paths):
        raise RuntimeError(f"Image/mask count mismatch: {len(img_paths)} vs {len(mask_paths)}")
    logging.info(f"Discovered {len(img_paths)} samples.")

    base_results_dir = os.path.join('results_LGSegNet-fold', args.experiment + args.date)
    base_checkpoint_dir = os.path.join('checkpoint_LGSegNet-fold', args.experiment + args.date)
    os.makedirs(base_results_dir, exist_ok=True)
    os.makedirs(base_checkpoint_dir, exist_ok=True)

    if not args.use_kfold:
        # Single train/val split (original behavior)
        train_img, val_img, train_mask, val_mask = train_test_split(
            img_paths, mask_paths, test_size=0.2, random_state=args.seed
        )
        run_one_fold(
            train_img, train_mask, val_img, val_mask,
            results_dir=base_results_dir,
            checkpoint_dir=base_checkpoint_dir,
            fold_tag="",
        )
        return

    # K-Fold cross validation
    kf = KFold(n_splits=args.kfold, shuffle=True, random_state=args.seed)
    img_paths_arr = np.array(img_paths)
    mask_paths_arr = np.array(mask_paths)

    fold_results = []
    overall_start = time.time()
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(img_paths_arr), start=1):
        fold_tag = f"[Fold {fold_idx}/{args.kfold}] "
        logging.info("#" * 70)
        logging.info(f"{fold_tag}Starting fold (train={len(train_idx)}, val={len(val_idx)})")
        logging.info("#" * 70)

        train_img = img_paths_arr[train_idx].tolist()
        train_mask = mask_paths_arr[train_idx].tolist()
        val_img = img_paths_arr[val_idx].tolist()
        val_mask = mask_paths_arr[val_idx].tolist()

        fold_results_dir = os.path.join(base_results_dir, f'fold_{fold_idx}')
        fold_checkpoint_dir = os.path.join(base_checkpoint_dir, f'fold_{fold_idx}')
        os.makedirs(fold_results_dir, exist_ok=True)
        os.makedirs(fold_checkpoint_dir, exist_ok=True)

        # Persist exact split for this fold as CSV (reproducibility)
        split_csv = os.path.join(fold_results_dir, f'fold{fold_idx}_split.csv')
        with open(split_csv, 'w', newline='') as sf:
            sw = csv.writer(sf)
            sw.writerow(['split', 'image_path', 'mask_path'])
            for ip, mp in zip(train_img, train_mask):
                sw.writerow(['train', ip, mp])
            for ip, mp in zip(val_img, val_mask):
                sw.writerow(['val', ip, mp])

        result = run_one_fold(
            train_img, train_mask, val_img, val_mask,
            results_dir=fold_results_dir,
            checkpoint_dir=fold_checkpoint_dir,
            fold_tag=fold_tag,
            fold_idx=fold_idx,
            total_folds=args.kfold,
        )
        fold_results.append(result)

    total_kfold_time = time.time() - overall_start
    logging.info(f"All {args.kfold} folds finished in {total_kfold_time/3600:.2f}h")

    # Top-level index of per-fold artifacts (easy navigation across folders)
    index_path = os.path.join(base_results_dir, 'kfold_index.csv')
    with open(index_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['fold', 'best_iou', 'final_val_iou', 'time_hours',
                    'results_dir', 'csv_path', 'history_path',
                    'plots_dir', 'xai_dir', 'checkpoint_dir'])
        for r in fold_results:
            w.writerow([
                r['fold_label'], f"{r['best_iou']:.4f}", f"{r['final_val_iou']:.4f}",
                f"{r['total_time']/3600:.2f}",
                r['results_dir'], r['csv_path'], r['history_path'],
                r['plots_dir'], r['xai_dir'], r['checkpoint_dir'],
            ])
    logging.info(f"Per-fold index written to: {index_path}")

    aggregate_kfold_results(fold_results, save_dir=base_results_dir)


if __name__ == '__main__':
    main()
