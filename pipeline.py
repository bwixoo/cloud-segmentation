"""
pipeline.py — Data loading pipeline for the 38-Cloud dataset.
 
Provides DataConfig, Cloud38Dataset, and build_pipeline for
training and validation data loading.
"""
 
import os
import glob
import random
from dataclasses import dataclass
from typing import Tuple, Optional
 
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import tifffile as tiff
 
 
# ── Config ────────────────────────────────────────────────────────────────────
 
@dataclass
class DataConfig:
    """Configuration for the data pipeline.
 
    Args:
        root:              Path to the dataset root directory.
        batch_size:        Number of samples per batch.
        num_workers:       Number of DataLoader worker processes.
        val_ratio:         Fraction of training data used for validation.
        seed:              Random seed for reproducibility.
        out_hw:            Output spatial size (height, width) after resizing.
        max_bit:           Max pixel value for normalization (16-bit = 65535).
        pin_memory:        Whether to pin DataLoader memory (faster GPU transfer).
        corrected_gt_dir:  Optional path to corrected ground truth masks directory.
    """
    root:             str
    batch_size:       int              = 1
    num_workers:      int              = 0
    val_ratio:        float            = 0.2
    seed:             int              = 42
    out_hw:           Tuple[int, int]  = (192, 192)
    max_bit:          float            = 65535.0
    pin_memory:       bool             = False
    corrected_gt_dir: Optional[str]    = None
 
 
# ── Utilities ─────────────────────────────────────────────────────────────────
 
def seed_everything(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
 
 
def read_tif(path: str) -> np.ndarray:
    """Read a GeoTIFF file and return it as a NumPy array."""
    return tiff.imread(path)
 
 
def resize_hw(
    x: np.ndarray,
    size: Tuple[int, int],
    mode: str = 'bilinear'
) -> np.ndarray:
    """Resize a 2D array to the given spatial size using interpolation.
 
    Args:
        x:    Input 2D array of shape (H, W).
        size: Target size as (H, W).
        mode: Interpolation mode — 'bilinear' for images, 'nearest' for masks.
 
    Returns:
        Resized array of shape (H, W).
    """
    # Add batch and channel dims for F.interpolate, then remove them
    x = torch.from_numpy(x).unsqueeze(0).unsqueeze(0).float()
    if mode == 'nearest':
        x = F.interpolate(x, size=size, mode='nearest')
    else:
        x = F.interpolate(x, size=size, mode='bilinear', align_corners=False)
    return x.squeeze(0).squeeze(0).numpy()
 
 
def augment(
    img: torch.Tensor,
    mask: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply random spatial augmentations consistently to image and mask.
 
    Augmentations (each applied with 50% probability):
        - Horizontal flip
        - Vertical flip
        - Random 90° rotation (90, 180, or 270 degrees)
 
    Args:
        img:  Image tensor of shape (C, H, W).
        mask: Mask tensor of shape (1, H, W).
 
    Returns:
        Augmented (img, mask) tensors.
    """
    if random.random() > 0.5:
        img  = torch.flip(img,  dims=[2])
        mask = torch.flip(mask, dims=[2])
 
    if random.random() > 0.5:
        img  = torch.flip(img,  dims=[1])
        mask = torch.flip(mask, dims=[1])
 
    if random.random() > 0.5:
        k    = random.choice([1, 2, 3])
        img  = torch.rot90(img,  k, dims=[1, 2])
        mask = torch.rot90(mask, k, dims=[1, 2])
 
    return img, mask
 
 
# ── Dataset ───────────────────────────────────────────────────────────────────
 
class Cloud38Dataset(Dataset):
    """PyTorch Dataset for the 38-Cloud cloud segmentation dataset.
 
    Loads 4-band satellite images (R, G, B, NIR) and binary cloud masks.
    Supports both training (with masks) and test (without masks) splits.
 
    Args:
        root:              Path to the dataset root directory.
        split:             'Training' or 'Test'.
        out_hw:            Output spatial size (H, W) after resizing.
        max_bit:           Max pixel value for normalization.
        augment_data:      Whether to apply random augmentations.
        corrected_gt_dir:  Optional path to corrected ground truth masks.
    """
 
    def __init__(
        self,
        root: str,
        split: str,
        out_hw: Tuple[int, int] = (192, 192),
        max_bit: float = 65535.0,
        augment_data: bool = False,
        corrected_gt_dir: Optional[str] = None
    ) -> None:
        self.root             = root
        self.split            = split
        self.out_hw           = out_hw
        self.max_bit          = max_bit
        self.augment_data     = augment_data
        self.corrected_gt_dir = corrected_gt_dir
 
        # Set paths based on split
        if split.lower() == 'training':
            self.base     = os.path.join(root, '38-Cloud_training')
            self.csv_path = os.path.join(root, 'training_patches_38-cloud_nonempty.csv')
        else:
            self.base     = os.path.join(root, '38-Cloud_test')
            self.csv_path = None
 
        if not os.path.isdir(self.base):
            raise FileNotFoundError('Folder not found: ' + self.base)
 
        # Load patch names from CSV if available, else scan directory
        if self.csv_path and os.path.exists(self.csv_path):
            df         = pd.read_csv(self.csv_path)
            self.names = df['name'].astype(str).tolist()
        else:
            red_files  = glob.glob(os.path.join(self.base, '**/red_*.TIF'), recursive=True)
            self.names = [os.path.basename(f)[4:-4] for f in red_files]
 
        # Locate directories for each spectral band
        self.band_dirs = {}
        for band in ['red', 'green', 'blue', 'nir']:
            self.band_dirs[band] = self._find_band_dir(band)
 
        # Ground truth directory only needed for training split
        self.gt_dir = self._find_band_dir('gt') if split.lower() == 'training' else None
 
    def _find_band_dir(self, band: str) -> str:
        """Locate the directory containing files for a given spectral band.
 
        Args:
            band: Band name prefix (e.g. 'red', 'green', 'nir', 'gt').
 
        Returns:
            Path to the directory containing matching .TIF files.
 
        Raises:
            FileNotFoundError: If no matching files are found.
        """
        for root, dirs, files in os.walk(self.base):
            for f in files:
                if f.startswith(band + '_') and f.endswith('.TIF'):
                    return root
        raise FileNotFoundError('Could not find files for band: ' + band)
 
    def __len__(self) -> int:
        return len(self.names)
 
    def __getitem__(self, idx: int) -> dict:
        """Load and return a single sample.
 
        Args:
            idx: Index of the sample.
 
        Returns:
            Dictionary with:
                - 'image': Float tensor of shape (4, H, W), normalized to [0, 1].
                - 'mask':  Float tensor of shape (1, H, W) with values in {0, 1}
                           (only for training split).
                - 'id':    Patch name string.
        """
        name = self.names[idx]
 
        # Load all 4 spectral bands
        r = read_tif(os.path.join(self.band_dirs['red'],   'red_'   + name + '.TIF'))
        g = read_tif(os.path.join(self.band_dirs['green'], 'green_' + name + '.TIF'))
        b = read_tif(os.path.join(self.band_dirs['blue'],  'blue_'  + name + '.TIF'))
        n = read_tif(os.path.join(self.band_dirs['nir'],   'nir_'   + name + '.TIF'))
 
        # Resize each band to target spatial size
        r = resize_hw(r, self.out_hw)
        g = resize_hw(g, self.out_hw)
        b = resize_hw(b, self.out_hw)
        n = resize_hw(n, self.out_hw)
 
        # Stack bands into (4, H, W) and normalize to [0, 1]
        img = np.stack([r, g, b, n], axis=-1)
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        img = img / self.max_bit
 
        sample = {'image': img, 'id': name}
 
        if self.split.lower() == 'training':
            # Use corrected ground truth if available, otherwise use original
            if self.corrected_gt_dir and os.path.exists(
                os.path.join(self.corrected_gt_dir, 'gt_' + name + '.TIF')
            ):
                gt_path = os.path.join(self.corrected_gt_dir, 'gt_' + name + '.TIF')
            else:
                gt_path = os.path.join(self.gt_dir, 'gt_' + name + '.TIF')
 
            # Load mask, resize with nearest-neighbor (preserves binary values)
            m = read_tif(gt_path)
            m = resize_hw(m, self.out_hw, mode='nearest')
            m = torch.from_numpy(m).float() / 255.0  # Normalize {0, 255} → {0, 1}
            m = m.unsqueeze(0)                        # Add channel dim → (1, H, W)
 
            if self.augment_data:
                img, m = augment(img, m)
                sample['image'] = img
 
            sample['mask'] = m
 
        return sample
 
 
# ── Pipeline Builder ──────────────────────────────────────────────────────────
 
def build_pipeline(cfg: DataConfig):
    """Build train and validation DataLoaders from a DataConfig.
 
    Splits the training set into train/val subsets based on cfg.val_ratio.
    Training subset has augmentation enabled; validation does not.
 
    Args:
        cfg: DataConfig instance with all pipeline settings.
 
    Returns:
        Tuple of (train_loader, val_loader, None).
        None is returned as the third element for API consistency.
    """
    seed_everything(cfg.seed)
 
    # Create two dataset instances — same data, different augmentation settings
    train_ds = Cloud38Dataset(cfg.root, 'Training', cfg.out_hw, cfg.max_bit,
                              augment_data=True,  corrected_gt_dir=cfg.corrected_gt_dir)
    val_ds   = Cloud38Dataset(cfg.root, 'Training', cfg.out_hw, cfg.max_bit,
                              augment_data=False, corrected_gt_dir=cfg.corrected_gt_dir)
 
    # Shuffle and split indices into train / val
    n       = len(train_ds)
    indices = list(range(n))
    random.shuffle(indices)
 
    val_start = int(n * (1 - cfg.val_ratio))
    train_idx = indices[:val_start]
    val_idx   = indices[val_start:]
 
    train_subset = torch.utils.data.Subset(train_ds, train_idx)
    val_subset   = torch.utils.data.Subset(val_ds,   val_idx)
 
    train_loader = DataLoader(
        train_subset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory
    )
 
    return train_loader, val_loader, None