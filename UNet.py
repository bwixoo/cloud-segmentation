"""
UNet.py — Main training script for UNet cloud segmentation (local / VS Code).
 
Trains a UNet model on the 38-Cloud dataset using Soft Jaccard Loss.
Logs metrics and checkpoints to Comet ML.
"""
 
from comet_ml import Experiment
 
import sys
import os
import torch
import torch.nn as nn
from torch.utils.data import SubsetRandomSampler, DataLoader
from tqdm import tqdm
 
# Path to the project root so src.pipeline can be imported
sys.path.append('/Users/ajym/Desktop/work-repos/test-repo/cloudseg-data')
from src.pipeline import DataConfig, build_pipeline
 
 
# ── Device ────────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')
 
 
# ── Model Architecture ────────────────────────────────────────────────────────
 
class EncoderBlock(nn.Module):
    """A single encoder block: two conv layers followed by max pooling.
 
    Args:
        in_ch (int): Number of input channels.
        out_ch (int): Number of output channels.
    """
 
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.pool = nn.MaxPool2d(2)
 
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.
 
        Returns:
            out:  Downsampled feature map passed to next encoder block.
            skip: Feature map before pooling, used as skip connection in decoder.
        """
        skip = self.conv(x)
        out  = self.pool(skip)
        return out, skip
 
 
class DecoderBlock(nn.Module):
    """A single decoder block: upsample + skip connection + two conv layers.
 
    Args:
        in_ch (int): Number of input channels (from previous layer).
        out_ch (int): Number of output channels.
    """
 
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        # Upsample spatial dims by 2x
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        # After concatenating skip connection, channels double -> in_ch total
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU()
        )
 
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Forward pass with skip connection concatenation."""
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)
 
 
class UNet(nn.Module):
    """UNet segmentation model with 3 encoder blocks and a bottleneck.
 
    Architecture:
        Encoder:     4 → 32 → 64 → 128 channels
        Bottleneck:  128 → 256 channels
        Decoder:     256 → 128 → 64 → 32 channels
        Output:      32 → 1 channel (binary logit map)
 
    Input:  4-channel satellite image (R, G, B, NIR).
    Output: Single-channel logit map for binary cloud segmentation.
    """
 
    def __init__(self) -> None:
        super().__init__()
 
        # Encoder
        self.enc1 = EncoderBlock(4, 32)
        self.enc2 = EncoderBlock(32, 64)
        self.enc3 = EncoderBlock(64, 128)
 
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU()
        )
 
        # Decoder
        self.dec3 = DecoderBlock(256, 128)
        self.dec2 = DecoderBlock(128, 64)
        self.dec1 = DecoderBlock(64, 32)
 
        # Final 1x1 conv to produce binary logit map
        self.final = nn.Conv2d(32, 1, kernel_size=1)
 
        self._init_weights()
 
    def _init_weights(self) -> None:
        """Initialize conv weights with Kaiming Normal, biases with zeros."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through encoder, bottleneck, and decoder.
 
        Args:
            x: Input tensor of shape (B, 4, H, W).
 
        Returns:
            Logit map of shape (B, 1, H, W).
        """
        # Encoder path
        x, skip1 = self.enc1(x)
        x, skip2 = self.enc2(x)
        x, skip3 = self.enc3(x)
 
        # Bottleneck
        x = self.bottleneck(x)
 
        # Decoder path with skip connections
        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)
 
        return self.final(x)
 
 
class SoftJaccardLoss(nn.Module):
    """Soft Jaccard (IoU) loss for binary segmentation.
 
    Computes a differentiable approximation of the Jaccard index
    by using sigmoid probabilities instead of hard predictions.
 
    Loss = 1 - (intersection + eps) / (union + eps)
 
    Args:
        epsilon (float): Small constant for numerical stability. Default: 1e-7.
    """
 
    def __init__(self, epsilon: float = 1e-7) -> None:
        super().__init__()
        self.epsilon = epsilon
 
    def forward(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute Soft Jaccard Loss.
 
        Args:
            outputs: Raw logits from the model, shape (B, 1, H, W).
            targets: Binary ground truth masks, shape (B, 1, H, W).
 
        Returns:
            Scalar loss value.
        """
        probs        = torch.sigmoid(outputs)
        intersection = torch.sum(probs * targets)
        union        = torch.sum(probs) + torch.sum(targets) - intersection
        return 1 - (intersection + self.epsilon) / (union + self.epsilon)
 
 
# ── Comet ML ──────────────────────────────────────────────────────────────────
experiment = Experiment(
    api_key="p1nYvIUSESUU6QpofyQaS2m1Q",
    project_name="cloud-segmentation",
    workspace="mukhtarova-ayim",
)
 
# ── Hyperparameters ───────────────────────────────────────────────────────────
EPOCHS       = 200
BATCH_SIZE   = 8
LR           = 1e-4
SUBSET       = 0.2   # Fraction of training data to use per epoch
ES_PATIENCE  = 15    # Early stopping patience (epochs without improvement)
ES_MIN_DELTA = 1e-4  # Minimum improvement threshold for early stopping
CKPT_DIR     = '/Users/ajym/Desktop/work-repos/test-repo/cloudseg-data/checkpoints'
 
experiment.log_parameters({
    'epochs':      EPOCHS,
    'batch_size':  BATCH_SIZE,
    'lr':          LR,
    'subset':      SUBSET,
    'es_patience': ES_PATIENCE,
    'model':       'UNet-3enc',
    'loss':        'SoftJaccard',
    'init':        'kaiming_normal',
})
 
os.makedirs(CKPT_DIR, exist_ok=True)
 
 
# ── Data ──────────────────────────────────────────────────────────────────────
cfg = DataConfig(
    root='/Users/ajym/Desktop/lol/38_cloud',
    batch_size=BATCH_SIZE,
    seed=42,
)
train_loader, val_loader, _ = build_pipeline(cfg)
 
# Use a random subset of training data each run
train_size   = int(SUBSET * len(train_loader.dataset))
indices      = torch.randperm(len(train_loader.dataset))[:train_size]
sampler      = SubsetRandomSampler(indices)
train_loader = DataLoader(
    train_loader.dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler
)
 
 
# ── Model, Loss, Optimizer ────────────────────────────────────────────────────
model     = UNet().to(device)
criterion = SoftJaccardLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
 
 
# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_metrics(
    loader: DataLoader,
    model: nn.Module,
    device: torch.device
) -> dict[str, float]:
    """Compute binary segmentation metrics over a dataset.
 
    Args:
        loader: DataLoader yielding dicts with 'image' and 'mask' keys.
        model:  Trained segmentation model.
        device: Device to run inference on.
 
    Returns:
        Dictionary with jaccard, precision, recall, accuracy.
    """
    tp = tn = fp = fn = 0
    model.eval()
 
    with torch.no_grad():
        for batch in tqdm(loader, desc='  metrics'):
            images = batch['image'].float().to(device)
            masks  = batch['mask'].float().to(device)
 
            # Threshold sigmoid output at 0.5 to get binary predictions
            preds = (torch.sigmoid(model(images)) > 0.5).float()
 
            tp += ((preds == 1) & (masks == 1)).sum().item()
            tn += ((preds == 0) & (masks == 0)).sum().item()
            fp += ((preds == 1) & (masks == 0)).sum().item()
            fn += ((preds == 0) & (masks == 1)).sum().item()
 
    eps = 1e-7  # Avoid division by zero
    return {
        'jaccard':   tp / (tp + fp + fn + eps),
        'precision': tp / (tp + fp + eps),
        'recall':    tp / (tp + fn + eps),
        'accuracy':  (tp + tn) / (tp + tn + fp + fn + eps),
    }
 
 
# ── Training Loop ─────────────────────────────────────────────────────────────
best_val_loss    = float('inf')
best_val_jaccard = 0.0
es_counter       = 0  # Counts epochs without sufficient improvement
 
for epoch in range(EPOCHS):
 
    # ── Train ─────────────────────────────────────────────────────────────────
    model.train()
    epoch_loss = 0.0
 
    for batch in tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS} train'):
        images = batch['image'].float().to(device)
        masks  = batch['mask'].float().to(device)
 
        optimizer.zero_grad()
        loss = criterion(model(images), masks)
        loss.backward()
        optimizer.step()
 
        epoch_loss += loss.item()
 
    avg_train = epoch_loss / len(train_loader)
 
    # ── Validate ──────────────────────────────────────────────────────────────
    model.eval()
    val_loss = 0.0
 
    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f'Epoch {epoch+1}/{EPOCHS} val'):
            images = batch['image'].float().to(device)
            masks  = batch['mask'].float().to(device)
            val_loss += criterion(model(images), masks).item()
 
    avg_val     = val_loss / len(val_loader)
    val_metrics = compute_metrics(val_loader, model, device)
 
    # ── Logging ───────────────────────────────────────────────────────────────
    print(f'Epoch {epoch+1}: train={avg_train:.4f}  val={avg_val:.4f}')
    print(f'  Jaccard (IoU): {val_metrics["jaccard"]:.4f}')
    print(f'  Precision:     {val_metrics["precision"]:.4f}')
    print(f'  Recall:        {val_metrics["recall"]:.4f}')
    print(f'  Accuracy:      {val_metrics["accuracy"]:.4f}')
 
    experiment.log_metrics({
        'train_loss':    avg_train,
        'val_loss':      avg_val,
        'val_jaccard':   val_metrics['jaccard'],
        'val_precision': val_metrics['precision'],
        'val_recall':    val_metrics['recall'],
        'val_accuracy':  val_metrics['accuracy'],
    }, epoch=epoch + 1)
 
    # ── Checkpointing ─────────────────────────────────────────────────────────
    if avg_val < best_val_loss - ES_MIN_DELTA:
        # Improvement found — save checkpoint and reset early stopping counter
        best_val_loss = avg_val
        es_counter    = 0
        ckpt_path     = os.path.join(CKPT_DIR, 'best_val_loss.pth')
        torch.save({
            'epoch':       epoch + 1,
            'model':       model.state_dict(),
            'optimizer':   optimizer.state_dict(),
            'val_loss':    avg_val,
            'val_metrics': val_metrics,
        }, ckpt_path)
        experiment.log_metric('best_val_loss', best_val_loss, epoch=epoch + 1)
        print(f'  Saved best_val_loss checkpoint (loss={best_val_loss:.4f})')
    else:
        # No improvement — increment early stopping counter
        es_counter += 1
 
    if val_metrics['jaccard'] > best_val_jaccard:
        best_val_jaccard = val_metrics['jaccard']
        ckpt_path        = os.path.join(CKPT_DIR, 'best_val_jaccard.pth')
        torch.save({
            'epoch':       epoch + 1,
            'model':       model.state_dict(),
            'optimizer':   optimizer.state_dict(),
            'val_loss':    avg_val,
            'val_metrics': val_metrics,
        }, ckpt_path)
        experiment.log_metric('best_val_jaccard', best_val_jaccard, epoch=epoch + 1)
        print(f'  Saved best_val_jaccard checkpoint (IoU={best_val_jaccard:.4f})')
 
    print(f'  Early stopping: {es_counter}/{ES_PATIENCE}')
    print('-' * 60)
 
    # ── Early Stopping Check ──────────────────────────────────────────────────
    if es_counter >= ES_PATIENCE:
        print(f'Early stopping triggered at epoch {epoch+1}')
        experiment.log_other('early_stopping_epoch', epoch + 1)
        break
 
experiment.end()