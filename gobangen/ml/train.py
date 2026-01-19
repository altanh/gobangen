"""Training module for corner detection model."""

import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    import pytorch_lightning as pl
except ImportError:
    pl = None

from .model import CornerDetector, extract_corners_from_heatmap


class CornerDetectionModel(pl.LightningModule if pl else object):
    """PyTorch Lightning module for training CornerDetector.

    Args:
        backbone: Name of the timm backbone
        pretrained: Whether to use pretrained weights
        output_stride: Heatmap output stride
        lr: Learning rate
        weight_decay: Weight decay for optimizer
        warmup_epochs: Number of warmup epochs
        max_epochs: Maximum number of epochs (for scheduler)
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        output_stride: int = 4,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        warmup_epochs: int = 5,
        max_epochs: int = 100,
    ):
        if pl is None:
            raise ImportError(
                "pytorch_lightning is required. Install with: pip install pytorch-lightning"
            )

        super().__init__()
        self.save_hyperparameters()

        self.model = CornerDetector(
            backbone=backbone,
            pretrained=pretrained,
            output_stride=output_stride,
        )
        self.output_stride = output_stride
        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs

    def forward(self, x):
        return self.model(x)

    def _shared_step(self, batch, stage: str):
        images, target_heatmaps, target_corners = batch
        # images: [B, 3, H, W]
        # target_heatmaps: [B, 1, H', W'] - single channel with all corners
        # target_corners: [B, 4, 2] - ground truth corner coordinates (sorted by screen position)

        # Forward pass
        pred_heatmaps = self.model(images)  # [B, 1, H', W']

        # MSE loss on heatmaps
        loss = F.mse_loss(pred_heatmaps, target_heatmaps)

        # Extract predicted corners from heatmap using peak detection
        pred_corners = extract_corners_from_heatmap(
            pred_heatmaps, output_stride=self.output_stride
        )  # [B, 4, 2]

        # Compute corner error metrics
        # Both pred and target are sorted by screen position (TL, TR, BL, BR)
        corner_errors = torch.norm(pred_corners - target_corners, dim=2)  # [B, 4]
        mean_corner_error = corner_errors.mean()
        max_corner_error = corner_errors.max()

        # Corner accuracy at various thresholds
        for threshold in [5, 10, 20]:
            acc = (corner_errors < threshold).float().mean()
            self.log(f"{stage}_corner_acc_{threshold}px", acc, prog_bar=(threshold == 10))

        # Log metrics
        self.log(f"{stage}_loss", loss, prog_bar=True)
        self.log(f"{stage}_mean_corner_error", mean_corner_error, prog_bar=True)
        self.log(f"{stage}_max_corner_error", max_corner_error, prog_bar=False)

        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, "test")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        # Cosine annealing with warmup
        warmup_epochs = self.warmup_epochs
        max_epochs = self.max_epochs
        post_warmup_epochs = max(1, max_epochs - warmup_epochs)

        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / max(1, warmup_epochs)
            else:
                progress = (epoch - warmup_epochs) / post_warmup_epochs
                return 0.5 * (1 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }


def train(
    train_dataset,
    val_dataset=None,
    backbone: str = "efficientnet_b0",
    pretrained: bool = True,
    output_stride: int = 4,
    batch_size: int = 32,
    num_workers: int = 4,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    max_epochs: int = 100,
    warmup_epochs: int = 5,
    accelerator: str = "auto",
    devices: int = 1,
    checkpoint_dir: str = "checkpoints",
    log_dir: str = "logs",
):
    """Train the corner detection model.

    Args:
        train_dataset: Training dataset
        val_dataset: Optional validation dataset
        backbone: Model backbone name
        pretrained: Use pretrained weights
        output_stride: Heatmap output stride
        batch_size: Training batch size
        num_workers: DataLoader workers
        lr: Learning rate
        weight_decay: Weight decay
        max_epochs: Maximum training epochs
        warmup_epochs: Warmup epochs
        accelerator: PyTorch Lightning accelerator
        devices: Number of devices
        checkpoint_dir: Directory to save checkpoints
        log_dir: Directory for logs

    Returns:
        Trained model and trainer
    """
    if pl is None:
        raise ImportError(
            "pytorch_lightning is required. Install with: pip install pytorch-lightning"
        )

    from pytorch_lightning.callbacks import (
        ModelCheckpoint,
        EarlyStopping,
        LearningRateMonitor,
    )
    from pytorch_lightning.loggers import TensorBoardLogger

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
        )

    # Create model
    model = CornerDetectionModel(
        backbone=backbone,
        pretrained=pretrained,
        output_stride=output_stride,
        lr=lr,
        weight_decay=weight_decay,
        warmup_epochs=warmup_epochs,
        max_epochs=max_epochs,
    )

    # Callbacks
    monitor_metric = "val_mean_corner_error" if val_dataset else "train_mean_corner_error"
    callbacks = [
        LearningRateMonitor(logging_interval="epoch"),
        ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename="corner_detector_{epoch:02d}_{val_mean_corner_error:.2f}px",
            monitor=monitor_metric,
            mode="min",  # Lower error is better
            save_top_k=3,
            save_last=True,
        ),
    ]

    if val_dataset is not None:
        callbacks.append(
            EarlyStopping(
                monitor="val_mean_corner_error",
                mode="min",
                patience=15,
                verbose=True,
            )
        )

    # Logger
    logger = TensorBoardLogger(log_dir, name="corner_detection")

    # Trainer
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator=accelerator,
        devices=devices,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=10,
        precision="16-mixed" if torch.cuda.is_available() else 32,
    )

    # Train
    trainer.fit(model, train_loader, val_loader)

    return model, trainer
