"""Training module for Go board state extraction."""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    import pytorch_lightning as pl
except ImportError:
    pl = None

from .model import BoardStateExtractor


class BoardStateModel(pl.LightningModule if pl else object):
    """PyTorch Lightning module for training BoardStateExtractor.

    Args:
        backbone: Name of the timm backbone
        pretrained: Whether to use pretrained weights
        predict_coords: Whether to also predict screen coordinates
        lr: Learning rate
        weight_decay: Weight decay for optimizer
        warmup_epochs: Number of warmup epochs
        max_epochs: Maximum number of epochs (for scheduler)
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        predict_coords: bool = False,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        warmup_epochs: int = 5,
        max_epochs: int = 100,
    ):
        if pl is None:
            raise ImportError("pytorch_lightning is required. Install with: pip install pytorch-lightning")

        super().__init__()
        self.save_hyperparameters()

        self.model = BoardStateExtractor(
            backbone=backbone,
            pretrained=pretrained,
            predict_coords=predict_coords,
        )
        self.predict_coords = predict_coords
        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs

    def forward(self, x):
        return self.model(x)

    def _shared_step(self, batch, stage: str):
        if self.predict_coords:
            images, targets, coords_target = batch
            logits, coords_pred = self.model(images)
            # Coordinate loss (MSE)
            coord_loss = F.mse_loss(coords_pred, coords_target)
        else:
            images, targets = batch
            logits = self.model(images)
            coord_loss = 0.0

        # Classification loss
        class_loss = F.cross_entropy(logits, targets)

        # Combined loss
        loss = class_loss + 0.1 * coord_loss if self.predict_coords else class_loss

        # Metrics
        preds = logits.argmax(dim=1)
        intersection_acc = (preds == targets).float().mean()

        # Board accuracy: all intersections correct
        board_acc = (preds == targets).all(dim=(1, 2)).float().mean()

        # Per-class accuracy
        for class_idx, class_name in enumerate(["empty", "black", "white"]):
            mask = targets == class_idx
            if mask.sum() > 0:
                class_acc = (preds[mask] == class_idx).float().mean()
                self.log(f"{stage}_acc_{class_name}", class_acc, prog_bar=False)

        # Log metrics
        self.log(f"{stage}_loss", loss, prog_bar=True)
        self.log(f"{stage}_class_loss", class_loss, prog_bar=False)
        self.log(f"{stage}_intersection_acc", intersection_acc, prog_bar=True)
        self.log(f"{stage}_board_acc", board_acc, prog_bar=True)

        if self.predict_coords:
            self.log(f"{stage}_coord_loss", coord_loss, prog_bar=False)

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
        def lr_lambda(epoch):
            if epoch < self.warmup_epochs:
                return (epoch + 1) / self.warmup_epochs
            else:
                import math
                progress = (epoch - self.warmup_epochs) / (self.max_epochs - self.warmup_epochs)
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
    predict_coords: bool = False,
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
    """Train the board state extraction model.

    Args:
        train_dataset: Training dataset
        val_dataset: Optional validation dataset
        backbone: Model backbone name
        pretrained: Use pretrained weights
        predict_coords: Predict screen coordinates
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
        raise ImportError("pytorch_lightning is required. Install with: pip install pytorch-lightning")

    from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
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
    model = BoardStateModel(
        backbone=backbone,
        pretrained=pretrained,
        predict_coords=predict_coords,
        lr=lr,
        weight_decay=weight_decay,
        warmup_epochs=warmup_epochs,
        max_epochs=max_epochs,
    )

    # Callbacks
    callbacks = [
        LearningRateMonitor(logging_interval="epoch"),
        ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename="board_state_{epoch:02d}_{val_intersection_acc:.4f}",
            monitor="val_intersection_acc" if val_dataset else "train_intersection_acc",
            mode="max",
            save_top_k=3,
            save_last=True,
        ),
    ]

    if val_dataset is not None:
        callbacks.append(
            EarlyStopping(
                monitor="val_intersection_acc",
                mode="max",
                patience=15,
                verbose=True,
            )
        )

    # Logger
    logger = TensorBoardLogger(log_dir, name="board_state_extraction")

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
