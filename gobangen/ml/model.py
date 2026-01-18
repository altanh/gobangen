"""Model architecture for Go board state extraction."""

import torch
import torch.nn as nn

try:
    import timm
except ImportError:
    timm = None


class BoardStateExtractor(nn.Module):
    """CNN-based model for extracting board state from Go board images.

    Takes an RGB image of any resolution and outputs a 19x19 grid of logits
    for each intersection (empty, black, white).

    Args:
        backbone: Name of the timm backbone to use
        pretrained: Whether to use pretrained weights
        predict_coords: Whether to also predict screen coordinates
        board_size: Size of the Go board (default 19)
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        predict_coords: bool = False,
        board_size: int = 19,
    ):
        super().__init__()

        if timm is None:
            raise ImportError("timm is required for BoardStateExtractor. Install with: pip install timm")

        self.predict_coords = predict_coords
        self.board_size = board_size

        # Backbone: extract features at multiple scales
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            features_only=True,
        )

        # Get the number of output channels from the backbone
        # Use a dummy input to determine feature dimensions
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            features = self.backbone(dummy)
            backbone_channels = features[-1].shape[1]

        # Adaptive pool to fixed size regardless of input resolution
        self.pool = nn.AdaptiveAvgPool2d((7, 7))

        # Decoder: upsample and predict grid state
        self.decoder = nn.Sequential(
            nn.Conv2d(backbone_channels, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(size=(board_size, board_size), mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, 1),  # 3 classes: empty, black, white
        )

        # Optional: predict normalized screen coordinates
        if predict_coords:
            self.coord_head = nn.Sequential(
                nn.Conv2d(backbone_channels, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Upsample(size=(board_size, board_size), mode="bilinear", align_corners=False),
                nn.Conv2d(256, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 2, 1),  # (x, y) normalized coords
                nn.Sigmoid(),  # Output in [0, 1]
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input images [B, 3, H, W] - any resolution

        Returns:
            logits: Class logits [B, 3, 19, 19]
            coords (optional): Normalized screen coordinates [B, 2, 19, 19]
        """
        # Extract features from backbone (use the last/deepest feature map)
        features = self.backbone(x)[-1]  # [B, C, H', W']

        # Pool to fixed spatial size
        features = self.pool(features)  # [B, C, 7, 7]

        # Predict grid state
        logits = self.decoder(features)  # [B, 3, 19, 19]

        if self.predict_coords:
            coords = self.coord_head(features)  # [B, 2, 19, 19]
            return logits, coords

        return logits

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predicted grid state (argmax of logits).

        Args:
            x: Input images [B, 3, H, W]

        Returns:
            Predicted grid [B, 19, 19] with values 0=empty, 1=black, 2=white
        """
        self.eval()
        with torch.no_grad():
            output = self(x)
            if self.predict_coords:
                logits, _ = output
            else:
                logits = output
            return logits.argmax(dim=1)


class BoardStateExtractorSmall(nn.Module):
    """Lightweight model for faster inference.

    Uses a smaller backbone and simpler decoder for efficient inference
    on resource-constrained devices.
    """

    def __init__(
        self,
        backbone: str = "mobilenetv3_small_100",
        pretrained: bool = True,
        board_size: int = 19,
    ):
        super().__init__()

        if timm is None:
            raise ImportError("timm is required. Install with: pip install timm")

        self.board_size = board_size

        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            features_only=True,
        )

        # Determine backbone output channels
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            features = self.backbone(dummy)
            backbone_channels = features[-1].shape[1]

        self.pool = nn.AdaptiveAvgPool2d((7, 7))

        self.decoder = nn.Sequential(
            nn.Conv2d(backbone_channels, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(size=(board_size, board_size), mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)[-1]
        features = self.pool(features)
        return self.decoder(features)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return self(x).argmax(dim=1)
