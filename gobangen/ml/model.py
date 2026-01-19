"""Heatmap-based corner detection model for Go board images."""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError:
    timm = None


# Corner channel ordering (for reference, used in dataset labels)
CORNER_ORDER = ["top_left", "top_right", "bottom_left", "bottom_right"]

# Number of corners to detect
NUM_CORNERS = 4


class CornerDetector(nn.Module):
    """Heatmap-based corner detection model.

    Predicts a single heatmap with peaks at all 4 corners of the Go board grid.
    Corners are extracted using peak detection (non-maximum suppression).

    Architecture:
        Input: RGB image (H × W × 3)
        Backbone: EfficientNet-B0 (pretrained)
        Decoder: Upsample to (H/4 × W/4)
        Output: 1 heatmap (H/4 × W/4 × 1) with peaks at all corners

    Args:
        backbone: Name of the timm backbone to use
        pretrained: Whether to use pretrained weights
        output_stride: Output resolution relative to input (default 4 means H/4 × W/4)
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        output_stride: int = 4,
    ):
        super().__init__()

        if timm is None:
            raise ImportError(
                "timm is required for CornerDetector. Install with: pip install timm"
            )

        self.output_stride = output_stride
        self.num_corners = NUM_CORNERS
        self.num_channels = 1  # Single channel with all corners

        # Backbone: extract multi-scale features
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            features_only=True,
        )

        # Get backbone feature dimensions
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 256, 256)
            features = self.backbone(dummy)
            # Use last two feature maps for decoder
            self.feat_channels = [f.shape[1] for f in features]

        # Decoder: upsample and fuse features to produce heatmaps
        # We'll use a simple FPN-style decoder
        self.decoder = CornerDecoder(
            in_channels=self.feat_channels,
            out_channels=self.num_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input images [B, 3, H, W]

        Returns:
            heatmaps: Corner heatmap [B, 1, H/stride, W/stride]
                      Single channel with peaks at all 4 corners
        """
        # Extract backbone features at multiple scales
        features = self.backbone(x)

        # Decode to heatmaps
        heatmaps = self.decoder(
            features,
            target_size=(
                x.shape[2] // self.output_stride,
                x.shape[3] // self.output_stride,
            ),
        )

        return heatmaps

    def predict_corners(
        self, x: torch.Tensor, min_distance_ratio: float = 0.1
    ) -> torch.Tensor:
        """Predict corner coordinates from an image.

        Args:
            x: Input images [B, 3, H, W]
            min_distance_ratio: Minimum distance between corners as ratio of heatmap size

        Returns:
            corners: Corner coordinates [B, 4, 2] in pixel coordinates (x, y)
                     Ordered by screen position: top-left, top-right, bottom-left, bottom-right
        """
        self.eval()
        with torch.no_grad():
            heatmaps = self(x)  # [B, 1, H', W']
            corners = extract_corners_from_heatmap(
                heatmaps,
                num_corners=self.num_corners,
                output_stride=self.output_stride,
                min_distance_ratio=min_distance_ratio,
            )
        return corners


class CornerDecoder(nn.Module):
    """Feature decoder for corner heatmap prediction.

    Uses a simple FPN-style architecture that fuses multi-scale features
    and upsamples to the target resolution.
    """

    def __init__(
        self,
        in_channels: list[int],
        out_channels: int = 4,
        hidden_dim: int = 128,
    ):
        super().__init__()

        # Lateral connections (1x1 convs to reduce channel dimension)
        self.laterals = nn.ModuleList(
            [nn.Conv2d(c, hidden_dim, 1) for c in in_channels[-3:]]  # Use last 3 scales
        )

        # Fusion convs
        self.fuse_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU(inplace=True),
                )
                for _ in range(3)
            ]
        )

        # Final prediction head
        self.head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1),
            nn.Sigmoid(),  # Constrain output to [0, 1] to match Gaussian targets
        )

    def forward(
        self, features: list[torch.Tensor], target_size: tuple[int, int]
    ) -> torch.Tensor:
        """Decode features to heatmaps.

        Args:
            features: Multi-scale backbone features
            target_size: Target output size (H, W)

        Returns:
            heatmaps: [B, num_corners, H, W]
        """
        # Use last 3 feature scales
        feats = features[-3:]

        # Apply lateral connections
        laterals = [lat(f) for lat, f in zip(self.laterals, feats)]

        # Top-down pathway with fusion
        out = laterals[-1]  # Start from smallest
        for i in range(len(laterals) - 2, -1, -1):
            # Upsample and add
            out = F.interpolate(
                out, size=laterals[i].shape[-2:], mode="bilinear", align_corners=False
            )
            out = out + laterals[i]
            out = self.fuse_convs[i](out)

        # Upsample to target size
        out = F.interpolate(out, size=target_size, mode="bilinear", align_corners=False)

        # Predict heatmaps
        heatmaps = self.head(out)

        return heatmaps


def generate_gaussian_heatmap(
    size: tuple[int, int],
    center: tuple[float, float],
    sigma: float = 3.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Generate a 2D Gaussian heatmap.

    Args:
        size: (H, W) of the heatmap
        center: (x, y) center of the Gaussian in pixel coordinates
        sigma: Standard deviation of the Gaussian
        device: Device to create tensor on

    Returns:
        heatmap: [H, W] tensor with Gaussian blob
    """
    h, w = size
    cx, cy = center

    # Create coordinate grids
    y_coords = torch.arange(h, dtype=torch.float32, device=device)
    x_coords = torch.arange(w, dtype=torch.float32, device=device)
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")

    # Compute Gaussian
    gaussian = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))

    return gaussian


def generate_corner_heatmaps(
    corners: dict[str, list[float]] | list[list[float]],
    heatmap_size: tuple[int, int],
    image_size: tuple[int, int],
    sigma: float = 3.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Generate a single heatmap target with Gaussian peaks at all corners.

    Args:
        corners: Corner coordinates in image pixels. Either:
                 - Dictionary with keys: top_left, top_right, bottom_left, bottom_right
                 - List of 4 [x, y] coordinates
        heatmap_size: (H, W) of output heatmap
        image_size: (H, W) of original image (for coordinate scaling)
        sigma: Standard deviation of Gaussian blobs
        device: Device to create tensor on

    Returns:
        heatmap: [1, H, W] tensor with Gaussian peaks at all corners
    """
    scale_x = heatmap_size[1] / image_size[1]
    scale_y = heatmap_size[0] / image_size[0]

    # Handle both dict and list inputs
    if isinstance(corners, dict):
        corner_list = [corners[name] for name in CORNER_ORDER]
    else:
        corner_list = corners

    # Generate combined heatmap by taking max of all Gaussians
    combined = torch.zeros(heatmap_size, dtype=torch.float32, device=device)

    for cx, cy in corner_list:
        # Scale to heatmap coordinates
        hm_cx = cx * scale_x
        hm_cy = cy * scale_y

        gaussian = generate_gaussian_heatmap(
            heatmap_size, (hm_cx, hm_cy), sigma=sigma, device=device
        )
        # Use max to combine (preserves peak heights when Gaussians don't overlap)
        combined = torch.maximum(combined, gaussian)

    return combined.unsqueeze(0)  # [1, H, W]


def heatmaps_to_coords(
    heatmaps: torch.Tensor,
    output_stride: int = 4,
) -> torch.Tensor:
    """Extract corner coordinates from heatmaps using argmax.

    Args:
        heatmaps: [B, 4, H, W] corner heatmaps
        output_stride: Stride factor to convert heatmap coords to image coords

    Returns:
        coords: [B, 4, 2] corner coordinates (x, y) in original image pixels
    """
    B, C, H, W = heatmaps.shape

    # Flatten spatial dimensions
    flat = heatmaps.view(B, C, -1)  # [B, 4, H*W]

    # Find argmax indices
    max_indices = flat.argmax(dim=2)  # [B, 4]

    # Convert to (x, y) coordinates
    y_coords = (max_indices // W).float()
    x_coords = (max_indices % W).float()

    # Scale back to image coordinates
    x_coords = x_coords * output_stride + output_stride / 2
    y_coords = y_coords * output_stride + output_stride / 2

    # Stack to [B, 4, 2]
    coords = torch.stack([x_coords, y_coords], dim=2)

    return coords


def soft_argmax_2d(heatmaps: torch.Tensor, output_stride: int = 4) -> torch.Tensor:
    """Extract corner coordinates using soft-argmax (differentiable).

    Args:
        heatmaps: [B, 4, H, W] corner heatmaps
        output_stride: Stride factor to convert heatmap coords to image coords

    Returns:
        coords: [B, 4, 2] corner coordinates (x, y) in original image pixels
    """
    B, C, H, W = heatmaps.shape

    # Apply softmax to get probability distribution
    flat = heatmaps.view(B, C, -1)
    weights = F.softmax(flat, dim=2).view(B, C, H, W)

    # Create coordinate grids
    device = heatmaps.device
    y_coords = torch.arange(H, dtype=torch.float32, device=device)
    x_coords = torch.arange(W, dtype=torch.float32, device=device)
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")

    # Compute weighted average
    x_out = (weights * xx.unsqueeze(0).unsqueeze(0)).sum(dim=(2, 3))  # [B, 4]
    y_out = (weights * yy.unsqueeze(0).unsqueeze(0)).sum(dim=(2, 3))  # [B, 4]

    # Scale to image coordinates
    x_out = x_out * output_stride + output_stride / 2
    y_out = y_out * output_stride + output_stride / 2

    return torch.stack([x_out, y_out], dim=2)


def extract_corners_from_heatmap(
    heatmap: torch.Tensor,
    num_corners: int = 4,
    output_stride: int = 4,
    min_distance_ratio: float = 0.2,
) -> torch.Tensor:
    """Extract corner coordinates from a single-channel heatmap.

    Uses iterative peak finding with minimum distance constraint to ensure
    detected corners are well-separated (avoids doubling up on strong corners).

    Args:
        heatmap: [B, 1, H, W] corner heatmap with peaks at all corners
        num_corners: Number of corners to extract (default 4)
        output_stride: Stride factor to convert heatmap coords to image coords
        min_distance_ratio: Minimum distance between corners as a ratio of heatmap size

    Returns:
        corners: [B, num_corners, 2] corner coordinates (x, y) in image pixels
                 Sorted by screen position: top-left, top-right, bottom-left, bottom-right
    """
    B, C, H, W = heatmap.shape
    assert C == 1, f"Expected single-channel heatmap, got {C} channels"

    # Compute min_distance in pixels based on the smaller dimension
    min_distance = int(min(H, W) * min_distance_ratio)

    device = heatmap.device
    heatmap_squeezed = heatmap.squeeze(1)  # [B, H, W]

    all_corners = []

    for b in range(B):
        hm = heatmap_squeezed[b].clone()  # [H, W]
        corners = []

        for _ in range(num_corners):
            # Find the maximum value location
            flat = hm.view(-1)
            max_idx = flat.argmax()
            max_val = flat[max_idx]

            if max_val < 0.01:
                # If remaining values are too low, use the location anyway
                pass

            y = (max_idx // W).item()
            x = (max_idx % W).item()
            corners.append((x, y))

            # Suppress a region around this peak to prevent nearby detections
            y_min = max(0, y - min_distance)
            y_max = min(H, y + min_distance + 1)
            x_min = max(0, x - min_distance)
            x_max = min(W, x + min_distance + 1)
            hm[y_min:y_max, x_min:x_max] = 0

        # Convert to image coordinates
        corners_tensor = torch.tensor(corners, dtype=torch.float32, device=device)
        x = corners_tensor[:, 0] * output_stride + output_stride / 2
        y = corners_tensor[:, 1] * output_stride + output_stride / 2
        corners_xy = torch.stack([x, y], dim=1)  # [4, 2]

        # Sort by screen position: top-left, top-right, bottom-left, bottom-right
        corners_sorted = sort_corners_by_position(corners_xy)
        all_corners.append(corners_sorted)

    return torch.stack(all_corners, dim=0)  # [B, 4, 2]


def sort_corners_by_position(corners: torch.Tensor) -> torch.Tensor:
    """Sort corners by screen position: TL, TR, BL, BR.

    Args:
        corners: [4, 2] tensor of (x, y) coordinates

    Returns:
        sorted_corners: [4, 2] tensor sorted by position
    """
    # Sort by y to separate top and bottom
    y_sorted_idx = corners[:, 1].argsort()
    top_two_idx = y_sorted_idx[:2]
    bottom_two_idx = y_sorted_idx[2:]

    top_two = corners[top_two_idx]
    bottom_two = corners[bottom_two_idx]

    # Sort each pair by x to get left/right
    top_x_sorted = top_two[:, 0].argsort()
    bottom_x_sorted = bottom_two[:, 0].argsort()

    top_left = top_two[top_x_sorted[0]]
    top_right = top_two[top_x_sorted[1]]
    bottom_left = bottom_two[bottom_x_sorted[0]]
    bottom_right = bottom_two[bottom_x_sorted[1]]

    return torch.stack([top_left, top_right, bottom_left, bottom_right], dim=0)
