"""CNN Encoder using a pretrained ResNet50 (or InceptionV3)."""
import torch
import torch.nn as nn
from torchvision import models
from typing import Tuple
from src.config import Config  # assumes a Config object with embedding_dim


class CNNEncoder(nn.Module):
    """
    Wrapper around a pretrained ResNet50 (default) with the final FC layer replaced.
    The output feature vector is projected to `Config.embedding_dim`.

    Attributes
    ----------
    backbone : nn.Sequential
        All layers of ResNet50 up to the global average pooling (output shape: (B, 2048, 1, 1)).
    projection : nn.Linear
        Linear layer mapping 2048 -> embedding_dim.
    """

    def __init__(self, embedding_dim: int = None, backbone_name: str = "resnet50", pretrained: bool = True):
        super().__init__()
        self.embedding_dim = embedding_dim or Config.embedding_dim

        if backbone_name.lower() == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            resnet = models.resnet50(weights=weights)
            # Remove the final fully-connected layer
            modules = list(resnet.children())[:-1]          # up to avgpool
            # Separate feature extractor (up to layer4) and avgpool
            self.backbone_features = nn.Sequential(*modules[:-1])  # up to layer4, output (B,2048,7,7)
            self.avgpool = modules[-1]                       # nn.AdaptiveAvgPool2d
            self.backbone = nn.Sequential(self.backbone_features, self.avgpool)  # retains original behaviour
            self.cnn_out_dim = resnet.fc.in_features         # 2048
        elif backbone_name.lower() == "inception_v3":
            weights = models.Inception_V3_Weights.DEFAULT if pretrained else None
            inception = models.inception_v3(weights=weights, aux_logits=False)
            modules = list(inception.children())[:-1]
            self.backbone_features = nn.Sequential(*modules[:-1])
            self.avgpool = modules[-1]
            self.backbone = nn.Sequential(self.backbone_features, self.avgpool)
            self.cnn_out_dim = inception.fc.in_features      # 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        # Freeze by default
        self.fine_tune(False)

        # Projection to the decoder embedding dimension
        self.projection = nn.Linear(self.cnn_out_dim, self.embedding_dim)

    def fine_tune(self, fine_tune: bool = False) -> None:
        """Freeze or unfreeze the CNN backbone parameters."""
        for p in self.backbone_features.parameters():
            p.requires_grad = fine_tune
        for p in self.avgpool.parameters():
            p.requires_grad = fine_tune

    def forward_backbone(self, images: torch.Tensor) -> torch.Tensor:
        """Extract pooled CNN backbone features before the linear projection.

        Returns shape (batch_size, cnn_out_dim).
        """
        with torch.set_grad_enabled(self.training and any(p.requires_grad for p in self.backbone.parameters())):
            feats = self.backbone(images)
        return feats.view(feats.size(0), -1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the frozen CNN + projection.

        Parameters
        ----------
        images : torch.Tensor
            Shape (batch_size, 3, 224, 224) for ResNet50
            (or (batch_size, 3, 299, 299) for InceptionV3).

        Returns
        -------
        torch.Tensor
            Shape (batch_size, embedding_dim)
        """
        feats = self.forward_backbone(images)
        return self.projection(feats)

    def forward_spatial(self, images: torch.Tensor) -> torch.Tensor:
        """
        Returns the spatial feature map before global pooling.

        Parameters
        ----------
        images : torch.Tensor
            Shape (batch_size, 3, 224, 224)

        Returns
        -------
        torch.Tensor
            Shape (batch_size, 2048, H, W)  (typically 7x7 for 224 input)
        """
        with torch.set_grad_enabled(self.training):
            feats = self.backbone_features(images)   # (B, 2048, H, W)
        return feats

    @torch.no_grad()
    def extract_spatial_features(self, images: torch.Tensor) -> torch.Tensor:
        """
        Convenience method for preprocessing / inference returning CPU spatial map.
        """
        self.eval()
        feats = self.forward_spatial(images)
        return feats.cpu()

    @torch.no_grad()
    def extract_backbone_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return raw pooled backbone features (B, cnn_out_dim) on CPU for preprocessing."""
        self.eval()
        return self.forward_backbone(images).cpu()

    @torch.no_grad()
    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """
        Convenience method used during inference.
        Runs the encoder in eval mode and returns projected CPU tensors.
        """
        self.eval()
        feats = self.forward(images)
        return feats.cpu()

# Alias for backward compatibility with existing imports
EncoderCNN = CNNEncoder