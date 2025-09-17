# The full code will be released after the paper is accepted.

import torch
import torch.nn as nn

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, padding, dilation):
        super().__init__()
        # Initialize depthwise and pointwise convolutions, batch norms, and activations
        pass
        
    def forward(self, x):
        # Apply depthwise conv, batch norm, activation
        # Apply pointwise conv, batch norm, activation
        # Return processed features
        pass

class MultiScaleFeatureExtractor(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Initialize 1x1 conv, multi-scale depthwise separable convs, and fusion layer
        pass

    def forward(self, x):
        # Apply multi-scale convolutions (1x1, 3x3, 5x5, 7x7)
        # Concatenate and fuse features
        # Return fused output
        pass

class PyramidFusionNeck(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Initialize multi-scale feature extractor
        # Initialize upsampling layers and fusion parameters
        pass

    def forward(self, multi_scale_x):
        # Apply adaptive fusion with learnable parameters
        # Perform pyramid feature fusion
        # Return concatenated multi-scale features
        pass