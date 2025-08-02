#!/usr/bin/env python3
"""
GPU-Optimized R(2+1)D ResNet for ISL Recognition
Improved architecture with better GPU utilization and bias prevention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SpatioTemporalConv(nn.Module):
    """
    R(2+1)D convolution: spatial (2D) + temporal (1D) convolutions
    More efficient than 3D convolution and better feature learning
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(SpatioTemporalConv, self).__init__()
        
        # Kernel size handling
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)
        
        if isinstance(stride, int):
            stride = (stride, stride, stride)
            
        if isinstance(padding, int):
            padding = (padding, padding, padding)
        
        # Calculate intermediate channels (key insight from R(2+1)D paper)
        # This balances model capacity and computational efficiency
        spatial_kernel_size = kernel_size[1] * kernel_size[2]
        temporal_kernel_size = kernel_size[0]
        
        # Intermediate channels calculation
        intermed_channels = int(math.floor((spatial_kernel_size * temporal_kernel_size * in_channels * out_channels) / 
                                          (spatial_kernel_size * in_channels + temporal_kernel_size * out_channels)))
        
        # Spatial convolution (2D)
        self.spatial_conv = nn.Conv3d(
            in_channels, intermed_channels,
            kernel_size=(1, kernel_size[1], kernel_size[2]),
            stride=(1, stride[1], stride[2]),
            padding=(0, padding[1], padding[2]),
            bias=False
        )
        
        # Spatial batch norm and activation
        self.spatial_bn = nn.BatchNorm3d(intermed_channels)
        self.spatial_relu = nn.ReLU(inplace=True)
        
        # Temporal convolution (1D)
        self.temporal_conv = nn.Conv3d(
            intermed_channels, out_channels,
            kernel_size=(kernel_size[0], 1, 1),
            stride=(stride[0], 1, 1),
            padding=(padding[0], 0, 0),
            bias=False
        )
        
        # Final batch norm
        self.bn = nn.BatchNorm3d(out_channels)
        
    def forward(self, x):
        # Spatial convolution
        x = self.spatial_conv(x)
        x = self.spatial_bn(x)
        x = self.spatial_relu(x)
        
        # Temporal convolution
        x = self.temporal_conv(x)
        x = self.bn(x)
        
        return x

class SpatioTemporalBottleneck(nn.Module):
    """
    R(2+1)D Bottleneck block for ResNet-50
    Uses 1x1 convolutions to reduce parameters while maintaining capacity
    """
    expansion = 4
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(SpatioTemporalBottleneck, self).__init__()
        
        # 1x1 convolution to reduce channels
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        
        # R(2+1)D convolution (main computation)
        self.conv2 = SpatioTemporalConv(out_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        
        # 1x1 convolution to expand channels
        self.conv3 = nn.Conv3d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm3d(out_channels * self.expansion)
        
        self.relu = nn.ReLU(inplace=True)
        
        # Skip connection
        self.skip_connection = nn.Sequential()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.skip_connection = nn.Sequential(
                nn.Conv3d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels * self.expansion)
            )
    
    def forward(self, x):
        residual = self.skip_connection(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        out += residual
        out = self.relu(out)
        
        return out

class SpatioTemporalResBlock(nn.Module):
    """
    R(2+1)D ResNet block with skip connections
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(SpatioTemporalResBlock, self).__init__()
        
        # First R(2+1)D convolution
        self.conv1 = SpatioTemporalConv(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        
        # Second R(2+1)D convolution
        self.conv2 = SpatioTemporalConv(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        
        # Skip connection
        self.skip_connection = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip_connection = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels)
            )
        
        self.relu2 = nn.ReLU(inplace=True)
        
    def forward(self, x):
        residual = self.skip_connection(x)
        
        out = self.conv1(x)
        out = self.relu1(out)
        out = self.conv2(out)
        
        out += residual
        out = self.relu2(out)
        
        return out

class R2Plus1DResNet(nn.Module):
    """
    Improved R(2+1)D ResNet for ISL recognition
    """
    def __init__(self, num_classes=10, input_channels=3, dropout_rate=0.3):
        super(R2Plus1DResNet, self).__init__()
        
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        
        # Initial R(2+1)D convolution
        self.conv1 = SpatioTemporalConv(input_channels, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3))
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        
        # ResNet layers
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=(1, 2, 2))
        self.layer3 = self._make_layer(128, 256, 2, stride=(1, 2, 2))
        self.layer4 = self._make_layer(256, 512, 2, stride=(1, 2, 2))
        
        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout_rate)
        
        # Final classifier
        self.fc = nn.Linear(512, num_classes)
        
        # Initialize weights
        self._initialize_weights()
        
    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        """Create a layer with multiple ResNet blocks"""
        layers = []
        
        # First block (might have stride)
        layers.append(SpatioTemporalResBlock(in_channels, out_channels, stride))
        
        # Remaining blocks
        for _ in range(1, blocks):
            layers.append(SpatioTemporalResBlock(out_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def _make_bottleneck_layer(self, in_channels, out_channels, blocks, stride=1):
        """Create a layer with multiple Bottleneck blocks for ResNet-50"""
        layers = []
        
        # First block (might have stride)
        layers.append(SpatioTemporalBottleneck(in_channels, out_channels, stride))
        
        # Remaining blocks
        for _ in range(1, blocks):
            layers.append(SpatioTemporalBottleneck(out_channels * SpatioTemporalBottleneck.expansion, out_channels))
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass
        Input: (batch_size, channels, frames, height, width)
        Output: (batch_size, num_classes)
        """
        # Initial convolution and pooling
        x = self.conv1(x)  # (N, 64, T, H/2, W/2)
        x = self.relu(x)
        x = self.maxpool(x)  # (N, 64, T, H/4, W/4)
        
        # ResNet layers
        x = self.layer1(x)  # (N, 64, T, H/4, W/4)
        x = self.layer2(x)  # (N, 128, T, H/8, W/8)
        x = self.layer3(x)  # (N, 256, T, H/16, W/16)
        x = self.layer4(x)  # (N, 512, T, H/32, W/32)
        
        # Global pooling
        x = self.avgpool(x)  # (N, 512, 1, 1, 1)
        x = x.view(x.size(0), -1)  # (N, 512)
        
        # Dropout and classification
        x = self.dropout(x)
        x = self.fc(x)  # (N, num_classes)
        
        return x
    
    def get_feature_maps(self, x):
        """
        Extract feature maps for visualization/analysis
        """
        features = {}
        
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        features['conv1'] = x
        
        x = self.layer1(x)
        features['layer1'] = x
        
        x = self.layer2(x)
        features['layer2'] = x
        
        x = self.layer3(x)
        features['layer3'] = x
        
        x = self.layer4(x)
        features['layer4'] = x
        
        return features

def r2plus1d_resnet18(num_classes=10, **kwargs):
    """R(2+1)D ResNet-18"""
    model = R2Plus1DResNet(num_classes=num_classes, **kwargs)
    return model

def r2plus1d_resnet34(num_classes=10, **kwargs):
    """R(2+1)D ResNet-34 (deeper version)"""
    class R2Plus1DResNet34(R2Plus1DResNet):
        def __init__(self, num_classes=10, **kwargs):
            super(R2Plus1DResNet, self).__init__()
            
            self.num_classes = num_classes
            
            # Initial convolution
            self.conv1 = SpatioTemporalConv(3, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3))
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            
            # Deeper layers
            self.layer1 = self._make_layer(64, 64, 3, stride=1)
            self.layer2 = self._make_layer(64, 128, 4, stride=(1, 2, 2))
            self.layer3 = self._make_layer(128, 256, 6, stride=(1, 2, 2))
            self.layer4 = self._make_layer(256, 512, 3, stride=(1, 2, 2))
            
            # Global average pooling and classifier
            self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
            self.dropout = nn.Dropout(kwargs.get('dropout_rate', 0.3))
            self.fc = nn.Linear(512, num_classes)
            
            self._initialize_weights()
    
    return R2Plus1DResNet34(num_classes=num_classes, **kwargs)

def r2plus1d_resnet50(num_classes=10, **kwargs):
    """R(2+1)D ResNet-50 optimized for RTX 4090 with Bottleneck blocks"""
    class R2Plus1DResNet50(R2Plus1DResNet):
        def __init__(self, num_classes=10, **kwargs):
            super(R2Plus1DResNet, self).__init__()
            
            self.num_classes = num_classes
            self.dropout_rate = kwargs.get('dropout_rate', 0.3)
            
            # Initial convolution
            self.conv1 = SpatioTemporalConv(3, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3))
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            
            # ResNet-50 Bottleneck layers: [3, 4, 6, 3]
            self.layer1 = self._make_bottleneck_layer(64, 64, 3, stride=1)
            self.layer2 = self._make_bottleneck_layer(256, 128, 4, stride=(1, 2, 2))
            self.layer3 = self._make_bottleneck_layer(512, 256, 6, stride=(1, 2, 2))
            self.layer4 = self._make_bottleneck_layer(1024, 512, 3, stride=(1, 2, 2))
            
            # Global average pooling and classifier
            self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
            self.dropout = nn.Dropout(self.dropout_rate)
            self.fc = nn.Linear(2048, num_classes)  # 512 * 4 = 2048 due to Bottleneck expansion
            
            self._initialize_weights()
    
    return R2Plus1DResNet50(num_classes=num_classes, **kwargs)

# Model factory function
def create_model(architecture='resnet18', num_classes=10, **kwargs):
    """
    Factory function to create R(2+1)D models
    """
    models = {
        'resnet18': r2plus1d_resnet18,
        'resnet34': r2plus1d_resnet34,
        'resnet50': r2plus1d_resnet50
    }
    
    if architecture not in models:
        raise ValueError(f"Architecture {architecture} not supported. Choose from {list(models.keys())}")
    
    return models[architecture](num_classes=num_classes, **kwargs)

def count_parameters(model):
    """Count total and trainable parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return total_params, trainable_params

def test_model():
    """Test model with dummy data"""
    print("🧪 Testing R(2+1)D ResNet model...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Create model
    model = r2plus1d_resnet18(num_classes=10)
    model = model.to(device)
    
    # Count parameters
    total_params, trainable_params = count_parameters(model)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test with dummy input
    batch_size = 2
    channels = 3
    frames = 30
    height = 224
    width = 224
    
    dummy_input = torch.randn(batch_size, channels, frames, height, width).to(device)
    print(f"Input shape: {dummy_input.shape}")
    
    # Forward pass
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"Output shape: {output.shape}")
    print(f"✅ Model test successful!")
    
    return model

if __name__ == "__main__":
    test_model()
