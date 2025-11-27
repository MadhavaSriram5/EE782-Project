import torch
import torch.nn as nn
from torchvision import transforms


# DINOv2 model variants and their embedding dimensions
CHANNELS = {
    "dinov2_vits14": 384,   # Small
    "dinov2_vitb14": 768,   # Base
    "dinov2_vitl14": 1024,  # Large
    "dinov2_vitg14": 1536,  # Giant
    # With registers (better for dense tasks, similar for classification)
    "dinov2_vits14_reg": 384,
    "dinov2_vitb14_reg": 768,
    "dinov2_vitl14_reg": 1024,
    "dinov2_vitg14_reg": 1536,
}


# ImageNet normalization stats (DINOv2 uses these)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_dinov2_preprocess(input_size=224):
    """
    Returns the preprocessing transform for DINOv2.
    DINOv2 uses standard ImageNet normalization.
    """
    return transforms.Compose([
        transforms.Resize(input_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


class DINOv2Model(nn.Module):
    """
    DINOv2 model wrapper for fake image detection.
    
    Mirrors the structure of CLIPModel for easy swapping.
    Uses frozen DINOv2 backbone with trainable linear classifier.
    
    Model sizes:
        - dinov2_vits14: 384 dim, ~22M params (recommended for M4 Mac)
        - dinov2_vitb14: 768 dim, ~86M params
        - dinov2_vitl14: 1024 dim, ~300M params
        - dinov2_vitg14: 1536 dim, ~1.1B params
    """
    
    def __init__(self, name="dinov2_vits14", num_classes=1):
        super(DINOv2Model, self).__init__()
        
        # Validate model name
        if name not in CHANNELS:
            available = list(CHANNELS.keys())
            raise ValueError(f"Model {name} not found. Available: {available}")
        
        # Load DINOv2 from torch hub
        print(f"Loading DINOv2 model: {name}")
        self.model = torch.hub.load('facebookresearch/dinov2', name)
        
        # Get embedding dimension
        self.embed_dim = CHANNELS[name]
        
        # Linear classifier (same as CLIP version)
        self.fc = nn.Linear(self.embed_dim, num_classes)
        
        # Store preprocessing transform
        self.preprocess = get_dinov2_preprocess()
        
        print(f"DINOv2 {name} loaded. Embedding dim: {self.embed_dim}")
    
    def forward(self, x, return_feature=False):
        """
        Forward pass.
        
        Args:
            x: Input images (B, 3, H, W)
            return_feature: If True, return embeddings instead of classification
            
        Returns:
            Classification logits or feature embeddings
        """
        # Get CLS token features from DINOv2
        # DINOv2 forward returns the CLS token by default
        features = self.model(x)
        
        if return_feature:
            return features
        
        return self.fc(features)


# Convenience functions for different model sizes
def dinov2_small(num_classes=1):
    """DINOv2 Small (ViT-S/14) - 384 dim, fastest"""
    return DINOv2Model("dinov2_vits14", num_classes)


def dinov2_base(num_classes=1):
    """DINOv2 Base (ViT-B/14) - 768 dim"""
    return DINOv2Model("dinov2_vitb14", num_classes)


def dinov2_large(num_classes=1):
    """DINOv2 Large (ViT-L/14) - 1024 dim, recommended"""
    return DINOv2Model("dinov2_vitl14", num_classes)


def dinov2_giant(num_classes=1):
    """DINOv2 Giant (ViT-G/14) - 1536 dim, best but slowest"""
    return DINOv2Model("dinov2_vitg14", num_classes)


# Quick test
if __name__ == "__main__":
    # Test model loading
    print("Testing DINOv2 model loading...")
    
    # Using small model - suitable for M4 Mac
    model = DINOv2Model("dinov2_vits14", num_classes=1)
    model.eval()
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 224, 224)
    
    with torch.no_grad():
        # Test classification output
        output = model(dummy_input)
        print(f"Classification output shape: {output.shape}")  # Should be (2, 1)
        
        # Test feature output
        features = model(dummy_input, return_feature=True)
        print(f"Feature output shape: {features.shape}")  # Should be (2, 384) for small
    
    print("✓ DINOv2 model test passed!")