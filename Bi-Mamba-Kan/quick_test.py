"""
Quick test to verify the models work
"""
import sys
sys.path.insert(0, 'CODE')

import torch
from mamba_minimal import RMSNorm, MambaBlock
from models import BiMambaBlock, ecgTransForm

print("Testing Mamba components...")

# Test 1: RMSNorm
norm = RMSNorm(64)
x = torch.randn(2, 10, 64)
out = norm(x)
print(f"✓ RMSNorm: {x.shape} -> {out.shape}")

# Test 2: MambaBlock
mamba = MambaBlock(64)
out = mamba(x)
print(f"✓ MambaBlock: {x.shape} -> {out.shape}")

# Test 3: BiMambaBlock
bi_mamba = BiMambaBlock(64)
out = bi_mamba(x)
print(f"✓ BiMambaBlock: {x.shape} -> {out.shape}")

# Test 4: ecgTransForm
class Config:
    input_channels = 1
    mid_channels = 32
    final_out_channels = 64
    trans_dim = 64
    num_heads = 4
    num_classes = 5
    stride = 1
    dropout = 0.1

model = ecgTransForm(Config(), {"feature_dim": 64})
x_ecg = torch.randn(2, 1, 187)
out = model(x_ecg)
print(f"✓ ecgTransForm: {x_ecg.shape} -> {out.shape}")

# Test 5: Explainability
from explainability import GradCAM1D, compute_saliency_map

model.eval()
grad_cam = GradCAM1D(model, model.crm[-1])
x_test = torch.randn(1, 1, 187)
heatmap = grad_cam.generate(x_test)
grad_cam.remove_hooks()
print(f"✓ GradCAM: Generated heatmap of shape {heatmap.shape}")

saliency = compute_saliency_map(model, x_test)
print(f"✓ Saliency: Generated saliency map of shape {saliency.shape}")

print("\n✓✓✓ ALL TESTS PASSED! ✓✓✓")
