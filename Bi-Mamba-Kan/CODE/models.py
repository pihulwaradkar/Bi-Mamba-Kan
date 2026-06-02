import torch
from torch import nn
import math
# Import KAN (from your previous setup) and the new Mamba
from kan_layer import KANLinear
from mamba_minimal import MambaBlock, RMSNorm 

# --- Attention Blocks (Keep as is) ---
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
           
        self.fc = nn.Sequential(nn.Conv1d(in_planes, in_planes // 16, 1, bias=False),
                               nn.ReLU(),
                               nn.Conv1d(in_planes // 16, in_planes, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv1d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class CBAM(nn.Module):
    def __init__(self, planes):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(planes)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = self.ca(x) * x
        x = self.sa(x) * x
        return x

class SEBasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None, reduction=4):
        super(SEBasicBlock, self).__init__()
        self.conv1 = nn.Conv1d(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(planes, planes, 1)
        self.bn2 = nn.BatchNorm1d(planes)
        self.cbam = CBAM(planes) # Using CBAM
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.cbam(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out

# --- NEW: Bi-directional Mamba Block ---
class BiMambaBlock(nn.Module):
    """
    Bidirectional Mamba Encoder.
    Processes the sequence forward and backward using Mamba blocks 
    and fuses the results.
    """
    def __init__(self, d_model, d_state=16, dropout=0.1):
        super().__init__()
        # Forward Mamba Branch
        self.forward_mamba = MambaBlock(d_model=d_model, d_state=d_state, dropout=dropout)
        # Backward Mamba Branch
        self.backward_mamba = MambaBlock(d_model=d_model, d_state=d_state, dropout=dropout)
        
        self.norm = RMSNorm(d_model)

    def forward(self, x):
        # x: (Batch, SeqLen, Dim)
        
        # 1. Forward Pass
        x_fwd = self.forward_mamba(x)
        
        # 2. Backward Pass (Flip -> Mamba -> Flip)
        x_rev = torch.flip(x, dims=[1])
        x_bwd = self.backward_mamba(x_rev)
        x_bwd = torch.flip(x_bwd, dims=[1])
        
        # 3. Fuse (Addition + Normalization)
        # Note: You can also use Concatenation, but Addition preserves dimension size
        out = self.norm(x_fwd + x_bwd)
        
        return out

# --- MAIN MODEL ---
class ecgTransForm(nn.Module):
    def __init__(self, configs, hparams):
        super(ecgTransForm, self).__init__()

        # 1. Multi-scale Convolution Front-end (Keep this)
        filter_sizes = [5, 9, 11]
        self.conv1 = nn.Conv1d(configs.input_channels, configs.mid_channels, kernel_size=filter_sizes[0], stride=configs.stride, padding=(filter_sizes[0] // 2))
        self.conv2 = nn.Conv1d(configs.input_channels, configs.mid_channels, kernel_size=filter_sizes[1], stride=configs.stride, padding=(filter_sizes[1] // 2))
        self.conv3 = nn.Conv1d(configs.input_channels, configs.mid_channels, kernel_size=filter_sizes[2], stride=configs.stride, padding=(filter_sizes[2] // 2))

        self.bn = nn.BatchNorm1d(configs.mid_channels)
        self.relu = nn.ReLU()
        self.mp = nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        self.do = nn.Dropout(configs.dropout)

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(configs.mid_channels, configs.mid_channels * 2, kernel_size=8, stride=1, padding=4),
            nn.BatchNorm1d(configs.mid_channels * 2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv1d(configs.mid_channels * 2, configs.final_out_channels, kernel_size=8, stride=1, padding=4),
            nn.BatchNorm1d(configs.final_out_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )
        
        self.inplanes = configs.final_out_channels
        self.crm = self._make_layer(SEBasicBlock, configs.final_out_channels, 3)

        # 2. Projection to Mamba Dimension
        self.trans_proj = nn.Linear(configs.final_out_channels, configs.trans_dim)
        
        # 3. Bi-Directional Mamba Layers (Replaces Transformer)
        # Stacking 2 BiMamba blocks for deep temporal modeling
        self.mamba_layers = nn.ModuleList([
            BiMambaBlock(d_model=configs.trans_dim, dropout=configs.dropout)
            for _ in range(2) 
        ])

        self.aap = nn.AdaptiveAvgPool1d(1)
        
        # 4. KAN Classifier (Keep this from previous step)
        feature_dim = hparams["feature_dim"] if isinstance(hparams, dict) else hparams.train_params["feature_dim"]
        self.clf = KANLinear(feature_dim, configs.num_classes, grid_size=5, spline_order=3)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes * block.expansion),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x_in):
        # --- Spatial Feature Extraction ---
        x1 = self.conv1(x_in)
        x2 = self.conv2(x_in)
        x3 = self.conv3(x_in)
        x_concat = torch.mean(torch.stack([x1, x2, x3], 2), 2)
        x_concat = self.do(self.mp(self.relu(self.bn(x_concat))))
        x = self.conv_block2(x_concat)
        x = self.conv_block3(x)
        x = self.crm(x) # CBAM

        # --- Temporal Feature Extraction (Mamba) ---
        # Reshape for Mamba: (Batch, Channels, Length) -> (Batch, Length, Channels)
        x = x.transpose(1, 2)
        x = self.trans_proj(x) # Project to dimension
        
        # Apply Bi-Mamba Layers
        # We add residual connections between Mamba blocks
        for layer in self.mamba_layers:
            x = x + layer(x)

        # --- Classification (KAN) ---
        x = x.transpose(1, 2) # Back to (Batch, Channels, Length)
        x = self.aap(x)
        x_flat = x.reshape(x.shape[0], -1)
        x_out = self.clf(x_flat)
        return x_out
    
    def extract_features(self, x_in):
        """Feature extraction for visualization"""
        x1 = self.conv1(x_in)
        x2 = self.conv2(x_in)
        x3 = self.conv3(x_in)
        x_concat = torch.mean(torch.stack([x1, x2, x3], 2), 2)
        x_concat = self.do(self.mp(self.relu(self.bn(x_concat))))
        x = self.conv_block2(x_concat)
        x = self.conv_block3(x)
        x = self.crm(x)

        x = x.transpose(1, 2)
        x = self.trans_proj(x)
        
        for layer in self.mamba_layers:
            x = x + layer(x)
            
        x = x.transpose(1, 2)
        x = self.aap(x)
        x_flat = x.reshape(x.shape[0], -1)
        return x_flat
