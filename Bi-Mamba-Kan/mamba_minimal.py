import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return output * self.weight

class MambaBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: str = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        dropout: float = 0.0,
        bias: bool = False,
        use_fast_path: bool = True,  # Ignored in pure PyTorch version
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)

        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )

        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False
        )
        
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # Initialize special parameters (A, D)
        # S4D real initialization
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Initialize dt_proj
        dt_init_std = self.dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def ssm(self, x):
        """
        Runs the SSM.
        x: (batch, seq_len, d_inner)
        """
        (b, l, d) = x.shape
        
        # 1. Project x to get input-dependent parameters (dt, B, C)
        x_dbl = self.x_proj(x)  # (b, l, dt_rank + 2*d_state)
        
        # Split into dt, B, C
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        
        dt = self.dt_proj(dt) # (b, l, d_inner)
        dt = F.softplus(dt) # Ensure positive delta
        
        # Discretize A and B
        # A_log is (d_inner, d_state)
        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)
        
        # --- OPTIMIZED: Vectorized Pre-computation ---
        # dA = exp(dt * A)
        # dA shape: (b, l, d_inner, d_state)
        dA_all = torch.exp(A.view(1, 1, self.d_inner, self.d_state) * dt.unsqueeze(-1))
        
        # dB = dt * B
        # dB shape: (b, l, d_inner, d_state)
        dB_all = dt.unsqueeze(-1) * B.unsqueeze(2) 
        
        ys = []
        h = torch.zeros(b, self.d_inner, self.d_state, device=x.device)
        
        for i in range(l):
            # State update
            # h_t = dA * h_{t-1} + dB * x_t
            # dA_all[:, i] shape: (b, d_inner, d_state)
            # dB_all[:, i] shape (b, d_inner, d_state)
            h = h * dA_all[:, i] + dB_all[:, i] * x[:, i].unsqueeze(-1)
            
            # Output
            # y_t = C * h_t
            # C[:, i] shape: (b, d_state)
            y_i = torch.sum(h * C[:, i].unsqueeze(1), dim=-1) # (b, d_inner)
            ys.append(y_i)
            
        y = torch.stack(ys, dim=1) # (b, l, d_inner)
        
        # Add residual connection D * x
        y = y + x * self.D
        
        return y

    def forward(self, x):
        batch, seq_len, dim = x.shape
        
        # 1. Project inputs
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        
        # 2. Conv1d
        x = x.transpose(1, 2)
        x = self.conv1d(x)[:, :, :seq_len]
        x = x.transpose(1, 2)
        
        # 3. Activation
        x = F.silu(x)
        
        # 4. SSM
        y = self.ssm(x)
        
        # 5. Gating
        y = y * F.silu(z)
        
        # 6. Output Project
        out = self.out_proj(y)
        return self.dropout(out)
