import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_adj


class GKDStudent(nn.Module):
    """
    Geometric Knowledge Distillation (GKD) Student Model.
    Lightweight student that mimics cgcn structure but uses sparse graph.
    
    Based on GKD paper: "Geometric Knowledge Distillation: Topology Compression for Graph Neural Networks"
    
    Input:  X ∈ [B, 1, N, T]
    Output: preds ∈ [B, N]
    """
    
    def __init__(self, num_nodes, input_len, sketch_idx, edge_index_sparse=None, edge_weight_sparse=None, 
                 hidden_dim=16, num_layers=3, kernel_size=6, dropout=0.0):
        """
        Args:
            num_nodes: Number of nodes
            input_len: Input sequence length
            sketch_idx: Graph sketch indices [N, K] - K neighbors per node
            edge_index_sparse: (Deprecated, kept for compatibility) Sparse edge index [2, E_sparse]
            edge_weight_sparse: (Deprecated, kept for compatibility) Optional edge weights
            hidden_dim: Hidden dimension (smaller than teacher)
            num_layers: Number of layers
            kernel_size: Convolution kernel size
            dropout: Dropout rate
        """
        super(GKDStudent, self).__init__()
        
        self.num_nodes = num_nodes
        self.input_len = input_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.kernel_size = kernel_size
        self.dropout = dropout
        
        # Register graph sketch
        self.register_buffer('sketch_idx', sketch_idx)  # [N, K]
        
        # Learnable graph mixing weight
        self.alpha = nn.Parameter(torch.tensor(0.5))
        
        # Start convolution
        self.start_conv = nn.Conv2d(
            in_channels=1, 
            out_channels=hidden_dim, 
            kernel_size=(1, 1)
        )
        
        # Temporal convolutions (lighter than teacher)
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.norm = nn.ModuleList()
        
        for i in range(1, num_layers + 1):
            # Dilated temporal convolutions (simplified)
            self.filter_convs.append(
                nn.Conv2d(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    kernel_size=(1, kernel_size),
                    dilation=2 ** (i - 1),
                    padding=(0, (kernel_size - 1) * 2 ** (i - 1) // 2)
                )
            )
            self.gate_convs.append(
                nn.Conv2d(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    kernel_size=(1, kernel_size),
                    dilation=2 ** (i - 1),
                    padding=(0, (kernel_size - 1) * 2 ** (i - 1) // 2)
                )
            )
            
            # Residual and skip connections
            self.residual_convs.append(
                nn.Conv2d(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    kernel_size=(1, 1)
                )
            )
            self.skip_convs.append(
                nn.Conv2d(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    kernel_size=(1, 1)
                )
            )
            
            # Normalization
            self.norm.append(nn.BatchNorm2d(hidden_dim))
        
        # Skip connection initialization
        self.skip0 = nn.Conv2d(
            in_channels=1,
            out_channels=hidden_dim,
            kernel_size=(1, 1)
        )
        self.skipE = nn.Conv2d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=(1, 1)
        )
        
        # Output head
        self.end_conv_1 = nn.Conv2d(
            in_channels=hidden_dim,
            out_channels=hidden_dim * 2,
            kernel_size=(1, 1)
        )
        self.end_conv_2 = nn.Conv2d(
            in_channels=hidden_dim * 2,
            out_channels=1,
            kernel_size=(1, 1)
        )
        
        self.receptive_field = num_layers * (kernel_size - 1) + 1
    
    def forward(self, X, return_intermediate=False):
        """
        Forward pass.
        
        Args:
            X: Input tensor [B, 1, N, T]
            return_intermediate: If True, return intermediate features for distillation
            
        Returns:
            If return_intermediate=False: output [B, N]
            If return_intermediate=True: (output, intermediate_features_list)
                where intermediate_features_list contains features after each GCN layer
        """
        seq_len = X.size(3)
        
        if seq_len < self.receptive_field:
            X = F.pad(X, (self.receptive_field - seq_len, 0, 0, 0))
        
        x = self.start_conv(X)
        skip = self.skip0(F.dropout(X, self.dropout, training=self.training))
        
        intermediate_features = []
        
        for i in range(self.num_layers):
            residual = x
            
            # Temporal convolution
            filter = self.filter_convs[i](x)
            filter = torch.tanh(filter)
            gate = self.gate_convs[i](x)
            gate = torch.sigmoid(gate)
            x = filter * gate
            x = F.dropout(x, self.dropout, training=self.training)
            
            # Skip connection
            s = self.skip_convs[i](x)
            # Slice skip to match temporal dimension of s (due to dilated convolution reducing temporal dim)
            skip = s + skip[:, :, :, -s.size(3):]
            
            # ---- Approximation process: Graph Sketch Diffusion ----
            # Permute to [B, T, N, C] for processing
            x_perm = x.permute(0, 3, 2, 1)  # [B, T, N, C]
            B, T, N, C = x_perm.shape
            
            # Collapse temporal dimension (like teacher does time mixing)
            x_b = x_perm.mean(dim=1)  # [B, N, C]
            
            # Sketch-based neighbor diffusion
            neighbors = x_b[:, self.sketch_idx, :]  # [B, N, K, C]
            neighbors_mean = neighbors.mean(dim=2)   # [B, N, C]
            
            # Approximate the teacher's diffusion structure
            x_b = self.alpha * x_b + (1 - self.alpha) * neighbors_mean  # [B, N, C]
            
            # Store intermediate features for distillation
            if return_intermediate:
                intermediate_features.append(x_b)
            
            # Prepare for residual connection (broadcasting)
            # x_b is [B, N, C]. Permute to [B, C, N] and add singleton dim for time -> [B, C, N, 1]
            x_mixed = x_b.permute(0, 2, 1).unsqueeze(-1)
            
            # Residual connection (broadcasting x_mixed over time dimension)
            x = x_mixed + residual[:, :, :, -x.size(3):]
            
            # Normalization
            x = self.norm[i](x)
        
        # Final output
        # Slice skip to match temporal dimension of x
        skip = self.skipE(x) + skip[:, :, :, -x.size(3):]
        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)
        
        # Output: [B, 1, N, T] -> [B, N]
        # Remove channel dimension and temporal dimension
        x = x.squeeze(1)  # [B, N, T]
        # Take the last time step (or average if needed)
        output = x[:, :, -1]  # [B, N] - take last time step
        
        if return_intermediate:
            return output, intermediate_features
        else:
            return output

