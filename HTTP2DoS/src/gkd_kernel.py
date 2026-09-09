import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuralHeatKernel(nn.Module):
    """
    Neural Heat Kernel (NHK) for Geometric Knowledge Distillation.
    Based on GKD paper: "Geometric Knowledge Distillation: Topology Compression for Graph Neural Networks"
    
    Computes kernel matrices from hidden representations to capture geometric properties.
    """
    
    def __init__(self, hidden_channels, kernel_type='sigmoid', t=1.0, ker_norm=True):
        """
        Args:
            hidden_channels: Dimension of hidden representations
            kernel_type: 'sigmoid' or 'gaussian'
            t: Temperature parameter for gaussian kernel
            ker_norm: Whether to normalize kernel matrices
        """
        super(NeuralHeatKernel, self).__init__()
        self.hidden_channels = hidden_channels
        self.kernel_type = kernel_type
        self.t = t
        self.ker_norm = ker_norm
        
    def normalize(self, mat):
        """Normalize kernel matrix by its diagonal."""
        norm = mat.diagonal().sqrt()
        norm_mat = torch.outer(norm, norm)
        # Avoid division by zero
        norm_mat = torch.clamp(norm_mat, min=1e-8)
        mat = mat / norm_mat
        return mat
    
    def forward(self, x, y):
        """
        Compute kernel matrix between x and y.
        
        Args:
            x: [N, D] or [B, N, D] tensor
            y: [N, D] or [B, N, D] tensor (same shape as x)
            
        Returns:
            kernel_matrix: [N, N] or [B, N, N] kernel matrix
        """
        # Handle batch dimension
        if x.dim() == 3:
            # Batch mode: [B, N, D]
            B, N, D = x.shape
            
            # Compute kernel for each batch sample separately
            batch_kernels = []
            for b in range(B):
                x_b = x[b]  # [N, D]
                y_b = y[b]  # [N, D]
                
                if self.kernel_type == 'sigmoid':
                    # Tanh-based kernel: tanh(x @ y^T)
                    mat_b = torch.tanh(x_b @ y_b.transpose(-1, -2))  # [N, N]
                elif self.kernel_type == 'gaussian':
                    # Gaussian RBF kernel: exp(-||x-y||^2 / t)
                    dist = torch.cdist(x_b, y_b, p=2) ** 2  # [N, N]
                    mat_b = torch.exp(-dist / self.t)
                else:
                    raise ValueError(f"Unknown kernel type: {self.kernel_type}")
                
                if self.ker_norm:
                    mat_b = self.normalize(mat_b)
                
                batch_kernels.append(mat_b)
            
            mat = torch.stack(batch_kernels)  # [B, N, N]
        else:
            # Single sample: [N, D]
            if self.kernel_type == 'sigmoid':
                mat = torch.tanh(x @ y.transpose(-1, -2))
            elif self.kernel_type == 'gaussian':
                dist = torch.cdist(x, y, p=2) ** 2
                mat = torch.exp(-dist / self.t)
            else:
                raise ValueError(f"Unknown kernel type: {self.kernel_type}")
            
            if self.ker_norm:
                mat = self.normalize(mat)
        
        return mat
    
    def dist_loss(self, mt, ms, A=None, delta=1.0):
        """
        Compute distillation loss between teacher and student kernel matrices.
        
        Args:
            mt: Teacher kernel matrix [N, N] or [B, N, N]
            ms: Student kernel matrix [N, N] or [B, N, N]
            A: Adjacency matrix for weighting (optional) [N, N]
            delta: Weighting factor for non-adjacent pairs (default: 1.0)
            
        Returns:
            loss: Scalar loss value
        """
        if A is None or delta == 1.0:
            # Simple MSE loss
            return F.mse_loss(ms, mt.detach(), reduction='sum')
        else:
            # Weighted MSE loss based on adjacency
            mse_per_element = F.mse_loss(ms, mt.detach(), reduction='none')
            # Weight matrix: A for adjacent pairs, delta for non-adjacent
            weight_matrix = A + (1 - A) * delta
            weighted_loss = (mse_per_element * weight_matrix).sum()
            return weighted_loss

