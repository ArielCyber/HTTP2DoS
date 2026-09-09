"""
Latent-Trajectory Anomaly Scoring for detecting system-level mode changes.

This method addresses cases where reconstruction-based methods fail because
anomalies preserve local smoothness but deviate in temporal latent dynamics.
"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from scipy.linalg import pinv


def extract_latent_embeddings(teacher, X, device, layer_idx=-1):
    """
    Extract latent embeddings from teacher model at a specific layer.
    
    Args:
        teacher: cgcn teacher model
        X: Input tensor [B, 1, N, T]
        device: Device
        layer_idx: Which GCN layer to extract from (-1 = last layer)
    
    Returns:
        latent_embeddings: [B, N, C] tensor of latent representations
    """
    teacher.eval()
    
    with torch.no_grad():
        seq_len = X.size(3)
        
        # Pad input
        if hasattr(teacher, 'receptive_field'):
            X = F.pad(X, (teacher.receptive_field - teacher.seq_length, 0, 0, 0))
        
        if not teacher.complex_mode:
            x = teacher.start_conv(X)
            
            for i in range(teacher.layers):
                residual = x
                filter = teacher.filter_convs[i](x)
                filter = torch.tanh(filter)
                gate = teacher.gate_convs[i](x)
                gate = torch.sigmoid(gate)
                x = filter * gate
                x = F.dropout(x, teacher.dropout, training=False)
                
                if teacher.gcn_true:
                    x_perm = x.permute(0, 3, 2, 1)  # [B, T, N, C]
                    B, T, N, C = x_perm.shape
                    x_flat = x_perm.contiguous().view(B * T, N, C)
                    x_gcn = teacher.gcn[i](x_flat, teacher.edge_index, teacher.edge_weight)
                    x_gcn = x_gcn.view(B, T, N, C)
                    x = x_gcn.permute(0, 3, 2, 1)
                    
                    # Extract latent embedding at this layer
                    if i == (teacher.layers - 1) if layer_idx == -1 else (i == layer_idx):
                        # Average over time dimension: [B, T, N, C] -> [B, N, C]
                        latent = x_gcn.mean(dim=1)  # [B, N, C]
                        return latent.cpu().numpy()
                else:
                    x = teacher.residual_convs[i](x)
                
                x = x + residual[:, :, :, -x.size(3):]
                x = teacher.norm[i](x, teacher.idx)
            
            # If no GCN layers or extraction didn't happen, use final representation
            skip = teacher.skipE(x) + teacher.skip0(F.dropout(X, teacher.dropout, training=False))
            x = F.relu(skip)
            x = F.relu(teacher.end_conv_1(x))
            # Extract before final output
            latent = x.squeeze(1).mean(dim=-1)  # [B, N, C] approximate
            return latent.cpu().numpy()
        else:
            # Complex mode - extract from real/imag components
            from src.cgcn import _complex_conv2d
            
            x_r = teacher.start_conv(X)
            x_i = torch.zeros_like(x_r)
            
            # Complex skip initialization
            skip_r, skip_i = _complex_conv2d(
                F.dropout(X, teacher.dropout, training=False),
                torch.zeros_like(X),
                teacher.skip0_r,
                teacher.skip0_i,
            )
            
            for i in range(teacher.layers):
                residual_r, residual_i = x_r, x_i
                
                # Complex convolution for filter and gate
                fr, fi = _complex_conv2d(
                    x_r, x_i, teacher.filter_convs_r[i], teacher.filter_convs_i[i]
                )
                gr, gi = _complex_conv2d(
                    x_r, x_i, teacher.gate_convs_r[i], teacher.gate_convs_i[i]
                )
                
                # Complex activation: apply tanh to magnitude, preserve phase
                f_mag = torch.sqrt(fr.pow(2) + fi.pow(2) + 1e-8)
                f_phase = torch.atan2(fi, fr)
                fr = torch.tanh(f_mag) * torch.cos(f_phase)
                fi = torch.tanh(f_mag) * torch.sin(f_phase)
                
                # Gate magnitude (sigmoid of magnitude)
                g_mag = torch.sigmoid(torch.sqrt(gr.pow(2) + gi.pow(2) + 1e-8))
                x_r = fr * g_mag
                x_i = fi * g_mag
                x_r = F.dropout(x_r, teacher.dropout, training=False)
                x_i = F.dropout(x_i, teacher.dropout, training=False)
                
                # Skip connection accumulation
                s_r, s_i = _complex_conv2d(
                    x_r, x_i, teacher.skip_convs_r[i], teacher.skip_convs_i[i]
                )
                skip_r = skip_r + s_r
                skip_i = skip_i + s_i
                
                if teacher.gcn_true:
                    # Prepare shape [B, T, N, C] for GCNs (matching forward pass)
                    xr_perm = x_r.permute(0, 3, 2, 1)  # [B, T, N, C]
                    xi_perm = x_i.permute(0, 3, 2, 1)
                    
                    # GCN expects [B, T, N, C] shape directly (not flattened)
                    x_r_gcn, x_i_gcn = teacher.gcn[i](
                        xr_perm, xi_perm, teacher.edge_index, teacher.edge_weight
                    )
                    
                    # Permute back to [B, C, N, T]
                    x_r = x_r_gcn.permute(0, 3, 2, 1)
                    x_i = x_i_gcn.permute(0, 3, 2, 1)
                    
                    # Extract latent embedding at this layer
                    if i == (teacher.layers - 1) if layer_idx == -1 else (i == layer_idx):
                        # Combine real and imaginary: use magnitude
                        latent_r = x_r_gcn.mean(dim=1)  # [B, N, C]
                        latent_i = x_i_gcn.mean(dim=1)  # [B, N, C]
                        latent = torch.sqrt(latent_r.pow(2) + latent_i.pow(2) + 1e-8)
                        return latent.cpu().numpy()
                
                # Residual connection
                x_r = x_r + residual_r[:, :, :, -x_r.size(3):]
                x_i = x_i + residual_i[:, :, :, -x_i.size(3):]
                x_r = teacher.norm[i](x_r, teacher.idx)
                x_i = teacher.norm[i](x_i, teacher.idx)
            
            # Final skip connection
            t_r, t_i = _complex_conv2d(x_r, x_i, teacher.skipE_r, teacher.skipE_i)
            skip_r = skip_r + t_r
            skip_i = skip_i + t_i
            
            # Recombine real and imaginary (matching cgcn logic)
            if teacher.recombine_mode == "concat":
                # Check if end_conv_1 expects concatenated channels
                if hasattr(teacher, 'end_conv_1') and teacher.end_conv_1.in_channels == 2 * teacher.skip_channels:
                    skip_combined = torch.cat([skip_r, skip_i], dim=1)
                else:
                    skip_combined = torch.sqrt(skip_r.pow(2) + skip_i.pow(2) + 1e-8)
            else:
                skip_combined = torch.sqrt(skip_r.pow(2) + skip_i.pow(2) + 1e-8)
            
            x = F.relu(skip_combined)
            x = F.relu(teacher.end_conv_1(x))
            # Extract before final output: [B, C, N, T] -> [B, N, C]
            latent = x.squeeze(1).mean(dim=-1)  # Average over time
            return latent.cpu().numpy()


def construct_trajectory_windows(latent_embeddings, window_size=5):
    """
    Construct temporal windows of latent embeddings.
    
    Args:
        latent_embeddings: [T, N, C] array of latent embeddings over time
        window_size: Size of temporal window (H+1 in the paper)
    
    Returns:
        trajectories: [T-H, (H+1)*N*C] array of flattened trajectory windows
    """
    T, N, C = latent_embeddings.shape
    trajectories = []
    
    for t in range(T - window_size + 1):
        window = latent_embeddings[t:t+window_size, :, :]  # [H+1, N, C]
        trajectory = window.flatten()  # [(H+1)*N*C]
        trajectories.append(trajectory)
    
    if len(trajectories) == 0:
        # If window_size > T, return single trajectory
        trajectory = latent_embeddings.flatten()
        return np.array([trajectory])
    
    return np.array(trajectories)


def learn_normal_latent_dynamics(val_trajectories, shrinkage=True):
    """
    Learn normal latent dynamics from validation trajectories using multivariate Gaussian.
    
    Args:
        val_trajectories: [T_val, D] array of validation trajectory windows
        shrinkage: If True, use Ledoit-Wolf shrinkage for covariance estimation
    
    Returns:
        mu: Mean vector [D]
        sigma_inv: Inverse covariance matrix [D, D]
        sigma: Covariance matrix [D, D] (for debugging)
    """
    mu = np.mean(val_trajectories, axis=0)
    
    if shrinkage:
        # Use Ledoit-Wolf shrinkage for stable covariance estimation
        lw = LedoitWolf()
        lw.fit(val_trajectories)
        sigma = lw.covariance_
    else:
        sigma = np.cov(val_trajectories.T)
    
    # Compute inverse covariance with regularization for numerical stability
    epsilon = 1e-6
    sigma_reg = sigma + epsilon * np.eye(sigma.shape[0])
    
    try:
        sigma_inv = np.linalg.inv(sigma_reg)
    except np.linalg.LinAlgError:
        # Fallback to pseudo-inverse if singular
        sigma_inv = pinv(sigma_reg)
    
    return mu, sigma_inv, sigma


def score_latent_trajectories(test_trajectories, mu, sigma_inv):
    """
    Score test trajectories using Mahalanobis distance.
    
    Args:
        test_trajectories: [T_test, D] array of test trajectory windows
        mu: Mean vector [D] from normal dynamics
        sigma_inv: Inverse covariance matrix [D, D] from normal dynamics
    
    Returns:
        scores: [T_test] array of anomaly scores (Mahalanobis distances)
    """
    scores = []
    
    for trajectory in test_trajectories:
        diff = trajectory - mu
        # Mahalanobis distance: sqrt((x - mu)^T * Sigma^-1 * (x - mu))
        mahalanobis_dist = np.sqrt(np.dot(np.dot(diff, sigma_inv), diff))
        scores.append(mahalanobis_dist)
    
    return np.array(scores)


def compute_latent_trajectory_scores(
    teacher_model,
    val_dataloader,
    test_dataloader,
    device,
    window_size=5,
    layer_idx=-1,
    shrinkage=True,
):
    """
    Main function to compute latent-trajectory anomaly scores.
    
    Args:
        teacher_model: Trained cgcn teacher model
        val_dataloader: Validation dataloader (for learning normal dynamics)
        test_dataloader: Test dataloader (for scoring)
        device: Device
        window_size: Size of temporal window for trajectory construction
        layer_idx: Which layer to extract latent embeddings from (-1 = last)
        shrinkage: Use shrinkage for covariance estimation
    
    Returns:
        test_scores: [T_test] array of anomaly scores
        val_scores: [T_val] array of validation scores (for thresholding)
    """
    print("Extracting latent embeddings from validation set...")
    val_latents = []
    
    teacher_model.eval()
    with torch.no_grad():
        for X, Y in val_dataloader:
            X = X.to(device, dtype=torch.float).unsqueeze(1)  # [B, 1, N, T]
            latent_batch = extract_latent_embeddings(teacher_model, X, device, layer_idx)
            val_latents.append(latent_batch)
    
    val_latents = np.concatenate(val_latents, axis=0)  # [T_val, N, C]
    
    print("Extracting latent embeddings from test set...")
    test_latents = []
    
    with torch.no_grad():
        for X, Y in test_dataloader:
            X = X.to(device, dtype=torch.float).unsqueeze(1)  # [B, 1, N, T]
            latent_batch = extract_latent_embeddings(teacher_model, X, device, layer_idx)
            test_latents.append(latent_batch)
    
    test_latents = np.concatenate(test_latents, axis=0)  # [T_test, N, C]
    
    print("Constructing trajectory windows...")
    val_trajectories = construct_trajectory_windows(val_latents, window_size)
    test_trajectories = construct_trajectory_windows(test_latents, window_size)
    
    print(f"Validation trajectories: {val_trajectories.shape}")
    print(f"Test trajectories: {test_trajectories.shape}")
    
    print("Learning normal latent dynamics from validation set...")
    mu, sigma_inv, sigma = learn_normal_latent_dynamics(val_trajectories, shrinkage)
    
    print(f"Learned normal dynamics: mu shape={mu.shape}, sigma shape={sigma.shape}")
    
    print("Scoring test trajectories...")
    test_scores = score_latent_trajectories(test_trajectories, mu, sigma_inv)
    val_scores = score_latent_trajectories(val_trajectories, mu, sigma_inv)
    
    # Align scores with original sequence length (pad if needed)
    # Since we lose window_size-1 samples, pad with first/last score
    if len(test_scores) < len(test_latents):
        padding = len(test_latents) - len(test_scores)
        test_scores = np.concatenate([test_scores[:1].repeat(padding//2), 
                                      test_scores, 
                                      test_scores[-1:].repeat(padding - padding//2)])
    
    if len(val_scores) < len(val_latents):
        padding = len(val_latents) - len(val_scores)
        val_scores = np.concatenate([val_scores[:1].repeat(padding//2), 
                                     val_scores, 
                                     val_scores[-1:].repeat(padding - padding//2)])
    
    return test_scores, val_scores

