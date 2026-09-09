import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from src.gkd_kernel import NeuralHeatKernel
from src.cgcn import _complex_conv2d
import logging

# Basic logger setup (only if root not configured)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
logger = logging.getLogger(__name__)


def extract_teacher_intermediate_features(teacher, X, device):
    """
    Extract intermediate features from teacher cgcn at each GCN layer.
    
    Args:
        teacher: cgcn teacher model
        X: Input tensor [B, 1, N, T]
        device: Device
        
    Returns:
        intermediate_features: List of [B, N, C] tensors, one per layer
        teacher_output: Final teacher output [B, N]
    """
    teacher.eval()
    intermediate_features = []
    
    with torch.no_grad():
        seq_len = X.size(3)
        if teacher.seq_length < teacher.receptive_field:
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
                    # GCN expects edge_weight, use teacher's edge_weight
                    x_gcn = teacher.gcn[i](x_flat, teacher.edge_index, teacher.edge_weight)
                    x_gcn = x_gcn.view(B, T, N, C)
                    x = x_gcn.permute(0, 3, 2, 1)
                    
                    # Extract intermediate feature: average over time
                    h_intermediate = x.mean(dim=3).permute(0, 2, 1)  # [B, N, C]
                    intermediate_features.append(h_intermediate)
                else:
                    x = teacher.residual_convs[i](x)
                
                x = x + residual[:, :, :, -x.size(3):]
                x = teacher.norm[i](x, teacher.idx)
            
            skip = teacher.skipE(x) + teacher.skip0(F.dropout(X, teacher.dropout, training=False))
            x = F.relu(skip)
            x = F.relu(teacher.end_conv_1(x))
            x = teacher.end_conv_2(x)
            teacher_output = x.squeeze(1).squeeze(-1)  # [B, N]
        else:
            # Complex mode - use magnitude
            x_r = teacher.start_conv(X)
            x_i = torch.zeros_like(x_r)
            # Complex skip initialization from input (imag part is zero)
            skip_r, skip_i = _complex_conv2d(
                F.dropout(X, teacher.dropout, training=False),
                torch.zeros_like(X),
                teacher.skip0_r,
                teacher.skip0_i,
            )
            
            for i in range(teacher.layers):
                residual_r, residual_i = x_r, x_i
                fr, fi = _complex_conv2d(
                    x_r, x_i, teacher.filter_convs_r[i], teacher.filter_convs_i[i]
                )
                gr, gi = _complex_conv2d(
                    x_r, x_i, teacher.gate_convs_r[i], teacher.gate_convs_i[i]
                )
                
                f_mag = torch.sqrt(fr.pow(2) + fi.pow(2) + 1e-8)
                f_phase = torch.atan2(fi, fr)
                fr = torch.tanh(f_mag) * torch.cos(f_phase)
                fi = torch.tanh(f_mag) * torch.sin(f_phase)
                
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
                    # Prepare shape [B, T, N, C] for ComplexGCN (same as cgcn forward)
                    xr_perm = x_r.permute(0, 3, 2, 1)  # [B, T, N, C]
                    xi_perm = x_i.permute(0, 3, 2, 1)  # [B, T, N, C]
                    yr, yi = teacher.gcn[i](xr_perm, xi_perm, teacher.edge_index, teacher.edge_weight)
                    x_r = yr.permute(0, 3, 2, 1)  # Back to [B, C, N, T]
                    x_i = yi.permute(0, 3, 2, 1)  # Back to [B, C, N, T]
                    
                    # Extract intermediate feature: magnitude, average over time
                    h_mag = torch.sqrt(x_r.pow(2) + x_i.pow(2) + 1e-8)
                    h_intermediate = h_mag.mean(dim=3).permute(0, 2, 1)  # [B, N, C]
                    intermediate_features.append(h_intermediate)
                else:
                    x_r, x_i = _complex_conv2d(
                        x_r, x_i, teacher.residual_convs_r[i], teacher.residual_convs_i[i]
                    )
                
                x_r = x_r + residual_r[:, :, :, -x_r.size(3):]
                x_i = x_i + residual_i[:, :, :, -x_i.size(3):]
                x_r = teacher.norm[i](x_r, teacher.idx)
                x_i = teacher.norm[i](x_i, teacher.idx)
            
            # Final output
            skip_r, skip_i = _complex_conv2d(
                F.dropout(X, teacher.dropout, training=False),
                torch.zeros_like(X),
                teacher.skip0_r, teacher.skip0_i
            )
            # Add skipE output
            t_r, t_i = _complex_conv2d(x_r, x_i, teacher.skipE_r, teacher.skipE_i)
            skip_r = skip_r + t_r
            skip_i = skip_i + t_i
            
            # Recombine real and imaginary (matching cgcn logic)
            if teacher.recombine_mode == "concat":
                # Check if end_conv_1 expects concatenated channels
                if teacher.end_conv_1.in_channels == 2 * teacher.skip_channels:
                    x = torch.cat([skip_r, skip_i], dim=1)
                else:
                    # Fallback to magnitude if sizes don't match
                    x = torch.sqrt(skip_r.pow(2) + skip_i.pow(2) + 1e-8)
            else:
                # magnitude mode
                x = torch.sqrt(skip_r.pow(2) + skip_i.pow(2) + 1e-8)
            
            x = F.relu(x)
            x = F.relu(teacher.end_conv_1(x))
            x = teacher.end_conv_2(x)
            teacher_output = x.squeeze(1).squeeze(-1)  # [B, N]
    
    return intermediate_features, teacher_output


def train_gkd_student(student, teacher, dataloader, device, epochs=10, lr=1e-3,
                      alpha=0.5, beta=0.3, kernel_type='sigmoid', t=1.0, 
                      use_kd=True, tau=4.0, delta=1.0, val_dataloader=None,
                      early_stop_patience=5, early_stop_min_delta=1e-4):
    """
    Train GKD student model using Neural Heat Kernel alignment.
    
    Args:
        student: GKD student model
        teacher: cgcn teacher model
        dataloader: Training dataloader
        device: Device
        epochs: Number of training epochs
        lr: Learning rate
        alpha: Weight for GKD loss (vs supervised loss)
        beta: Weight for KD loss (if use_kd=True)
        kernel_type: 'sigmoid' or 'gaussian'
        t: Temperature for gaussian kernel
        use_kd: Whether to use additional KD loss
        tau: Temperature for KD loss
        delta: Weighting factor for non-adjacent pairs in kernel loss
        val_dataloader: Validation dataloader for early stopping (optional)
        early_stop_patience: Number of epochs to wait before early stopping
        early_stop_min_delta: Minimum change to qualify as an improvement
    """
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    
    # Initialize Neural Heat Kernel
    # Use hidden_dim from student's first intermediate feature
    hidden_dim = student.hidden_dim
    kernel = NeuralHeatKernel(hidden_dim, kernel_type=kernel_type, t=t, ker_norm=True).to(device)
    
    # Build adjacency matrix for weighting (optional)
    A = None
    if delta != 1.0:
        from torch_geometric.utils import to_dense_adj
        A = to_dense_adj(student.edge_index_sparse, max_num_nodes=student.num_nodes).squeeze()
        A = A.fill_diagonal_(1.0).to(device)
    
    criterion = nn.MSELoss()
    
    # Early stopping variables
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(1, epochs + 1):
        student.train()
        teacher.eval()
        
        total_loss = 0.0
        total_gkd_loss = 0.0
        total_sup_loss = 0.0
        total_kd_loss = 0.0
        
        for X, Y in tqdm(dataloader, desc=f"Epoch {epoch}/{epochs}", disable=True):
            X = X.to(device, dtype=torch.float)
            X = X.unsqueeze(1)  # [B, 1, N, T]
            Y = Y.to(device, dtype=torch.float)
            
            # Extract teacher intermediate features and output
            teacher_intermediate, teacher_output = extract_teacher_intermediate_features(
                teacher, X, device
            )
            
            # Forward pass through student
            student_output, student_intermediate = student(X, return_intermediate=True)
            
            # Supervised loss
            sup_loss = criterion(student_output, Y)
            
            # GKD loss: align kernel matrices at each layer
            gkd_losses = []
            for t_feat, s_feat in zip(teacher_intermediate, student_intermediate):
                # Compute kernel matrices
                # Handle batch dimension: [B, N, C]
                B, N, C = t_feat.shape
                
                # Compute per-sample kernel losses WITHOUT averaging kernel matrices
                batch_layer_losses = []
                for b in range(B):
                    mt = kernel(t_feat[b], t_feat[b])  # [N, N] teacher kernel per sample
                    ms = kernel(s_feat[b], s_feat[b])  # [N, N] student kernel per sample
                    
                    # Per-sample kernel alignment loss
                    loss_b = kernel.dist_loss(mt, ms, A, delta)
                    batch_layer_losses.append(loss_b)
                
                # Average per-sample losses (NOT kernel matrices)
                layer_gkd_loss = sum(batch_layer_losses) / B
                gkd_losses.append(layer_gkd_loss)
            
            gkd_loss = sum(gkd_losses) / len(gkd_losses) if gkd_losses else torch.tensor(0.0, device=device)
            
            # Optional: Additional KD loss on predictions
            kd_loss = torch.tensor(0.0, device=device)
            if use_kd:
                kd_loss = nn.KLDivLoss(reduction='batchmean')(
                    F.log_softmax(student_output / tau, dim=-1),
                    F.softmax(teacher_output.detach() / tau, dim=-1)
                ) * (tau * tau)
            
            # Total loss
            loss = (1 - alpha) * sup_loss + alpha * gkd_loss
            if use_kd:
                loss = loss + beta * kd_loss
            
            optimizer.zero_grad()
            loss.backward()

            # Force determinism by synchronizing GPU after backward
            if device != "cpu":
                torch.cuda.synchronize()

            optimizer.step()

            # Force determinism by synchronizing again after update
            if device != "cpu":
                torch.cuda.synchronize()
            
            total_loss += loss.item()
            total_gkd_loss += gkd_loss.item()
            total_sup_loss += sup_loss.item()
            if use_kd:
                total_kd_loss += kd_loss.item()
        
        # Validation evaluation for early stopping
        val_loss = None
        if val_dataloader is not None:
            student.eval()
            teacher.eval()
            val_losses = []
            
            with torch.no_grad():
                for X_val, Y_val in val_dataloader:
                    X_val = X_val.to(device, dtype=torch.float)
                    X_val = X_val.unsqueeze(1)  # [B, 1, N, T]
                    Y_val = Y_val.to(device, dtype=torch.float)
                    
                    student_output_val, _ = student(X_val, return_intermediate=True)
                    val_loss_batch = criterion(student_output_val, Y_val)
                    val_losses.append(val_loss_batch.item())
            
            val_loss = sum(val_losses) / len(val_losses)
            
            # Early stopping check
            if val_loss < best_val_loss - early_stop_min_delta:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model state
                best_model_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}
            else:
                patience_counter += 1
            
            logger.info(
                "Epoch %d summary: total=%.4f sup=%.4f gkd=%.4f kd=%.4f val=%.4f patience=%d/%d",
                epoch, total_loss, total_sup_loss, total_gkd_loss,
                total_kd_loss if use_kd else 0.0, val_loss,
                patience_counter, early_stop_patience
            )
            
            # Early stopping
            if patience_counter >= early_stop_patience:
                logger.info("Early stopping triggered after %d epochs. Best validation loss: %.4f",
                            epoch, best_val_loss)
                # Restore best model
                if best_model_state is not None:
                    student.load_state_dict(best_model_state)
                break
        else:
            logger.info(
                "Epoch %d summary: total=%.4f sup=%.4f gkd=%.4f kd=%.4f",
                epoch, total_loss, total_sup_loss, total_gkd_loss,
                total_kd_loss if use_kd else 0.0
            )
    
    # Restore best model if early stopping was used
    if val_dataloader is not None and best_model_state is not None:
        student.load_state_dict(best_model_state)
