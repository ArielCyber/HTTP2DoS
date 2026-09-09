
import torch
import torch.nn as nn
from src.layers import dilated_inception, GCN, LayerNorm
import torch.nn.functional as F

import matplotlib.pyplot as plt
import numpy as np


def _extract_weight_tensor(layer):
    """Return a numpy weight tensor for various layer types.

    Supports:
      • nn.Conv2d directly
      • GCN (stores weights in .lin)
      • Composite modules (e.g., dilated_inception) — returns the first Conv2d weight found by recursion.
    """
    # Direct Conv2d
    if hasattr(layer, "weight") and isinstance(layer, nn.Conv2d):
        return layer.weight.detach().cpu().numpy()

    # GCN wrapper
    if hasattr(layer, "lin"):
        return layer.lin.weight.detach().cpu().numpy()

    # Composite — search sub-modules
    for m in layer.modules():
        if isinstance(m, nn.Conv2d):
            return m.weight.detach().cpu().numpy()

    return None

def _complex_conv2d(x_real, x_imag, conv_r, conv_i):
    y_real = conv_r(x_real) - conv_i(x_imag)
    y_imag = conv_r(x_imag) + conv_i(x_real)
    return y_real, y_imag


class ComplexGCN(nn.Module):
    def __init__(self, c_in, c_out, dropout, alpha=0.5, beta=0.5):
        super(ComplexGCN, self).__init__()
        # Two parallel GCNs act as real and imaginary kernels
        self.gcn_r1 = GCN(c_in, 2 * c_in, dropout)
        self.gcn_i1 = GCN(c_in, 2 * c_in, dropout)
        self.gcn_r2 = GCN(2 * c_in, c_out, dropout)
        self.gcn_i2 = GCN(2 * c_in, c_out, dropout)
        self.dropout = dropout
        self.alpha = alpha
        self.beta = beta

    @staticmethod
    def _cosine_similarity(a, b, dim=-1, eps=1e-8):
        a_norm = a / (a.norm(dim=dim, keepdim=True) + eps)
        b_norm = b / (b.norm(dim=dim, keepdim=True) + eps)
        return (a_norm * b_norm).sum(dim=dim)

    def _resonance_weights(self, x_r, x_i, edge_index, base_edge_weight):
        # x_r, x_i: [B, T, N, C]
        # Aggregate across batch, time, and channels to get node descriptors
        # Node descriptor real/imag: [N,]
        xr_node = x_r.mean(dim=(0, 1, 3))  # [N]
        xi_node = x_i.mean(dim=(0, 1, 3))  # [N]

        # Phase per node
        phase = torch.atan2(xi_node, xr_node)  # [N]
        # Build concatenated descriptor for cosine similarity
        desc = torch.stack([xr_node, xi_node], dim=-1)  # [N, 2]

        src = edge_index[0]
        dst = edge_index[1]

        # Cosine similarity between node pairs
        sim = self._cosine_similarity(desc[src], desc[dst], dim=-1)  # [E]
        # Phase alignment
        phase_diff = torch.cos(phase[src] - phase[dst])  # [E]

        weight = self.alpha * sim + self.beta * phase_diff  # [E]
        if base_edge_weight is not None:
            weight = weight * base_edge_weight
        return weight

    def forward(self, x_r, x_i, edge_index, edge_weight):
        # Optional dynamic modulation of edge weights using resonance
        mod_edge_weight = self._resonance_weights(x_r, x_i, edge_index, edge_weight)

        # First complex layer
        # Shapes accepted by underlying GCN: treat [B, T] as batch dims
        ar = F.dropout(x_r, p=self.dropout, training=self.training)
        ai = F.dropout(x_i, p=self.dropout, training=self.training)
        hr = self.gcn_r1(ar, edge_index, mod_edge_weight).relu()
        hi = self.gcn_i1(ai, edge_index, mod_edge_weight).relu()
        y1_r = hr - hi
        y1_i = hr + hi
        y1_r = F.dropout(y1_r, p=self.dropout, training=self.training)
        y1_i = F.dropout(y1_i, p=self.dropout, training=self.training)

        # Second complex layer
        hr2 = self.gcn_r2(y1_r, edge_index, mod_edge_weight).relu()
        hi2 = self.gcn_i2(y1_i, edge_index, mod_edge_weight).relu()
        y2_r = hr2 - hi2
        y2_i = hr2 + hi2
        return y2_r, y2_i


class gtnet(nn.Module):
    def __init__(
        self,
        device,
        num_nodes,
        edge_index=None,
        edge_weight=None,
        seq_in_len=15,
        gcn_true=True,
        layers=3,
        complex_mode=False,
        resonance_alpha=0.5,
        resonance_beta=0.5,
        recombine_mode="magnitude",
    ):
        super(gtnet, self).__init__()
        self.seq_length = seq_in_len
        self.conv_channels = 16
        self.residual_channels = 16
        self.skip_channels = 32
        self.end_channels = 64
        self.layers = max(1, int(layers))
        kernel_size = 6
        self.dropout = 0.0
        self.complex_mode = complex_mode
        self.recombine_mode = recombine_mode
        self.res_alpha = resonance_alpha
        self.res_beta = resonance_beta

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.gcn = nn.ModuleList()
        self.norm = nn.ModuleList()
        self.start_conv = nn.Conv2d(
            in_channels=1, out_channels=self.residual_channels, kernel_size=(1, 1)
        )

        self.gcn_true = gcn_true
        self.num_nodes = num_nodes
        # Keep graph buffers on CPU; DataParallel/Distributed will move them per device automatically
        self.register_buffer("edge_index", edge_index)
        self.register_buffer("edge_weight", edge_weight.float())

        self.receptive_field = self.layers * (kernel_size - 1) + 1

        # Complex-mode conv containers (real and imaginary kernels)
        if self.complex_mode:
            self.filter_convs_r = nn.ModuleList()
            self.filter_convs_i = nn.ModuleList()
            self.gate_convs_r = nn.ModuleList()
            self.gate_convs_i = nn.ModuleList()
            self.residual_convs_r = nn.ModuleList()
            self.residual_convs_i = nn.ModuleList()
            self.skip_convs_r = nn.ModuleList()
            self.skip_convs_i = nn.ModuleList()

        for i in range(1, self.layers + 1):
            rf_size_i = 1 + i * (kernel_size - 1)

            if not self.complex_mode:
                self.filter_convs.append(
                    dilated_inception(self.residual_channels, self.conv_channels)
                )
                self.gate_convs.append(
                    dilated_inception(self.residual_channels, self.conv_channels)
                )
            else:
                self.filter_convs_r.append(
                    dilated_inception(self.residual_channels, self.conv_channels)
                )
                self.filter_convs_i.append(
                    dilated_inception(self.residual_channels, self.conv_channels)
                )
                self.gate_convs_r.append(
                    dilated_inception(self.residual_channels, self.conv_channels)
                )
                self.gate_convs_i.append(
                    dilated_inception(self.residual_channels, self.conv_channels)
                )

            if not self.complex_mode:
                self.residual_convs.append(
                    nn.Conv2d(
                        in_channels=self.conv_channels,
                        out_channels=self.residual_channels,
                        kernel_size=(1, 1),
                    )
                )
            else:
                self.residual_convs_r.append(
                    nn.Conv2d(
                        in_channels=self.conv_channels,
                        out_channels=self.residual_channels,
                        kernel_size=(1, 1),
                    )
                )
                self.residual_convs_i.append(
                    nn.Conv2d(
                        in_channels=self.conv_channels,
                        out_channels=self.residual_channels,
                        kernel_size=(1, 1),
                    )
                )

            if self.seq_length > self.receptive_field:
                if not self.complex_mode:
                    self.skip_convs.append(
                        nn.Conv2d(
                            in_channels=self.conv_channels,
                            out_channels=self.skip_channels,
                            kernel_size=(1, self.seq_length - rf_size_i + 1),
                        )
                    )
                else:
                    self.skip_convs_r.append(
                        nn.Conv2d(
                            in_channels=self.conv_channels,
                            out_channels=self.skip_channels,
                            kernel_size=(1, self.seq_length - rf_size_i + 1),
                        )
                    )
                    self.skip_convs_i.append(
                        nn.Conv2d(
                            in_channels=self.conv_channels,
                            out_channels=self.skip_channels,
                            kernel_size=(1, self.seq_length - rf_size_i + 1),
                        )
                    )
            else:
                if not self.complex_mode:
                    self.skip_convs.append(
                        nn.Conv2d(
                            in_channels=self.conv_channels,
                            out_channels=self.skip_channels,
                            kernel_size=(1, self.receptive_field - rf_size_i + 1),
                        )
                    )
                else:
                    self.skip_convs_r.append(
                        nn.Conv2d(
                            in_channels=self.conv_channels,
                            out_channels=self.skip_channels,
                            kernel_size=(1, self.receptive_field - rf_size_i + 1),
                        )
                    )
                    self.skip_convs_i.append(
                        nn.Conv2d(
                            in_channels=self.conv_channels,
                            out_channels=self.skip_channels,
                            kernel_size=(1, self.receptive_field - rf_size_i + 1),
                        )
                    )

            if self.gcn_true:
                if not self.complex_mode:
                    self.gcn.append(
                        GCN(self.conv_channels, self.residual_channels, self.dropout)
                    )
                else:
                    self.gcn.append(
                        ComplexGCN(
                            self.conv_channels,
                            self.residual_channels,
                            self.dropout,
                            alpha=self.res_alpha,
                            beta=self.res_beta,
                        )
                    )

            if self.seq_length > self.receptive_field:
                self.norm.append(
                    LayerNorm(
                        (
                            self.residual_channels,
                            num_nodes,
                            self.seq_length - rf_size_i + 1,
                        ),
                        elementwise_affine=True,
                    )
                )
            else:
                self.norm.append(
                    LayerNorm(
                        (
                            self.residual_channels,
                            num_nodes,
                            self.receptive_field - rf_size_i + 1,
                        ),
                        elementwise_affine=True,
                    )
                )

        self.layers = self.layers
        self.end_conv_1 = nn.Conv2d(
            in_channels=self.skip_channels,
            out_channels=self.end_channels,
            kernel_size=(1, 1),
            bias=True,
        )
        self.end_conv_2 = nn.Conv2d(
            in_channels=self.end_channels, out_channels=1, kernel_size=(1, 1), bias=True
        )
        if self.seq_length > self.receptive_field:
            if not self.complex_mode:
                self.skip0 = nn.Conv2d(
                    in_channels=1,
                    out_channels=self.skip_channels,
                    kernel_size=(1, self.seq_length),
                    bias=True,
                )
                self.skipE = nn.Conv2d(
                    in_channels=self.residual_channels,
                    out_channels=self.skip_channels,
                    kernel_size=(1, self.seq_length - self.receptive_field + 1),
                    bias=True,
                )
            else:
                self.skip0_r = nn.Conv2d(
                    in_channels=1,
                    out_channels=self.skip_channels,
                    kernel_size=(1, self.seq_length),
                    bias=True,
                )
                self.skip0_i = nn.Conv2d(
                    in_channels=1,
                    out_channels=self.skip_channels,
                    kernel_size=(1, self.seq_length),
                    bias=True,
                )
                self.skipE_r = nn.Conv2d(
                    in_channels=self.residual_channels,
                    out_channels=self.skip_channels,
                    kernel_size=(1, self.seq_length - self.receptive_field + 1),
                    bias=True,
                )
                self.skipE_i = nn.Conv2d(
                    in_channels=self.residual_channels,
                    out_channels=self.skip_channels,
                    kernel_size=(1, self.seq_length - self.receptive_field + 1),
                    bias=True,
                )

        else:
            if not self.complex_mode:
                self.skip0 = nn.Conv2d(
                    in_channels=1,
                    out_channels=self.skip_channels,
                    kernel_size=(1, self.receptive_field),
                    bias=True,
                )
                self.skipE = nn.Conv2d(
                    in_channels=self.residual_channels,
                    out_channels=self.skip_channels,
                    kernel_size=(1, 1),
                    bias=True,
                )
            else:
                self.skip0_r = nn.Conv2d(
                    in_channels=1,
                    out_channels=self.skip_channels,
                    kernel_size=(1, self.receptive_field),
                    bias=True,
                )
                self.skip0_i = nn.Conv2d(
                    in_channels=1,
                    out_channels=self.skip_channels,
                    kernel_size=(1, self.receptive_field),
                    bias=True,
                )
                self.skipE_r = nn.Conv2d(
                    in_channels=self.residual_channels,
                    out_channels=self.skip_channels,
                    kernel_size=(1, 1),
                    bias=True,
                )
                self.skipE_i = nn.Conv2d(
                    in_channels=self.residual_channels,
                    out_channels=self.skip_channels,
                    kernel_size=(1, 1),
                    bias=True,
                )

        # Node index buffer (moves with module / replicas)
        self.register_buffer("idx", torch.arange(self.num_nodes))

    def get_pre_gcn_features(self, input):
        """
        Returns node-level feature representation BEFORE any GCN computation.
        This is lightweight and perfect for graph fingerprinting.
        
        Args:
            input: Input tensor [B, 1, N, T]
        
        Returns:
            node_features: Node feature matrix [B, N, residual_channels] or [N, residual_channels] if B=1
        """
        seq_len = input.size(3)
        
        if self.seq_length < self.receptive_field:
            input = nn.functional.pad(
                input, (self.receptive_field - self.seq_length, 0, 0, 0)
            )
        
        if not self.complex_mode:
            # After start_conv: shape [B, residual_channels, N, T]
            x = self.start_conv(input)
            
            # Reduce temporal dimension → node feature matrix
            x = x.mean(dim=3)  # shape [B, residual_channels, N]
            
            # Rearrange to [B, N, residual_channels]
            x = x.transpose(1, 2).contiguous()
            
            # If batch size is 1, squeeze batch dimension
            if x.size(0) == 1:
                return x[0]  # [N, residual_channels]
            return x  # [B, N, residual_channels]
        else:
            # Complex mode: use magnitude of complex features
            x_r = self.start_conv(input)
            x_i = torch.zeros_like(x_r)
            
            # Reduce temporal dimension
            x_r_mean = x_r.mean(dim=3)  # [B, residual_channels, N]
            x_i_mean = x_i.mean(dim=3)
            
            # Use magnitude
            magnitude = torch.sqrt(x_r_mean.pow(2) + x_i_mean.pow(2) + 1e-8)
            
            # Rearrange to [B, N, residual_channels]
            magnitude = magnitude.transpose(1, 2).contiguous()
            
            # If batch size is 1, squeeze batch dimension
            if magnitude.size(0) == 1:
                return magnitude[0]  # [N, residual_channels]
            return magnitude  # [B, N, residual_channels]

    def forward(self, input, return_intermediate=False):
        seq_len = input.size(3)
        assert (
            seq_len == self.seq_length
        ), "input sequence length not equal to preset sequence length"

        if self.seq_length < self.receptive_field:
            input = nn.functional.pad(
                input, (self.receptive_field - self.seq_length, 0, 0, 0)
            )

        if not self.complex_mode:
            x = self.start_conv(input)
            skip = self.skip0(F.dropout(input, self.dropout, training=self.training))
            intermediate_features = []
            for i in range(self.layers):
                residual = x
                filter = self.filter_convs[i](x)
                filter = torch.tanh(filter)
                gate = self.gate_convs[i](x)
                gate = torch.sigmoid(gate)
                x = filter * gate
                x = F.dropout(x, self.dropout, training=self.training)
                s = x
                s = self.skip_convs[i](s)
                skip = s + skip

                if self.gcn_true:
                    x = torch.permute(x, (0, 3, 2, 1))
                    x = self.gcn[i](x, self.edge_index, self.edge_weight)
                    x = torch.permute(x, (0, 3, 2, 1))
                else:
                    x = self.residual_convs[i](x)

                idx = None
                x = x + residual[:, :, :, -x.size(3) :]
                if idx is None:
                    x = self.norm[i](x, self.idx)
                else:
                    x = self.norm[i](x, idx)

                if return_intermediate:
                    # [B, C, N, T] -> [B, N, C]
                    feat = x.mean(dim=3).transpose(1, 2).contiguous()
                    intermediate_features.append(feat)

            skip = self.skipE(x) + skip
            x = F.relu(skip)
            x = F.relu(self.end_conv_1(x))
            x = self.end_conv_2(x)
            if return_intermediate:
                return x, intermediate_features
            return x

        # Complex-valued path
        x_r = self.start_conv(input)
        x_i = torch.zeros_like(x_r)
        intermediate_features = []
        # Complex skip initialization from input (imag part is zero)
        skip_r, skip_i = _complex_conv2d(
            F.dropout(input, self.dropout, training=self.training),
            torch.zeros_like(input),
            self.skip0_r,
            self.skip0_i,
        )

        for i in range(self.layers):
            residual_r, residual_i = x_r, x_i
            fr, fi = _complex_conv2d(
                x_r, x_i, self.filter_convs_r[i], self.filter_convs_i[i]
            )
            gr, gi = _complex_conv2d(
                x_r, x_i, self.gate_convs_r[i], self.gate_convs_i[i]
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
            x_r = F.dropout(x_r, self.dropout, training=self.training)
            x_i = F.dropout(x_i, self.dropout, training=self.training)

            s_r, s_i = _complex_conv2d(
                x_r, x_i, self.skip_convs_r[i], self.skip_convs_i[i]
            )
            skip_r = skip_r + s_r
            skip_i = skip_i + s_i

            if self.gcn_true:
                # Prepare shape [B, T, N, C] for GCNs
                xr_perm = torch.permute(x_r, (0, 3, 2, 1))
                xi_perm = torch.permute(x_i, (0, 3, 2, 1))
                yr, yi = self.gcn[i](xr_perm, xi_perm, self.edge_index, self.edge_weight)
                x_r = torch.permute(yr, (0, 3, 2, 1))
                x_i = torch.permute(yi, (0, 3, 2, 1))
            else:
                x_r, x_i = _complex_conv2d(
                    x_r, x_i, self.residual_convs_r[i], self.residual_convs_i[i]
                )

            # Residual and normalization
            x_r = x_r + residual_r[:, :, :, -x_r.size(3) :]
            x_i = x_i + residual_i[:, :, :, -x_i.size(3) :]
            x_r = self.norm[i](x_r, self.idx)
            x_i = self.norm[i](x_i, self.idx)
            if return_intermediate:
                # Use magnitude as teacher latent representation in complex mode.
                mag = torch.sqrt(x_r.pow(2) + x_i.pow(2) + 1e-8)
                feat = mag.mean(dim=3).transpose(1, 2).contiguous()  # [B, N, C]
                intermediate_features.append(feat)

        t_r, t_i = _complex_conv2d(x_r, x_i, self.skipE_r, self.skipE_i)
        skip_r = skip_r + t_r
        skip_i = skip_i + t_i

        if self.recombine_mode == "concat":
            # Concatenate real and imaginary along channel dimension, adjust end_conv_1 if needed
            # For backward compatibility with existing end_conv_1 expecting skip_channels,
            # fallback to magnitude if concat is selected but sizes mismatch.
            if self.end_conv_1.in_channels == 2 * self.skip_channels:
                x = torch.cat([skip_r, skip_i], dim=1)
            else:
                x = torch.sqrt(skip_r.pow(2) + skip_i.pow(2) + 1e-8)
        else:
            # magnitude
            x = torch.sqrt(skip_r.pow(2) + skip_i.pow(2) + 1e-8)

        x = F.relu(x)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)

        if return_intermediate:
            return x, intermediate_features
        return x
