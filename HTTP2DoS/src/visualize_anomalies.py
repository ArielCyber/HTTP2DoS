import os
import json
import logging
import numpy as np
import matplotlib.pyplot as plt

from src.detect_anomaly import (
    calc_point2point,
    compute_scores_thresholds,
    min_max,
)

logger = logging.getLogger(__name__)


def _extract_regions(mask):
    regions = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            regions.append((start, i - 1))
            start = None
    if start is not None:
        regions.append((start, len(mask) - 1))
    return regions


def _decompose_node_contributions(node_errors, mode="max", k=3):
    """Exact per-node contribution decomposition before min-max normalization."""
    node_errors = np.asarray(node_errors, dtype=np.float64)
    n_nodes, n_steps = node_errors.shape
    contrib = np.zeros_like(node_errors, dtype=np.float64)

    if mode == "mean":
        contrib = node_errors / float(max(1, n_nodes))
        return contrib

    if mode == "topk":
        k_eff = max(1, min(int(k), int(n_nodes)))
        top_idx = np.argpartition(node_errors, -k_eff, axis=0)[-k_eff:, :]
        cols = np.arange(n_steps)[None, :]
        contrib[top_idx, cols] = node_errors[top_idx, cols] / float(k_eff)
        return contrib

    # default max: winner-takes-all contribution
    winner = np.argmax(node_errors, axis=0)
    cols = np.arange(n_steps)
    contrib[winner, cols] = node_errors[winner, cols]
    return contrib


def save_visualization_inputs(
    test_result,
    val_result,
    labels,
    window,
    dataset_name,
    subset_name="",
    save_dir="./visualization_data",
):
    """
    Save visualization function inputs to files for offline loading.
    
    Args:
        test_result: List of [test_pred, test_true] arrays
        val_result: List of [val_pred, val_true] arrays
        labels: Ground truth labels array
        window: Sequence length
        dataset_name: Name of dataset
        subset_name: Subset name (empty string for default)
        save_dir: Directory to save the data files
    
    Returns:
        Path to the saved data directory
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Convert to numpy arrays
    test_pred = np.asarray(test_result[0])
    test_true = np.asarray(test_result[1])
    val_pred = np.asarray(val_result[0])
    val_true = np.asarray(val_result[1])
    labels = np.asarray(labels)
    
    # Create filename (handle empty subset_name)
    if subset_name:
        file_prefix = f"{dataset_name}_{subset_name}"
    else:
        file_prefix = dataset_name
    
    # Save arrays
    data_file = os.path.join(save_dir, f"{file_prefix}_data.npz")
    np.savez_compressed(
        data_file,
        test_pred=test_pred,
        test_true=test_true,
        val_pred=val_pred,
        val_true=val_true,
        labels=labels,
    )
    
    # Save metadata
    metadata = {
        "window": int(window),
        "dataset_name": dataset_name,
        "subset_name": subset_name,
        "test_pred_shape": list(test_pred.shape),
        "test_true_shape": list(test_true.shape),
        "val_pred_shape": list(val_pred.shape),
        "val_true_shape": list(val_true.shape),
        "labels_shape": list(labels.shape),
    }
    
    metadata_file = os.path.join(save_dir, f"{file_prefix}_metadata.json")
    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Saved visualization inputs to {save_dir}")
    print(f"  Data file: {data_file}")
    print(f"  Metadata file: {metadata_file}")
    
    return save_dir


def load_visualization_inputs(
    dataset_name,
    subset_name="",
    load_dir="./visualization_data",
):
    """
    Load visualization function inputs from saved files.
    
    Args:
        dataset_name: Name of dataset
        subset_name: Subset name (empty string for default)
        load_dir: Directory containing the saved data files
    
    Returns:
        Tuple of (test_result, val_result, labels, window, dataset_name, subset_name)
    """
    # Create filename (handle empty subset_name)
    if subset_name:
        file_prefix = f"{dataset_name}_{subset_name}"
    else:
        file_prefix = dataset_name
    
    data_file = os.path.join(load_dir, f"{file_prefix}_data.npz")
    metadata_file = os.path.join(load_dir, f"{file_prefix}_metadata.json")
    
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Data file not found: {data_file}")
    if not os.path.exists(metadata_file):
        raise FileNotFoundError(f"Metadata file not found: {metadata_file}")
    
    # Load arrays
    data = np.load(data_file)
    test_pred = data["test_pred"]
    test_true = data["test_true"]
    val_pred = data["val_pred"]
    val_true = data["val_true"]
    labels = data["labels"]
    
    # Load metadata
    with open(metadata_file, "r") as f:
        metadata = json.load(f)
    
    # Reconstruct result lists
    test_result = [test_pred.tolist(), test_true.tolist()]
    val_result = [val_pred.tolist(), val_true.tolist()]
    
    window = metadata["window"]
    dataset_name = metadata["dataset_name"]
    subset_name = metadata["subset_name"]
    
    print(f"Loaded visualization inputs from {load_dir}")
    print(f"  Dataset: {dataset_name}, Subset: {subset_name}")
    print(f"  Window: {window}")
    print(f"  Test shape: {test_pred.shape}, Labels shape: {labels.shape}")
    
    return test_result, val_result, labels, window, dataset_name, subset_name


def visualize_anomaly_detection(
    test_result,
    val_result,
    labels,
    window,
    dataset_name,
    subset_name="",
    output_dir="./visualization",
    num_nodes_to_plot=1,
    selected_node_indices=None,
    max_timesteps=2000,
    start_timestep=None,
    end_timestep=None,
    save_inputs=False,
    save_inputs_dir="./visualization_data",
    metrics_mode=0,
    score_agg="max",
    score_topk=3,
    score_smooth="none",
    score_smooth_k=5,
    error_norm=None,
    score_scale=None,
    score_window=512,
    pot_val=False,
    pot_init=0.98,
    pot_tail=0.001,
    debug_lower_plot=False,
    debug_lower_max_points=20,
    debug_lower_max_events=8,
):
    """
    Final visualization:
    - Proper GT alignment
    - Hard cropping
    - Score-driven anomaly regions
    - Clean, readable plots
    
    Args:
        test_result: List of [test_pred, test_true] arrays
        val_result: List of [val_pred, val_true] arrays
        labels: Ground truth labels array
        window: Sequence length
        dataset_name: Name of dataset
        subset_name: Subset name (empty string for default)
        output_dir: Directory to save visualizations
        num_nodes_to_plot: Number of nodes to plot
        selected_node_indices: Optional explicit node indices to plot (overrides num_nodes_to_plot)
        max_timesteps: Maximum timesteps to plot
        start_timestep: Optional absolute start timestamp for plotting (x-axis timestamp, not index)
        end_timestep: Optional absolute end timestamp for plotting (inclusive)
        save_inputs: If True, save inputs to files for offline loading
        save_inputs_dir: Directory to save input data files
        metrics_mode: Threshold mode index used in main.py (0/1/2)
        score_agg: Node aggregation method for global anomaly score
        score_topk: k used when score_agg='topk'
        score_smooth: Temporal smoothing kind used before thresholding
        score_smooth_k: Temporal smoothing window size
        debug_lower_plot: If True, log lower-panel details (scores/events/threshold)
        debug_lower_max_points: Max score points to print per node
        debug_lower_max_events: Max detected event regions to print per node
    """

    os.makedirs(output_dir, exist_ok=True)
    
    # Save inputs if requested
    if save_inputs:
        save_visualization_inputs(
            test_result,
            val_result,
            labels,
            window,
            dataset_name,
            subset_name,
            save_inputs_dir,
        )

    # ============================
    # Unpack results
    # ============================
    test_pred = np.asarray(test_result[0])   # [T_pred, N]
    test_true = np.asarray(test_result[1])   # [T_true, N]
    val_pred = np.asarray(val_result[0])
    val_true = np.asarray(val_result[1])

    num_pred, num_nodes = test_pred.shape

    # ============================
    # Use exact main.py scoring/threshold logic (shared helper)
    # ============================
    score_pack = compute_scores_thresholds(
        test_result=test_result,
        val_result=val_result,
        labels=labels,
        metrics=int(metrics_mode),
        score_agg=score_agg,
        score_topk=score_topk,
        score_smooth=score_smooth,
        score_smooth_k=score_smooth_k,
        error_norm=error_norm,
        score_scale=score_scale,
        score_window=score_window,
        pot_val=pot_val,
        pot_init=pot_init,
        pot_tail=pot_tail,
    )
    test_errors = np.asarray(score_pack["test_error_all"])
    test_score = np.asarray(score_pack["test_anomaly_score"])
    val_score = np.asarray(score_pack["val_anomaly_score"])
    labels = np.asarray(score_pack["labels"]).astype(int)
    pot_th = float(score_pack["pot_th"])
    global_th = float(score_pack["best_th"])
    pred_labels = np.asarray(score_pack["pred"]).astype(int)
    ad_evaluation = str(score_pack["ad_evaluation"])
    true_events = score_pack["true_events"]
    test_score_min = float(np.min(test_score))
    test_score_max = float(np.max(test_score))
    if debug_lower_plot:
        if ad_evaluation == "composite":
            f1, precision, recall, tp, tn, fp, fn, roc_auc = calc_point2point(
                pred_labels, labels, true_events
            )
        else:
            f1, precision, recall, tp, tn, fp, fn, roc_auc = calc_point2point(pred_labels, labels)
        logger.info(
            "[lower debug] main-equivalent metrics (%s): F1=%.6f AUC=%.6f Precision=%.6f Recall=%.6f",
            ad_evaluation,
            float(f1),
            float(roc_auc),
            float(precision),
            float(recall),
        )
        def _stats(x):
            return (
                float(np.min(x)),
                float(np.percentile(x, 50)),
                float(np.percentile(x, 90)),
                float(np.percentile(x, 95)),
                float(np.percentile(x, 99)),
                float(np.max(x)),
            )
        t_min, t_p50, t_p90, t_p95, t_p99, t_max = _stats(test_score)
        v_min, v_p50, v_p90, v_p95, v_p99, v_max = _stats(val_score)
        logger.info(
            "[lower debug] global test_score stats: min=%.6f p50=%.6f p90=%.6f p95=%.6f p99=%.6f max=%.6f",
            t_min, t_p50, t_p90, t_p95, t_p99, t_max,
        )
        logger.info(
            "[lower debug] global val_score  stats: min=%.6f p50=%.6f p90=%.6f p95=%.6f p99=%.6f max=%.6f",
            v_min, v_p50, v_p90, v_p95, v_p99, v_max,
        )
        logger.info(
            "[lower debug] global thresholds: pot_th=%.6f best_th=%.6f mode=%s score_agg=%s score_topk=%d score_smooth=%s score_smooth_k=%d",
            float(pot_th),
            float(global_th),
            ad_evaluation,
            str(score_agg),
            int(score_topk),
            str(score_smooth),
            int(score_smooth_k),
        )

    # ============================
    # Node selection
    # ============================
    if num_nodes_to_plot is None:
        num_nodes_to_plot = int(num_nodes)
    else:
        num_nodes_to_plot = max(1, int(num_nodes_to_plot))

    if selected_node_indices is not None:
        nodes_to_plot = [
            int(i) for i in selected_node_indices
            if 0 <= int(i) < int(num_nodes)
        ]
        if len(nodes_to_plot) == 0:
            nodes_to_plot = list(range(min(int(num_nodes), int(num_nodes_to_plot))))
    else:
        nodes_to_plot = list(range(min(int(num_nodes), int(num_nodes_to_plot))))
    saved_files = []

    # ============================
    # Plot per node
    # ============================
    total_len = min(int(num_pred), int(test_true.shape[0]))
    available_start_ts = int(window)
    available_end_ts = int(window + total_len - 1)
    requested_start_ts = int(start_timestep) if start_timestep is not None else available_start_ts
    requested_start_ts = max(available_start_ts, requested_start_ts)
    if end_timestep is not None:
        requested_end_ts = int(end_timestep)
    else:
        if max_timesteps is None or int(max_timesteps) <= 0:
            requested_end_ts = available_end_ts
        else:
            requested_end_ts = requested_start_ts + int(max_timesteps) - 1
    requested_end_ts = min(available_end_ts, requested_end_ts)
    if requested_end_ts < requested_start_ts:
        logger.warning(
            "Invalid timestamp window: start=%d end=%d after clipping to [%d, %d].",
            int(requested_start_ts),
            int(requested_end_ts),
            int(available_start_ts),
            int(available_end_ts),
        )
        return saved_files

    start_idx = int(requested_start_ts - int(window))
    end_idx_exclusive = int(requested_end_ts - int(window) + 1)
    plot_len = int(end_idx_exclusive - start_idx)
    t = np.arange(requested_start_ts, requested_end_ts + 1)
    labels_len = min(int(total_len), int(np.asarray(labels).shape[0]))
    labels_aligned = np.asarray(labels[:labels_len]).astype(int)
    true_anom_idx = np.where(labels_aligned > 0)[0]
    true_anom_ts = (true_anom_idx + int(window)).astype(int)
    true_mask_range = np.zeros(int(plot_len), dtype=bool)
    label_slice_end = min(int(end_idx_exclusive), int(labels_len))
    if int(start_idx) < int(label_slice_end):
        true_mask_range[: int(label_slice_end - start_idx)] = (
            labels_aligned[int(start_idx) : int(label_slice_end)] > 0
        )
    true_regions = _extract_regions(true_mask_range)
    if debug_lower_plot:
        if true_anom_ts.size == 0:
            logger.info("[lower debug] true anomaly timestamps (full test): none")
        else:
            logger.info(
                "[lower debug] true anomaly timestamps over full test (%d total):",
                int(true_anom_ts.size),
            )
            chunk_size = 200
            for chunk_start in range(0, int(true_anom_ts.size), chunk_size):
                chunk = true_anom_ts[chunk_start : chunk_start + chunk_size]
                logger.info(
                    "  true_ts[%d:%d]=%s",
                    int(chunk_start),
                    int(chunk_start + len(chunk) - 1),
                    ", ".join(str(int(x)) for x in chunk.tolist()),
                )
        in_range_mask = (true_anom_ts >= int(requested_start_ts)) & (true_anom_ts <= int(requested_end_ts))
        true_anom_ts_range = true_anom_ts[in_range_mask]
        if true_anom_ts_range.size == 0:
            logger.info(
                "[lower debug] true anomaly timestamps in plotted range [%d, %d]: none",
                int(requested_start_ts),
                int(requested_end_ts),
            )
        else:
            logger.info(
                "[lower debug] true anomaly timestamps in plotted range [%d, %d] (%d total): %s",
                int(requested_start_ts),
                int(requested_end_ts),
                int(true_anom_ts_range.size),
                ", ".join(str(int(x)) for x in true_anom_ts_range.tolist()),
            )

    # Global score figure (actual decision score used for thresholding)
    global_score_range = test_score[start_idx:end_idx_exclusive]
    fig_g, ax_g = plt.subplots(figsize=(16, 4))
    ax_g.plot(
        t,
        global_score_range,
        color="purple",
        lw=1.6,
        label="Anomaly score",
    )
    ax_g.axhline(
        y=float(global_th),
        color="red",
        lw=1.2,
        linestyle="--",
        label=f"Threshold",
    )
    for idx, (s, e) in enumerate(true_regions):
        ax_g.axvspan(
            t[s],
            t[e],
            color="red",
            alpha=0.12,
            label="Ground-truth anomaly" if idx == 0 else None,
        )
    ax_g.set_xlabel("Time", fontsize=18)
    ax_g.set_ylabel("Anomaly score", fontsize=18)
    #ax_g.set_title(f"{dataset_name} - Global Anomaly Score")
    ax_g.legend(loc="upper left", prop={'size': 16})
    ax_g.tick_params(axis="both", labelsize=16)
    ax_g.grid(alpha=0.3)
    plt.tight_layout()
    global_fname = f"{dataset_name}_global_score.png"
    if subset_name:
        global_fname = f"{dataset_name}_{subset_name}_global_score.png"
    global_path = os.path.join(output_dir, global_fname)
    plt.savefig(global_path, dpi=600, bbox_inches="tight")
    plt.close(fig_g)
    saved_files.append(global_path)

    # Node impact figure: always computed with NO smoothing (as requested) so
    # contributions match raw score aggregation semantics.
    impact_pack = compute_scores_thresholds(
        test_result=test_result,
        val_result=val_result,
        labels=labels,
        metrics=int(metrics_mode),
        score_agg=score_agg,
        score_topk=score_topk,
        score_smooth="none",
        score_smooth_k=score_smooth_k,
        error_norm=error_norm,
        score_scale=score_scale,
        score_window=score_window,
        pot_val=pot_val,
        pot_init=pot_init,
        pot_tail=pot_tail,
    )
    impact_score_full = np.asarray(impact_pack["test_anomaly_score"], dtype=np.float64)
    impact_th = float(impact_pack["best_th"])
    impact_score_range = impact_score_full[start_idx:end_idx_exclusive]

    node_errors_range = np.asarray(
        test_errors[:, start_idx:end_idx_exclusive], dtype=np.float64
    )
    contrib = _decompose_node_contributions(
        node_errors_range, mode=score_agg, k=score_topk
    )
    abs_contrib = np.abs(contrib)
    denom = np.sum(abs_contrib, axis=0, keepdims=True) + 1e-12
    share_t = abs_contrib / denom
    cum_abs = np.sum(abs_contrib, axis=1)
    total_abs = float(np.sum(cum_abs)) + 1e-12
    cum_share_pct = (cum_abs / total_abs) * 100.0
    sort_idx = np.argsort(cum_share_pct)[::-1]
    heat = share_t[sort_idx, :]

    vmax = float(np.percentile(heat, 99.5)) if heat.size else 1.0
    if vmax <= 0.0:
        vmax = 1.0

    fig_i, ax_i = plt.subplots(figsize=(18, 12))
    im = ax_i.imshow(
        heat,
        aspect="auto",
        cmap="viridis",
        vmin=0.0,
        vmax=vmax,
        interpolation="nearest",
    )
    tick_n = min(8, int(plot_len))
    if tick_n > 1:
        xticks = np.linspace(0, int(plot_len) - 1, num=tick_n, dtype=int)
        ax_i.set_xticks(xticks.tolist())
        ax_i.set_xticklabels([str(int(t[x])) for x in xticks.tolist()])
    elif tick_n == 1:
        ax_i.set_xticks([0])
        ax_i.set_xticklabels([str(int(t[0]))])
    ax_i.set_yticks(np.arange(int(num_nodes)).tolist())
    ax_i.set_yticklabels(
        [
            f"node {int(n)} ({float(cum_share_pct[n]):.1f}%)"
            for n in sort_idx.tolist()
        ]
    )
    ax_i.set_xlabel("Time", fontsize=16)
    ax_i.set_ylabel("Nodes (sorted by cumulative impact)", fontsize=16)
    ax_i.tick_params(axis="x", labelsize=12)
    ax_i.tick_params(axis="y", labelsize=8)
    ax_i.set_title(
        f"Per-timestep node impact share heatmap (all nodes, agg={score_agg}, no smoothing)",
        fontsize=14,
    )
    cbar = fig_i.colorbar(im, ax=ax_i, pad=0.01)
    cbar.ax.tick_params(labelsize=12)
    cbar.set_label("Impact share at timestep", fontsize=12)

    plt.tight_layout()
    impact_fname = f"{dataset_name}_node_impact.png"
    if subset_name:
        impact_fname = f"{dataset_name}_{subset_name}_node_impact.png"
    impact_path = os.path.join(output_dir, impact_fname)
    plt.savefig(impact_path, dpi=300, bbox_inches="tight")
    plt.close(fig_i)
    saved_files.append(impact_path)

    for node_idx in nodes_to_plot:
        # Top panel should compare the real observed signal vs next-step forecast
        # at the same timestamps (not shifted against an error curve).
        y_true = test_true[start_idx:end_idx_exclusive, node_idx]
        y_pred = test_pred[start_idx:end_idx_exclusive, node_idx]

        # Node-level score is normalized in the same global test-score scale
        # used for thresholding in main.py.
        node_score_raw = test_errors[node_idx][start_idx:end_idx_exclusive]
        node_score, _, _ = min_max(node_score_raw, min=test_score_min, max=test_score_max)

        # --------------------------------
        # FIX 2: SCORE-DRIVEN DETECTION
        # --------------------------------
        detected = node_score > global_th
        detected_regions = _extract_regions(detected)
        if debug_lower_plot:
            detected_count = int(np.sum(detected))
            logger.info(
                "[lower debug] node=%d threshold=%.6f detected_points=%d/%d detected_regions=%d true_regions=%d",
                int(node_idx),
                float(global_th),
                detected_count,
                int(plot_len),
                int(len(detected_regions)),
                int(len(true_regions)),
            )
            n_points = min(int(debug_lower_max_points), int(plot_len))
            logger.info("[lower debug] first %d anomaly-score points (t, score, above_th):", int(n_points))
            for j in range(n_points):
                logger.info(
                    "  t=%d score=%.6f above_th=%d",
                    int(t[j]),
                    float(node_score[j]),
                    int(bool(detected[j])),
                )
            anomaly_ts = t[np.where(detected)[0]].astype(int).tolist()
            if len(anomaly_ts) == 0:
                logger.info("[lower debug] anomaly timestamps: none")
            else:
                logger.info("[lower debug] anomaly timestamps (%d total):", int(len(anomaly_ts)))
                chunk_size = 200
                for chunk_start in range(0, len(anomaly_ts), chunk_size):
                    chunk = anomaly_ts[chunk_start : chunk_start + chunk_size]
                    logger.info(
                        "  ts[%d:%d]=%s",
                        int(chunk_start),
                        int(chunk_start + len(chunk) - 1),
                        ", ".join(str(int(x)) for x in chunk),
                    )
            n_events = min(int(debug_lower_max_events), int(len(detected_regions)))
            if n_events == 0:
                logger.info("[lower debug] no anomaly-event regions detected for node=%d", int(node_idx))
            else:
                logger.info("[lower debug] first %d anomaly-event regions (start_t, end_t, len, max_score):", int(n_events))
                for ridx, (s, e) in enumerate(detected_regions[:n_events]):
                    region_max = float(np.max(node_score[s : e + 1]))
                    logger.info(
                        "  event#%d start_t=%d end_t=%d len=%d max_score=%.6f",
                        int(ridx + 1),
                        int(t[s]),
                        int(t[e]),
                        int(e - s + 1),
                        region_max,
                    )

        # ============================
        # Plot
        # ============================
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(16, 6), sharex=True,
            gridspec_kw={"height_ratios": [1.1, 0.9]}
        )

        # ---- Top: signal ----
        ax1.plot(t, y_true, lw=1.5, color="tab:blue", label="Ground truth")
        ax1.plot(
            t,
            y_pred,
            lw=1.5,
            linestyle="--",
            color="tab:orange",
            label="Forecasting result",
        )

        for s, e in true_regions:
            ax1.axvspan(t[s], t[e], color="red", alpha=0.15)

        ax1.set_ylabel("Value")
        ax1.set_title(f"{dataset_name} - Node {node_idx}")
        ax1.legend(loc="upper left")
        ax1.tick_params(axis="both", labelsize=16)
        ax1.grid(alpha=0.3)

        # ---- Bottom: anomaly score ----
        ax2.plot(
            t,
            node_score,
            color="green",
            lw=1.4,
            label="Anomaly score",
        )
        ax2.axhline(
            y=float(global_th),
            color="red",
            lw=1.2,
            linestyle="--",
            label=f"Global threshold ({float(global_th):.4f})",
        )

        for idx, (s, e) in enumerate(true_regions):
            ax2.axvspan(
                t[s],
                t[e],
                color="red",
                alpha=0.12,
                label="Ground-truth anomaly" if idx == 0 else None,
            )

        ax2.set_xlabel("Time Step")
        ax2.set_ylabel("Anomaly score")
        ax2.legend(loc="upper left")
        ax2.tick_params(axis="both", labelsize=16)
        ax2.grid(alpha=0.3)

        plt.tight_layout()

        # ============================
        # Save
        # ============================
        fname = f"{dataset_name}_node_{node_idx}.png"
        if subset_name:
            fname = f"{dataset_name}_{subset_name}_node_{node_idx}.png"

        path = os.path.join(output_dir, fname)
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()

        saved_files.append(path)

    return saved_files
