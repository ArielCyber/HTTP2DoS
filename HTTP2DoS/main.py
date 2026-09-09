import argparse
import logging
import math
import os
import random
import sys
import time
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

# Silence numba runtime warning: "nopython is set for njit and is ignored"
# Must be set before importing modules that may trigger it.
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message="nopython is set for njit and is ignored",
)

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="Using a target size .* that is different to the input size .*",
)


def is_cuda_device(device) -> bool:
    """Return True if the device refers to a CUDA device."""
    return (
        (isinstance(device, torch.device) and device.type == "cuda")
        or (isinstance(device, str) and device.startswith("cuda"))
    )

# Basic logger setup (only if root not configured)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
logger = logging.getLogger(__name__)
# Redirect any remaining print calls in this module to logger.info
print = logger.info


seed = 42

# 1. Set seeds for global RNGs
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# 2. Force deterministic algorithms where possible
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# 3. For CUDA ≥10.2 (if applicable) set environment variable
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from src.cgcn import gtnet  # noqa: E402
from src.utils import *  # noqa: F403,E402
from src.trainer import *  # noqa: F403,E402
from src.detect_anomaly import *  # noqa: F403,E402
from src.pot_validation import validate_pot_options  # noqa: E402
from src.gkd_student import GKDStudent  # noqa: E402
from src.train_gkd_student import train_gkd_student  # noqa: E402


def discover_HTTP2DoS_subsets(preprocessed_dir: str = "./preprocessed_data/HTTP2DoS") -> list:
    """
    Auto-discover HTTP2DoS subsets from the preprocessed_data directory.
    
    Looks for directories that contain train.npy and test.npy files.
    These are typically named like: 122918, 123116, etc.
    
    Returns:
        List of subset IDs (e.g., ["122918", "123116"])
    """
    import os
    
    subsets = []
    
    if not os.path.isdir(preprocessed_dir):
        logger.warning("[!] Preprocessed data directory not found: %s", preprocessed_dir)
        return subsets
    
    for item in os.listdir(preprocessed_dir):
        item_path = os.path.join(preprocessed_dir, item)
        if os.path.isdir(item_path):
            # Check if this directory has the required files
            train_file = os.path.join(item_path, "train.npy")
            test_file = os.path.join(item_path, "test.npy")
            
            if os.path.exists(train_file) and os.path.exists(test_file):
                subsets.append(item)
    
    subsets.sort()
    logger.info("[+] Discovered %d HTTP2DoS subset(s): %s", len(subsets), subsets)
    return subsets


def configure_training_env(args):
    random_seed = getattr(args, "seed", 0)

    import random
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)

    # PyTorch global determinism
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Required for deterministic cublas kernels
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def create_edge_index(num_nodes):
    num_edges = int(
        num_nodes * (num_nodes - 1) / 2
    )  # Number of edges in a fully connected graph
    edge_index = np.zeros((2, num_edges), dtype=np.int64)

    idx = 0
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            edge_index[0, idx] = i
            edge_index[1, idx] = j
            idx += 1

    return edge_index


def scoring_kwargs(args):
    """Scoring and calibration settings, shared by the teacher and student paths."""
    return {
        "score_agg": args.score_agg,
        "score_topk": args.score_topk,
        "score_smooth": args.score_smooth,
        "score_smooth_k": args.score_smooth_k,
        "error_norm": args.error_norm,
        "score_scale": args.score_scale,
        "score_window": args.score_window,
        "pot_val": args.pot_val,
        "pot_init": args.pot_init,
        "pot_tail": args.pot_tail,
    }


def train_and_evaluate(
    model,
    device,
    train_dataloader,
    val_dataloader,
    test_dataloader,
    epochs,
    save,
    accum_steps=1,
    train_sampler=None,
    log_file=None,
    is_main=True,
):
    """
    Train model and save the best checkpoint based on validation loss.

    Notes:
    - If all validation losses are non-finite (NaN/Inf), no checkpoint will be
      written and the caller must handle this case.
    - Includes early stopping on validation loss to avoid overfitting and
      unnecessary epochs.
    """
    best_val = None
    best_epoch = 0
    checkpoint_saved = False
    training_logs = []

    # Early stopping hyperparameters (can be tuned)
    early_stop_patience = 10       # epochs with no meaningful improvement
    early_stop_min_delta = 1e-4    # minimum change in val loss to count as improvement
    epochs_no_improve = 0

    try:
        logger.info("begin training")
        for epoch in range(1, epochs + 1):
            logger.info("[epoch %d/%d] start", epoch, epochs)
            epoch_start_time = time.time()

            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            train_loss = train(
                model,
                device,
                train_dataloader,
                epoch=epoch,
                total_epochs=epochs,
                accum_steps=accum_steps,
            )
            val_loss = evaluate(model, device, val_dataloader)

            epoch_time = time.time() - epoch_start_time

            # Get test loss
            #test_mse_loss = None
            #if epoch % 1 == 0:
            #    test_mse_loss = evaluate(model, device, test_dataloader)
            #    logger.info("test_mse_loss %5.4f", test_mse_loss)

            logger.info(
                "| end of epoch %3d | time: %5.2fs | train_mse_loss %5.4f | valid_mse_loss %5.4f",
                epoch, epoch_time, train_loss, val_loss
            )

            # Log training metrics
            log_entry = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                #"test_loss": test_mse_loss,
                "time": epoch_time,
            }
            training_logs.append(log_entry)

            # Stop training immediately if any loss becomes non-finite
            non_finite = (
                not math.isfinite(train_loss)
                or not math.isfinite(val_loss)
                #or (test_mse_loss is not None and not math.isfinite(test_mse_loss))
            )
            if non_finite:
                logger.warning(
                    "Non-finite loss detected (train: %s, val: %s). "
                    "Stopping training early for this subset.",
                    train_loss,
                    val_loss,
                    #test_mse_loss,
                )
                break

            # Check for improvement in validation loss
            if math.isfinite(val_loss):
                if best_val is None or val_loss < best_val - early_stop_min_delta:
                    if is_main:
                        to_save = model.module if hasattr(model, "module") else model
                        with open(save, "wb") as f:
                            torch.save(to_save, f)
                    best_val = val_loss
                    best_epoch = epoch
                    checkpoint_saved = True
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= early_stop_patience:
                        logger.info(
                            "Early stopping triggered at epoch %d (best val loss %.4f at epoch %d).",
                            epoch,
                            best_val,
                            best_epoch,
                        )
                        break

    except KeyboardInterrupt:
        logger.info("-" * 89)
        logger.info("Exiting from training early")

    # Save logs to file if specified
    if log_file and is_main:
        import json

        os.makedirs(
            os.path.dirname(log_file) if os.path.dirname(log_file) else ".",
            exist_ok=True,
        )
        with open(log_file, "w") as f:
            json.dump(training_logs, f, indent=2)
        logger.info("Training logs saved to %s", log_file)

    if not checkpoint_saved:
        logger.warning(
            "No valid checkpoint saved for this run (validation loss was never finite or no improvement was observed)."
        )

    return training_logs, checkpoint_saved


def start(args):
    # Ensure seeds and deterministic settings are applied regardless of caller
    configure_training_env(args)

    dataset = args.dataset
    subset = args.subset or {
        "SMD": "machine-1-1",
        "SMAP": "P-1",
        "MSL": "C-1",
        "HTTP2DoS": "",  # HTTP2DoS uses empty subset by default (single dataset)
        "HTTP2DoS": "",  # HTTP2DoS uses empty subset by default (single dataset)
    }.get(dataset, "")

    logger.info("-" * 90)
    logger.info("Dataset %s", dataset)
    logger.info("Subset %s", subset)

    # Include complex_mode in checkpoint name to avoid overwriting
    complex_suffix = "_complex" if getattr(args, "complex_mode", False) else ""
    window_suffix = f"_win{args.seq_in_len}"
    run_tag = getattr(args, "run_tag", "").strip()
    safe_run_tag = "".join(
        c if (c.isalnum() or c in ("-", "_", ".")) else "_"
        for c in run_tag
    )
    tag_suffix = f"_{safe_run_tag}" if safe_run_tag else ""
    save = (
        f"./checkpoints/{dataset}_{subset}{complex_suffix}{window_suffix}{tag_suffix}.pt"
        if subset
        else f"./checkpoints/{dataset}{complex_suffix}{window_suffix}{tag_suffix}.pt"
    )

    (
        train_dataloader,
        val_dataloader,
        test_dataloader,
        edge_index,
        edge_weight,
        num_nodes,
        labels,
        train_sampler,
    ) = prepare_data(
        dataset,
        f"{subset}_" if subset else "",
        args.batch_size,
        args.seq_in_len,
        distributed=getattr(args, "distributed", False),
        rank=getattr(args, "rank", 0),
        world_size=getattr(args, "world_size", 1),
    )

    logger.info("edge_index: %s", edge_index.shape)
    logger.info("edge_weight: %s", edge_weight.shape)
    logger.info("labels: %s", labels.shape)

    gcn_true = False if edge_weight.shape[0] == 0 else True

    model = gtnet(
        args.device,
        num_nodes,
        edge_index,
        edge_weight,
        args.seq_in_len,
        gcn_true,
        layers=getattr(args, "teacher_layers", 3),
        complex_mode=getattr(args, "complex_mode", False),
        resonance_alpha=getattr(args, "resonance_alpha", 0.5),
        resonance_beta=getattr(args, "resonance_beta", 0.5),
        recombine_mode=getattr(args, "recombine_mode", "magnitude"),
    )
    model = model.to(args.device)

    # DistributedDataParallel (preferred when launched with torchrun)
    if getattr(args, "distributed", False):
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=True,
        )
        logger.info("Using DistributedDataParallel on rank %d / %d", args.rank, args.world_size)
    # Fallback to DataParallel when multiple GPUs but not using torchrun
    elif is_cuda_device(args.device) and torch.cuda.device_count() > 1:
        device_ids = list(range(torch.cuda.device_count()))
        model = torch.nn.DataParallel(model, device_ids=device_ids)
        logger.info("Using DataParallel on GPUs: %s", device_ids)

    nParams = sum([p.nelement() for p in model.parameters()])

    logger.info("-" * 89)
    logger.info("Number of model parameters is %s", nParams)

    # Log file path
    log_file = save.replace(".pt", "_training_log.json")
    
    # Measure teacher training time (wall clock) for this subset
    if not os.path.exists(save) or args.retrain:
        teacher_train_start = time.time()
        _training_logs, checkpoint_saved = train_and_evaluate(
            model,
            args.device,
            train_dataloader,
            val_dataloader,
            test_dataloader,
            args.epochs,
            save,
            accum_steps=getattr(args, "accum_steps", 1),
            train_sampler=train_sampler,
            is_main=(args.rank == 0),
            log_file=log_file,
        )
        train_time = time.time() - teacher_train_start
        logger.info("Total teacher training time for subset %s: %.2f seconds", subset, train_time)
        if not checkpoint_saved:
            logger.warning(
                "No checkpoint was saved for this run (non-finite validation or no improvement). "
                "Skipping inference for this configuration."
            )
            return None
    else:
        # No teacher training performed in this run (using existing checkpoint)
        train_time = 0.0
        checkpoint_saved = os.path.exists(save)

    # Synchronize and exit early for non-zero ranks to avoid duplicate eval/inference
    if getattr(args, "distributed", False):
        dist.barrier()
        if args.rank != 0:
            return None
        # Rank 0 continues; unwrap model for single-process inference
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model_for_inference = model.module
        else:
            model_for_inference = model
    else:
        model_for_inference = model

    # Load the best saved model.
    # PyTorch 2.6 defaults to weights_only=True; allow loading full pickled module from a trusted source.
    if not os.path.exists(save):
        logger.warning(
            f"No checkpoint file found at {save}. "
            "Training likely produced only non-finite losses. "
            "Skipping GKD/student/anomaly stages for this subset."
        )
        return None

    with open(save, "rb") as f:
        model = torch.load(f, map_location=args.device, weights_only=False)

    # Re-wrap for multi-GPU inference/training if a checkpoint was loaded
    model = model.to(args.device)
    if getattr(args, "distributed", False):
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=True,
        )
        logger.info("Using DistributedDataParallel on rank %d / %d", args.rank, args.world_size)
    # DataParallel disabled to keep inference single-process/single-GPU after DDP teardown

    # Guard against loading mismatched checkpoints (e.g., different seq_in_len)
    if getattr(model, "seq_length", args.seq_in_len) != args.seq_in_len:
        logger.error(
            "Checkpoint sequence length %s does not match requested seq_in_len %s. "
            "Please retrain with matching settings.",
            getattr(model, "seq_length", "unknown"),
            args.seq_in_len,
        )
        return None

    # ------------------------------------------------------------------
    # Optional: use TEACHER directly for anomaly detection (no student)
    # ------------------------------------------------------------------
    if getattr(args, "classifier_model", "student") == "teacher":
        logger.info("-" * 89)
        logger.info("Using TEACHER model for anomaly detection (skipping GKD student).")

        def test_teacher(model, dataloader, device, dataset_name=""):
            """Test teacher model for inference with throughput metrics."""
            model.eval()
            preds, labels = [], []

            # Convert device string to torch.device if needed
            if isinstance(device, str):
                device_obj = torch.device(device)
            else:
                device_obj = device

            # Throughput metrics
            inference_times = []
            total_samples = 0
            total_time = 0.0

            with torch.no_grad():
                for batch_idx, (X, Y) in enumerate(dataloader):
                    # Move to device
                    X = X.to(device_obj, dtype=torch.float)
                    Y = Y.to(device_obj, dtype=torch.float)

                    # Match trainer: add channel dim so input is [B, 1, N, T]
                    X = X.unsqueeze(1)

                    # Measure inference time
                    if device_obj.type == "cuda":
                        torch.cuda.synchronize()
                    batch_start = time.time()

                    # Forward through teacher; output shape [B, 1, N, 1]
                    out = model(X)
                    out = torch.squeeze(out)
                    if out.ndimension() == 1:
                        out = out.view(1, -1)
                    # Replace non-finite outputs to avoid NaNs downstream
                    out = torch.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6)
                    Y = torch.nan_to_num(Y, nan=0.0, posinf=1e6, neginf=-1e6)

                    if device_obj.type == "cuda":
                        torch.cuda.synchronize()
                    batch_time = time.time() - batch_start

                    preds.append(out.cpu())
                    labels.append(Y.cpu())

                    batch_size = X.shape[0]
                    per_sample_time = batch_time / batch_size
                    inference_times.extend([per_sample_time] * batch_size)
                    total_samples += batch_size
                    total_time += batch_time

            # Throughput statistics
            avg_time = np.mean(inference_times) if inference_times else 0.0
            median_time = np.median(inference_times) if inference_times else 0.0
            min_time = np.min(inference_times) if inference_times else 0.0
            max_time = np.max(inference_times) if inference_times else 0.0
            std_time = np.std(inference_times) if len(inference_times) > 1 else 0.0
            throughput = total_samples / total_time if total_time > 0 else 0.0

            logger.info("%s", "="*89)
            logger.info("Throughput Metrics (%s):", dataset_name)
            logger.info("%s", "="*89)
            logger.info("Total samples processed: %d", total_samples)
            logger.info("Total inference time: %.4f seconds", total_time)
            logger.info("Throughput: %.2f samples/second", throughput)
            logger.info("Average time per sample: %.4f ms", avg_time*1000)
            logger.info("Median time per sample: %.4f ms", median_time*1000)
            logger.info("Min time per sample: %.4f ms", min_time*1000)
            logger.info("Max time per sample: %.4f ms", max_time*1000)
            logger.info("Std dev time per sample: %.4f ms", std_time*1000)
            logger.info("%s", "="*89)

            return torch.cat(preds), torch.cat(labels), throughput

        logger.info("-" * 89)
        logger.info("Running TEACHER inference...")
        test_pred, test_true, test_throughput = test_teacher(
            model_for_inference, test_dataloader, args.device, dataset_name="Test"
        )
        val_pred, val_true, val_throughput = test_teacher(
            model_for_inference, val_dataloader, args.device, dataset_name="Validation"
        )

        # Clean any remaining NaNs/Infs before metrics
        test_pred = torch.nan_to_num(test_pred, nan=0.0, posinf=1e6, neginf=-1e6)
        val_pred = torch.nan_to_num(val_pred, nan=0.0, posinf=1e6, neginf=-1e6)
        test_true = torch.nan_to_num(test_true, nan=0.0, posinf=1e6, neginf=-1e6)
        val_true = torch.nan_to_num(val_true, nan=0.0, posinf=1e6, neginf=-1e6)

        # Convert to lists for compatibility with detect_anomaly
        test_result = [test_pred.tolist(), test_true.tolist()]
        val_result = [val_pred.tolist(), val_true.tolist()]

        # Compute MSE losses
        test_mse = torch.nn.functional.mse_loss(test_pred, test_true).item()
        val_mse = torch.nn.functional.mse_loss(val_pred, val_true).item()

        logger.info("-" * 89)
        logger.info("test_mse_loss %5.4f | val_mse_loss %5.4f", test_mse, val_mse)

        # Anomaly metrics for teacher
        all_metrics = {}
        for m in [0, 1, 2]:
            m_res = detect_anomaly(
                test_result,
                val_result,
                labels,
                args.seq_in_len,
                m,
                **scoring_kwargs(args),
            )
            all_metrics[m] = {
                "f1": m_res.get("f1", 0.0),
                "auc": m_res.get("auc", 0.0),
                "precision": m_res.get("precision", 0.0),
                "recall": m_res.get("recall", 0.0),
            }

        selected = all_metrics.get(args.metrics, all_metrics[0])

        logger.info("-" * 89)
        logger.info("Anomaly detection metrics by mode (metrics flag) for TEACHER:")
        metric_names = {
            0: "point-adjust F1",
            1: "point-wise F1",
            2: "composite F1",
        }
        for m in [0, 1, 2]:
            m_res = all_metrics[m]
            logger.info(
                "metrics=%d (%s): F1=%.4f, AUC=%.4f, Precision=%.4f, Recall=%.4f",
                m,
                metric_names[m],
                m_res["f1"],
                m_res["auc"],
                m_res["precision"],
                m_res["recall"],
            )

        # Create visualizations if requested
        if getattr(args, "save_visualizations", False):
            try:
                from src.visualize_anomalies import visualize_anomaly_detection
                
                logger.info("-" * 89)
                logger.info("Creating anomaly detection visualizations...")
                
                saved_files = visualize_anomaly_detection(
                    test_result=test_result,
                    val_result=val_result,
                    labels=labels,
                    window=args.seq_in_len,
                    dataset_name=dataset,
                    subset_name=subset,
                    output_dir="./visualization",
                    num_nodes_to_plot=getattr(args, "viz_num_nodes", None),  # None = all nodes
                    save_inputs=getattr(args, "save_viz_inputs", False),
                    metrics_mode=args.metrics,
                    **scoring_kwargs(args),
                )
                
                logger.info("Saved %d visualization files", len(saved_files))
            except Exception as e:
                logger.warning("Failed to create visualizations: %s", e)
                import traceback
                traceback.print_exc()

        return {
            "dataset": dataset,
            "subset": subset,
            "test_mse": test_mse,
            "val_mse": val_mse,
            "f1": selected["f1"],
            "auc": selected["auc"],
            "precision": selected["precision"],
            "recall": selected["recall"],
            "f1_point_adjust": all_metrics[0]["f1"],
            "f1_point_wise": all_metrics[1]["f1"],
            "f1_composite": all_metrics[2]["f1"],
            "test_throughput": test_throughput,
            "val_throughput": val_throughput,
            "train_time": train_time,
        }

    # -------------------------
    # Compute Graph Sketch for GKD Student (once, offline)
    # -------------------------
    def compute_graph_sketch(edge_index, num_nodes, K=5, strategy="degree_topk", seed=0):
        """
        Build a lightweight K-nearest-neighbor graph sketch for student model.
        Supports multiple approximation strategies:
        - degree_topk: global top-K nodes by degree (excluding self)
        - random: random-K nodes (excluding self)
        - adjacent_topk: true graph-adjacent neighbors first (ranked by degree), then degree fill
        
        Args:
            edge_index: Full edge index [2, E]
            num_nodes: Number of nodes
            K: Number of neighbors per node
            strategy: Sketch strategy name
            seed: Random seed for reproducible random sketching
            
        Returns:
            sketch_idx: [N, K] tensor of neighbor indices per node
        """
        K = max(1, int(K))
        strategy = str(strategy).lower()
        valid = {"degree_topk", "random", "adjacent_topk"}
        if strategy not in valid:
            raise ValueError(f"Unknown sketch strategy '{strategy}'. Expected one of {sorted(valid)}")

        # Compute node degrees
        degrees = torch.zeros(num_nodes)
        if edge_index.numel() > 0:
            src, dst = edge_index
            degrees.index_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
            degrees.index_add_(0, src, torch.ones_like(src, dtype=torch.float))

        # Rank by degree once for deterministic top-k filling
        degrees_sorted = torch.argsort(degrees, descending=True, stable=True)
        rng = torch.Generator(device="cpu")
        rng.manual_seed(int(seed))

        # Build undirected adjacency for adjacent_topk strategy
        adjacency = None
        if strategy == "adjacent_topk":
            adjacency = [set() for _ in range(num_nodes)]
            if edge_index.numel() > 0:
                src, dst = edge_index
                for s, d in zip(src.tolist(), dst.tolist()):
                    if s == d:
                        continue
                    adjacency[s].add(d)
                    adjacency[d].add(s)

        sketch_idx = []
        for node in range(num_nodes):
            if strategy == "degree_topk":
                ordered = [idx for idx in degrees_sorted.tolist() if idx != node]
            elif strategy == "random":
                ordered = [idx for idx in range(num_nodes) if idx != node]
                if ordered:
                    perm = torch.randperm(len(ordered), generator=rng).tolist()
                    ordered = [ordered[p] for p in perm]
            else:  # adjacent_topk
                local = sorted(
                    adjacency[node],
                    key=lambda n: (-float(degrees[n]), n),
                )
                local_set = set(local)
                fill = [
                    idx for idx in degrees_sorted.tolist()
                    if idx != node and idx not in local_set
                ]
                ordered = local + fill

            candidates = torch.tensor(ordered[:K], dtype=torch.long)
            # If we don't have enough neighbors, pad with the node itself
            if len(candidates) < K:
                candidates = torch.cat([
                    candidates,
                    torch.full((K - len(candidates),), node, dtype=torch.long)
                ])
            sketch_idx.append(candidates)
        
        return torch.stack(sketch_idx)  # [N, K]

    logger.info("-" * 89)
    sketch_k = getattr(args, "student_sketch_k", 5)
    sketch_strategy = getattr(args, "student_sketch_strategy", "degree_topk")
    logger.info(
        "Computing graph sketch for GKD student (strategy=%s, K=%d)...",
        sketch_strategy,
        sketch_k,
    )
    sketch_idx = compute_graph_sketch(
        edge_index,
        num_nodes,
        K=sketch_k,
        strategy=sketch_strategy,
        seed=getattr(args, "seed", 0),
    )
    sketch_idx = sketch_idx.to(args.device)
    logger.info("Graph sketch computed: shape %s", sketch_idx.shape)

    # -------------------------
    # Train GKD Student Model
    # -------------------------
    logger.info("-" * 89)
    student_save_path = save.replace(".pt", "_gkd_student.pt")
    
    # Re-seed again to fix student initialization deterministically
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Check if student checkpoint exists and retrain flag
    if not os.path.exists(student_save_path) or args.retrain:
        logger.info("Training GKD student model...")
        student = GKDStudent(
            num_nodes=num_nodes,
            input_len=args.seq_in_len,
            sketch_idx=sketch_idx,
            hidden_dim=getattr(args, "student_hidden_dim", 16),
            num_layers=getattr(args, "student_num_layers", 3),
            kernel_size=6,
            dropout=getattr(args, "student_dropout", 0.0),
        ).to(args.device)

        train_gkd_student(
            student=student,
            teacher=model,
            dataloader=train_dataloader,
            device=args.device,
            epochs=getattr(args, "student_epochs", 10),
            lr=1e-3,
            alpha=getattr(args, "gkd_alpha", 0.1),  # Weight for GKD loss
            beta=getattr(args, "kd_beta", 0.4),     # Weight for KD loss
            kernel_type=getattr(args, "student_kernel_type", "sigmoid"),  # 'sigmoid' or 'gaussian'
            t=1.0,          # Temperature for gaussian kernel (for kernel_type='gaussian')
            use_kd=True,    # Use additional KD loss
            tau=getattr(args, "student_tau", 4.0),     # Temperature for KD loss
            delta=getattr(args, "student_delta", 1.0), # Weighting factor for kernel loss
            val_dataloader=val_dataloader,             # Validation dataloader for early stopping
            early_stop_patience=getattr(args, "student_early_stop_patience", 3),
            early_stop_min_delta=1e-4,  # Minimum change to qualify as improvement
        )

        torch.save(student.state_dict(), student_save_path)
        logger.info("GKD student model saved to: %s", student_save_path)
    else:
        logger.info("Loading existing GKD student model from: %s", student_save_path)
        student = GKDStudent(
            num_nodes=num_nodes,
            input_len=args.seq_in_len,
            sketch_idx=sketch_idx,
            hidden_dim=getattr(args, "student_hidden_dim", 16),
            num_layers=getattr(args, "student_num_layers", 3),
            kernel_size=6,
            dropout=getattr(args, "student_dropout", 0.0),
        ).to(args.device)
        student.load_state_dict(torch.load(student_save_path, map_location=args.device))
        logger.info("GKD student model loaded from: %s", student_save_path)
    
    logger.info("-" * 89)

    # -------------------------
    # Test GKD Student Model
    # -------------------------
    def test_student(student, dataloader, device, dataset_name=""):
        """Test GKD student model for fast inference with throughput metrics."""
        student.eval()
        preds, labels = [], []
        
        # Convert device string to torch.device if needed
        if isinstance(device, str):
            device_obj = torch.device(device)
        else:
            device_obj = device
        
        # Throughput metrics
        inference_times = []
        total_samples = 0
        total_time = 0.0
        
        with torch.no_grad():
            for batch_idx, (X, Y) in enumerate(dataloader):
                # Move to device
                X = X.to(device_obj, dtype=torch.float).unsqueeze(1)  # [B, 1, N, T]
                
                # Measure inference time
                if device_obj.type == 'cuda':
                    torch.cuda.synchronize()
                batch_start = time.time()
                
                out = student(X)  # [B, N]
                
                if device_obj.type == 'cuda':
                    torch.cuda.synchronize()
                batch_time = time.time() - batch_start
                
                # Store predictions and labels
                preds.append(out.cpu())
                labels.append(Y.cpu())
                
                # Record timing metrics
                batch_size = X.shape[0]
                per_sample_time = batch_time / batch_size
                inference_times.extend([per_sample_time] * batch_size)
                total_samples += batch_size
                total_time += batch_time
        
        # Calculate throughput statistics
        avg_time = np.mean(inference_times) if inference_times else 0.0
        median_time = np.median(inference_times) if inference_times else 0.0
        min_time = np.min(inference_times) if inference_times else 0.0
        max_time = np.max(inference_times) if inference_times else 0.0
        std_time = np.std(inference_times) if len(inference_times) > 1 else 0.0
        throughput = total_samples / total_time if total_time > 0 else 0.0
        
        # Print throughput metrics
        print(f"\n{'='*89}")
        print(f"Throughput Metrics ({dataset_name}):")
        print(f"{'='*89}")
        print(f"Total samples processed: {total_samples}")
        print(f"Total inference time: {total_time:.4f} seconds")
        print(f"Throughput: {throughput:.2f} samples/second")
        print(f"Average time per sample: {avg_time*1000:.4f} ms")
        print(f"Median time per sample: {median_time*1000:.4f} ms")
        print(f"Min time per sample: {min_time*1000:.4f} ms")
        print(f"Max time per sample: {max_time*1000:.4f} ms")
        print(f"Std dev time per sample: {std_time*1000:.4f} ms")
        print(f"{'='*89}\n")

        # Return predictions, labels and throughput (samples/second)
        return torch.cat(preds), torch.cat(labels), throughput

    print("-" * 89)
    print("Running GKD student inference...")
    test_pred, test_true, test_throughput = test_student(
        student, test_dataloader, args.device, dataset_name="Test"
    )
    val_pred, val_true, val_throughput = test_student(
        student, val_dataloader, args.device, dataset_name="Validation"
    )

    # Convert to lists for compatibility with detect_anomaly
    test_result = [test_pred.tolist(), test_true.tolist()]
    val_result = [val_pred.tolist(), val_true.tolist()]

    # Compute MSE losses
    test_mse = torch.nn.functional.mse_loss(test_pred, test_true).item()
    val_mse = torch.nn.functional.mse_loss(val_pred, val_true).item()

    print("-" * 89)
    print(
        "test_mse_loss {:5.4f} | val_mse_loss {:5.4f}".format(
            test_mse, val_mse
        )
    )

    # ------------------------------------------------------------------
    # Compute anomaly metrics for all metric modes (0, 1, 2)
    # 0: point-adjust F1
    # 1: point-wise F1
    # 2: composite F1
    # ------------------------------------------------------------------
    all_metrics = {}
    for m in [0, 1, 2]:
        m_res = detect_anomaly(
            test_result,
            val_result,
            labels,
            args.seq_in_len,
            m,
            **scoring_kwargs(args),
        )
        all_metrics[m] = {
            "f1": m_res.get("f1", 0.0),
            "auc": m_res.get("auc", 0.0),
            "precision": m_res.get("precision", 0.0),
            "recall": m_res.get("recall", 0.0),
        }

    # Select the primary metric according to args.metrics (for backward compatibility)
    selected = all_metrics.get(args.metrics, all_metrics[0])

    # Print all F1 variants for this subset
    print("-" * 89)
    print("Anomaly detection metrics by mode (metrics flag) for GKD student:")
    metric_names = {
        0: "point-adjust F1",
        1: "point-wise F1",
        2: "composite F1",
    }
    for m in [0, 1, 2]:
        m_res = all_metrics[m]
        print(
            f"metrics={m} ({metric_names[m]}): "
            f"F1={m_res['f1']:.4f}, AUC={m_res['auc']:.4f}, "
            f"Precision={m_res['precision']:.4f}, Recall={m_res['recall']:.4f}"
        )

    # Create visualizations if requested
    if getattr(args, "save_visualizations", False):
        try:
            from src.visualize_anomalies import visualize_anomaly_detection
            
            print("-" * 89)
            print("Creating anomaly detection visualizations...")
            
            saved_files = visualize_anomaly_detection(
                test_result=test_result,
                val_result=val_result,
                labels=labels,
                window=args.seq_in_len,
                dataset_name=dataset,
                subset_name=subset,
                output_dir="./visualization",
                num_nodes_to_plot=getattr(args, "viz_num_nodes", None),  # None = all nodes
                save_inputs=getattr(args, "save_viz_inputs", False),
                metrics_mode=args.metrics,
                **scoring_kwargs(args),
            )
            
            print(f"Saved {len(saved_files)} visualization files")
        except Exception as e:
            print(f"Warning: Failed to create visualizations: {e}")
            import traceback
            traceback.print_exc()

    return {
        "dataset": dataset,
        "subset": subset,
        "test_mse": test_mse,
        "val_mse": val_mse,
        # Primary metric (corresponding to args.metrics)
        "f1": selected["f1"],
        "auc": selected["auc"],
        "precision": selected["precision"],
        "recall": selected["recall"],
        # All F1 variants for convenience
        "f1_point_adjust": all_metrics[0]["f1"],
        "f1_point_wise": all_metrics[1]["f1"],
        "f1_composite": all_metrics[2]["f1"],
        # Throughput (samples/second) from student inference
        "test_throughput": test_throughput,
        "val_throughput": val_throughput,
        # Teacher training time for this subset in this run (seconds)
        "train_time": train_time,
    }


def create_directories(folders):
    for folder in folders:
        os.makedirs(folder, exist_ok=True)


if __name__ == "__main__":
    folders = ["checkpoints", "experiment_results", "data", "preprocessed_data", "visualization"]
    create_directories(folders)

    parser = argparse.ArgumentParser(
        description="Entropy Causal Graph for Multivariate Anomaly Detection"
    )
    parser.add_argument("--dataset", type=str, default="HTTP2DoS", help="dataset location")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--accum_steps", type=int, default=1, help="gradient accumulation steps (micro-batches per optimizer step)")
    parser.add_argument("--epochs", type=int, default=10, help="number of epochs")
    parser.add_argument(
        "--device", type=str, default="cpu", help="device (e.g., cuda:0)"
    )
    parser.add_argument(
        "--skip_subsets",
        type=str,
        default="",
        help="Comma-separated list of subset IDs to skip when running with --subset ALL",
    )
    parser.add_argument("--dist_backend", type=str, default="nccl", help="distributed backend")
    parser.add_argument("--local_rank", type=int, default=-1, help="local rank passed from torchrun")
    parser.add_argument(
        "--seq_in_len", type=int, default=15, help="input sequence length"
    )
    parser.add_argument("--subset", type=str, default="", help="sub-dataset (empty string for HTTP2DoS default)")
    parser.add_argument("--seed", type=int, default=0, help="random stabilizer")
    parser.add_argument("--retrain", action="store_true", help="retraining")
    parser.add_argument(
        "--run_tag",
        type=str,
        default="",
        help="Optional tag appended to checkpoint names to isolate ablation runs",
    )
    parser.add_argument(
        "--metrics",
        type=int,
        choices=[0, 1, 2],
        default=0,
        help="Choose the metrics: 0 for point-adjust F1, 1 for point-wise F1, 2 for composite F1",
    )
    parser.add_argument(
        "--score_agg",
        type=str,
        choices=["max", "mean", "topk"],
        default="max",
        help="How to aggregate node scores into a single timestep score",
    )
    parser.add_argument(
        "--score_topk",
        type=int,
        default=3,
        help="k for topk aggregation when score_agg=topk",
    )
    parser.add_argument(
        "--score_smooth",
        type=str,
        choices=["none", "mean", "median"],
        default=None,
        help=(
            "Temporal smoothing to apply to aggregated scores (default: none). "
            "'mean' and 'median' are centered and therefore read values after the "
            "scored timestep; they are not used in any reported experiment and "
            "are incompatible with --real_time"
        ),
    )
    parser.add_argument(
        "--score_smooth_k",
        type=int,
        default=5,
        help="Window size for score smoothing",
    )
    # Scoring mode: retrospective by default, real-time when requested.
    parser.add_argument(
        "--real_time",
        "--real-time",
        action="store_true",
        help=(
            "Score causally and freeze the operating threshold before testing. "
            "Sets --error_norm relative, --score_scale relative, "
            "--score_window 512, --pot_val, --pot_init 0.99, --pot_tail 0.005, "
            "and --score_smooth none. Any of these passed explicitly wins"
        ),
    )
    parser.add_argument(
        "--error_norm",
        type=str,
        choices=["global", "relative"],
        default=None,
        help=(
            "Per-node error normalization (default: global, or relative under "
            "--real_time). 'global' rescales over the complete scored interval; "
            "'relative' subtracts the trailing median of each node's own "
            "preceding errors"
        ),
    )
    parser.add_argument(
        "--score_scale",
        type=str,
        choices=["global", "relative"],
        default=None,
        help=(
            "Aggregate score scaling (default: global, or relative under "
            "--real_time). 'global' applies min-max over the complete scored "
            "interval; 'relative' subtracts the trailing median of the preceding "
            "scores"
        ),
    )
    parser.add_argument(
        "--score_window",
        type=int,
        default=None,
        help=(
            "Trailing history length used by the 'relative' transforms "
            "(default: 512)"
        ),
    )
    parser.add_argument(
        "--pot_val",
        "--pot-val",
        action="store_true",
        default=None,
        help=(
            "Fit POT on validation scores only and apply the result unchanged to "
            "the test split, so one threshold is shared by all three evaluation "
            "protocols. Without it, POT seeds an F1 search against the test labels"
        ),
    )
    parser.add_argument(
        "--pot_init",
        "--pot-init",
        type=float,
        default=None,
        help=(
            "POT initial upper-tail level as a fraction in (0,1) "
            "(default: 0.98, or 0.99 under --real_time)"
        ),
    )
    parser.add_argument(
        "--pot_tail",
        "--pot-tail",
        type=float,
        default=None,
        help=(
            "POT target exceedance risk; must satisfy 0 < tail < 1 - init "
            "(default: 0.001, or 0.005 under --real_time)"
        ),
    )
    # Complex-mode options
    parser.add_argument(
        "--complex_mode",
        action="store_true",
        help="Enable complex-valued model (real+imag states with complex GCN)",
    )
    parser.add_argument(
        "--recombine_mode",
        type=str,
        choices=["magnitude", "concat"],
        default="magnitude",
        help="How to recombine real/imag before the head",
    )
    parser.add_argument(
        "--resonance_alpha",
        type=float,
        default=0.7,
        help="Weight for magnitude similarity in resonance kernel",
    )
    parser.add_argument(
        "--resonance_beta",
        type=float,
        default=0.3,
        help="Weight for phase alignment in resonance kernel",
    )
    parser.add_argument(
        "--teacher_layers",
        type=int,
        default=3,
        help="Number of temporal-graph layers in the teacher cgcn",
    )
    # Model selection for anomaly classification
    parser.add_argument(
        "--classifier_model",
        type=str,
        choices=["student", "teacher"],
        default="student",
        help="Which model to use for anomaly detection: 'student' (GKD student) or 'teacher' (cgcn teacher)",
    )

    # GKD student hyperparameters (for distillation and student capacity)
    parser.add_argument(
        "--gkd_alpha",
        type=float,
        default=0.1,
        help="Weight for GKD loss in student training",
    )
    parser.add_argument(
        "--kd_beta",
        type=float,
        default=0.7,
        help="Weight for KD loss in student training",
    )
    parser.add_argument(
        "--student_hidden_dim",
        type=int,
        default=32,
        help="Hidden dimension size for GKD student",
    )
    parser.add_argument(
        "--student_num_layers",
        type=int,
        default=3,
        help="Number of layers in GKD student",
    )
    parser.add_argument(
        "--student_dropout",
        type=float,
        default=0.0,
        help="Dropout rate for GKD student",
    )
    parser.add_argument(
        "--student_epochs",
        type=int,
        default=10,
        help="Number of epochs for GKD student training",
    )
    parser.add_argument(
        "--student_early_stop_patience",
        type=int,
        default=5,
        help="Early stopping patience for GKD student based on validation loss",
    )
    parser.add_argument(
        "--student_kernel_type",
        type=str,
        choices=["sigmoid", "gaussian"],
        default="sigmoid",
        help="Kernel type for GKD loss",
    )
    parser.add_argument(
        "--student_tau",
        type=float,
        default=4.0,
        help="Temperature for KD loss in student training",
    )
    parser.add_argument(
        "--student_delta",
        type=float,
        default=1.0,
        help="Weighting factor for kernel loss term in student training",
    )
    parser.add_argument(
        "--student_sketch_k",
        type=int,
        default=5,
        help="Number of neighbors per node in student graph sketch approximation",
    )
    parser.add_argument(
        "--student_sketch_strategy",
        type=str,
        choices=["degree_topk", "random", "adjacent_topk"],
        default="degree_topk",
        help="Graph sketch strategy for student approximation",
    )
    
    # Visualization options
    parser.add_argument(
        "--save_visualizations",
        action="store_true",
        help="Save anomaly detection visualizations to ./visualization directory",
    )
    parser.add_argument(
        "--viz_num_nodes",
        type=int,
        default=None,
        help="Number of nodes to visualize (None = all nodes). Selects nodes with highest anomaly rates.",
    )
    parser.add_argument(
        "--save_viz_inputs",
        action="store_true",
        help="Save visualization inputs to files for offline loading and testing",
    )

    args = parser.parse_args()

    # --real_time is shorthand for the calibration reported as the real-time mode.
    # These settings carry a sentinel default, so anything passed explicitly is
    # left alone and each one stays available on its own for ablations.
    mode_defaults = {
        "error_norm": "relative" if args.real_time else "global",
        "score_scale": "relative" if args.real_time else "global",
        "score_window": 512,
        "pot_val": bool(args.real_time),
        "pot_init": 0.99 if args.real_time else 0.98,
        "pot_tail": 0.005 if args.real_time else 0.001,
        "score_smooth": "none",
    }
    for name, value in mode_defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)

    if args.score_smooth != "none" and args.pot_val:
        parser.error(
            "--score_smooth %s is centered and reads scores after the scored "
            "timestep, which contradicts the causal scoring that --pot_val "
            "calibrates for; pass --score_smooth none" % args.score_smooth
        )

    # Checked here as well as at scoring time, so an unusable tail setting is
    # reported before training rather than after it.
    try:
        validate_pot_options(args.pot_init, args.pot_tail)
    except ValueError as exc:
        parser.error(str(exc))

    # Distributed initialization (torchrun)
    args.distributed = False
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.distributed = True
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        # torchrun sets LOCAL_RANK
        args.local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
        dist.init_process_group(backend=args.dist_backend, init_method="env://")
    else:
        args.rank = 0
        args.world_size = 1
        if args.local_rank == -1:
            args.local_rank = 0

    # Set device for this process
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.local_rank if args.distributed else 0 if args.device == "cuda" else int(args.device.split(":")[1]) if ":" in args.device else 0)
        args.device = torch.device(f"cuda:{torch.cuda.current_device()}")
    else:
        args.device = torch.device("cpu")

    # Configure seeds and determinism once here as well, so direct CLI runs
    # behave identically to sweep-driven calls to start(args).
    configure_training_env(args)

    if args.subset == "ALL":
        # Run all subsets for the dataset
        if args.dataset == "SMAP":
            subsets = [
                "P-1", "P-2", "P-3", "P-4", "P-7", 
                "S-1", "S-2", "A-1", "A-2", "A-3", "A-4", 
                "G-1", "G-2", "G-3", "G-4", "G-6", "G-7", 
                "D-1", "D-2", "D-3", "D-4", "D-5", "D-6", "D-7", "D-8", "D-9", 
                "E-1", "E-2", "E-3", "E-4", "E-5", "E-6", "E-7", "E-8", "E-9", "E-10", "E-11", "E-12", "E-13",
                "F-1", "F-2", "F-3", "T-1", "T-2", "T-3"
            ]
        elif args.dataset == "MSL":
            subsets = [
                "M-1", "M-2", "M-3", "M-4", "M-5", "M-6", "M-7", 
                "F-4", "F-5", "F-7", "F-8", 
                "P-10", "P-11", "P-14", "P-15", 
                "T-4", "T-5", "T-8", "T-9", "T-12", "T-13", 
                "D-14", "D-15", "D-16", 
                "C-1", "C-2"
            ]
        elif args.dataset == "SMD":
            subsets = [f"machine-{i}-{j}" for i in range(1, 4) for j in range(1, 10)]
        elif args.dataset == "HTTP2DoS":
            # Auto-discover subsets from preprocessed_data directory
            subsets = discover_HTTP2DoS_subsets()
            if not subsets:
                print(f"No HTTP2DoS subsets found. Please run main_preprocess_multipart.py first.")
                import sys
                sys.exit(1)
            # Allow skipping specific subsets if provided
            if getattr(args, "skip_subsets", ""):
                skip_list = [s.strip() for s in args.skip_subsets.split(",") if s.strip()]
                subsets = [s for s in subsets if s not in skip_list]
                print(f"Skipping subsets: {skip_list}. Remaining: {len(subsets)}")
        else:
            print(f"Unknown dataset {args.dataset} for 'ALL' subsets. Running standard start.")
            start(args)
            import sys
            sys.exit(0)
            
        print(f"Running all {len(subsets)} subsets for dataset {args.dataset}...")
        
        results = []
        import copy
        
        for subset in subsets:
            print(f"\n{'#'*80}")
            print(f"PROCESSING SUBSET: {subset}")
            print(f"{'#'*80}\n")
            
            # Create a copy of args with the current subset
            current_args = copy.deepcopy(args)
            current_args.subset = subset
            
            try:
                result = start(current_args)
                results.append(result)
            except Exception as e:
                print(f"Error processing subset {subset}: {e}")
                import traceback
                traceback.print_exc()
        
        # Aggregate and print summary results
        print(f"\n\n{'='*80}")
        print(f"FINAL SUMMARY FOR DATASET {args.dataset}")
        print(f"{'='*80}")
        
        # Include all F1 variants, throughput (samples/second) and teacher training time per subset
        print(
            f"{'Subset':<15} | "
            f"{'F1(m0)':<10} | {'F1(m1)':<10} | {'F1(m2)':<10} | "
            f"{'AUC':<10} | "
            f"{'Precision':<10} | {'Recall':<10} | "
            f"{'TrainTime(s)':<13} | {'Thr/s(test)':<12}"
        )
        print("-" * 150)
        
        f1_m0_scores = []
        f1_m1_scores = []
        f1_m2_scores = []
        auc_scores = []
        precisions = []
        recalls = []
        train_times = []
        thr_scores = []
        
        for res in results:
            if res:
                thr = res.get("test_throughput", 0.0)
                train_t = res.get("train_time", 0.0)
                # Fall back to primary F1 if specific variants are missing
                f1_m0 = res.get("f1_point_adjust", res.get("f1", 0.0))
                f1_m1 = res.get("f1_point_wise", res.get("f1", 0.0))
                f1_m2 = res.get("f1_composite", res.get("f1", 0.0))
                auc = res.get("auc", 0.0)
                prec = res.get("precision", 0.0)
                rec = res.get("recall", 0.0)
                
                print(
                    f"{res['subset']:<15} | "
                    f"{f1_m0:.4f}     | {f1_m1:.4f}     | {f1_m2:.4f}     | "
                    f"{auc:.4f}     | "
                    f"{prec:.4f}     | {rec:.4f}     | "
                    f"{train_t:>11.2f}   | {thr:>10.2f}"
                )
                f1_m0_scores.append(f1_m0)
                f1_m1_scores.append(f1_m1)
                f1_m2_scores.append(f1_m2)
                auc_scores.append(auc)
                precisions.append(prec)
                recalls.append(rec)
                train_times.append(train_t)
                thr_scores.append(thr)
        
        print("-" * 150)
        if f1_m0_scores:
            avg_f1_m0 = np.mean(f1_m0_scores)
            avg_f1_m1 = np.mean(f1_m1_scores)
            avg_f1_m2 = np.mean(f1_m2_scores)
            avg_auc = np.mean(auc_scores)
            avg_precision = np.mean(precisions)
            avg_recall = np.mean(recalls)
            avg_train_time = np.mean(train_times) if train_times else 0.0
            avg_throughput = np.mean(thr_scores) if thr_scores else 0.0
            
            print(
                f"{'AVERAGE':<15} | "
                f"{avg_f1_m0:.4f}     | {avg_f1_m1:.4f}     | {avg_f1_m2:.4f}     | "
                f"{avg_auc:.4f}     | "
                f"{avg_precision:.4f}     | {avg_recall:.4f}     | "
                f"{avg_train_time:>11.2f}   | "
                f"{avg_throughput:>10.2f}"
            )
            
            # Save aggregated results to JSON
            import json
            aggregated_results = {
                "dataset": args.dataset,
                "num_subsets": len(results),
                "subsets": [res["subset"] for res in results if res],
                "metrics": {
                    "f1_point_adjust": {
                        "mean": avg_f1_m0,
                        "std": np.std(f1_m0_scores),
                        "values": f1_m0_scores,
                    },
                    "f1_point_wise": {
                        "mean": avg_f1_m1,
                        "std": np.std(f1_m1_scores),
                        "values": f1_m1_scores,
                    },
                    "f1_composite": {
                        "mean": avg_f1_m2,
                        "std": np.std(f1_m2_scores),
                        "values": f1_m2_scores,
                    },
                    "auc": {
                        "mean": avg_auc,
                        "std": np.std(auc_scores),
                        "values": auc_scores,
                    },
                    "precision": {
                        "mean": avg_precision,
                        "std": np.std(precisions),
                        "values": precisions,
                    },
                    "recall": {
                        "mean": avg_recall,
                        "std": np.std(recalls),
                        "values": recalls,
                    },
                    "train_time_seconds": {
                        "mean": avg_train_time,
                        "total": np.sum(train_times) if train_times else 0.0,
                        "values": train_times,
                    },
                    "throughput_samples_per_sec": {
                        "mean": avg_throughput,
                        "std": np.std(thr_scores) if thr_scores else 0.0,
                        "values": thr_scores,
                    },
                },
                "per_subset_results": results,
            }
            
            results_file = f"./experiment_results/{args.dataset}_aggregated_metrics.json"
            os.makedirs("./experiment_results", exist_ok=True)
            with open(results_file, "w") as f:
                json.dump(aggregated_results, f, indent=2)
            print(f"\n[+] Aggregated results saved to: {results_file}")
            
        print(f"{'='*80}\n")
        
    else:
        start(args)

    if getattr(args, "distributed", False) and dist.is_initialized():
        dist.destroy_process_group()
