"""
Latent Derivative Anomaly Scoring for detecting dynamic regime shifts.

This method computes temporal derivatives of latent embeddings to detect
anomalies that manifest as sudden changes in the system's internal dynamics.
"""
import numpy as np
import torch
import torch.nn.functional as F
from src.latent_trajectory_scoring import extract_latent_embeddings


def compute_latent_derivative_scores(
    teacher_model,
    val_dataloader,
    test_dataloader,
    device,
    layer_idx=-1,
    normalization='minmax',
):
    """
    Main function to compute latent-derivative anomaly scores.
    
    Args:
        teacher_model: Trained cgcn teacher model
        val_dataloader: Validation dataloader (for learning normal dynamics)
        test_dataloader: Test dataloader (for scoring)
        device: Device
        layer_idx: Which layer to extract latent embeddings from (-1 = last)
        normalization: Normalization method ('minmax', 'mad', or 'percentile')
    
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
    
    print(f"Validation latents shape: {val_latents.shape}")
    print(f"Test latents shape: {test_latents.shape}")
    
    # Compute first-order temporal derivatives
    print("Computing temporal derivatives...")
    
    # Validation derivatives
    val_diff = val_latents[1:] - val_latents[:-1]  # [T_val-1, N, C]
    val_derivative_scores = np.linalg.norm(val_diff, axis=(1, 2))  # [T_val-1]
    # Pad with first value to maintain length
    val_scores = np.concatenate([[val_derivative_scores[0]], val_derivative_scores])
    
    # Test derivatives
    test_diff = test_latents[1:] - test_latents[:-1]  # [T_test-1, N, C]
    test_derivative_scores = np.linalg.norm(test_diff, axis=(1, 2))  # [T_test-1]
    # Pad with first value to maintain length
    test_scores = np.concatenate([[test_derivative_scores[0]], test_derivative_scores])
    
    # Normalize scores
    print(f"Normalizing scores using {normalization} method...")
    
    if normalization == 'minmax':
        # Min-max normalization
        val_min, val_max = val_scores.min(), val_scores.max()
        test_min, test_max = test_scores.min(), test_scores.max()
        
        val_scores = (val_scores - val_min) / (val_max - val_min + 1e-8)
        test_scores = (test_scores - test_min) / (test_max - test_min + 1e-8)
        
    elif normalization == 'mad':
        # Median Absolute Deviation normalization
        from src.detect_anomaly import mad
        
        val_scores = mad(val_scores)
        test_scores = mad(test_scores)
        
        # Then min-max to [0, 1]
        val_scores = (val_scores - val_scores.min()) / (val_scores.max() - val_scores.min() + 1e-8)
        test_scores = (test_scores - test_scores.min()) / (test_scores.max() - test_scores.min() + 1e-8)
        
    elif normalization == 'percentile':
        # Percentile-based clipping
        val_p5, val_p95 = np.percentile(val_scores, [5, 95])
        test_p5, test_p95 = np.percentile(test_scores, [5, 95])
        
        val_scores = np.clip(val_scores, val_p5, val_p95)
        test_scores = np.clip(test_scores, test_p5, test_p95)
        
        # Min-max normalize
        val_scores = (val_scores - val_scores.min()) / (val_scores.max() - val_scores.min() + 1e-8)
        test_scores = (test_scores - test_scores.min()) / (test_scores.max() - test_scores.min() + 1e-8)
    
    # Print statistics
    print("\nValidation latent derivative score stats:")
    print(f"  mean={np.mean(val_scores):.6f}")
    print(f"  std={np.std(val_scores):.6f}")
    print(f"  min={np.min(val_scores):.6f}")
    print(f"  max={np.max(val_scores):.6f}")
    print(f"  median={np.median(val_scores):.6f}")
    
    print("\nTest latent derivative score stats:")
    print(f"  mean={np.mean(test_scores):.6f}")
    print(f"  std={np.std(test_scores):.6f}")
    print(f"  min={np.min(test_scores):.6f}")
    print(f"  max={np.max(test_scores):.6f}")
    print(f"  median={np.median(test_scores):.6f}")
    
    return test_scores, val_scores

