import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
import logging
from datetime import datetime

# Basic logger setup (only if root not configured)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
logger = logging.getLogger(__name__)


def test(model, device, test_dataloader):
    loss_func = nn.MSELoss(reduction="sum").to(device)
    total_loss_mse = 0
    t_test_predicted_list, t_test_ground_list = [], []
    
    # Performance measurement
    inference_times = []
    total_samples = 0
    start_time = time.time()
    logger.info("[test] starting inference")

    for batch_idx, (X, Y) in enumerate(test_dataloader):
        X, Y = [item.to(device, dtype=torch.float) for item in [X, Y]]

        with torch.no_grad():
            batch_start = time.time()
            X = torch.unsqueeze(X, dim=1)
            output = model(X)
            output = torch.squeeze(output)

            loss = loss_func(output, Y)
            total_loss_mse += loss.item()

            if output.ndimension() == 1:
                output = output.view(1, -1)

            if len(t_test_predicted_list) <= 0:
                t_test_predicted_list = output
                t_test_ground_list = Y
            else:
                t_test_predicted_list = torch.cat(
                    (t_test_predicted_list, output), dim=0
                )
                t_test_ground_list = torch.cat((t_test_ground_list, Y), dim=0)
            
            # Measure inference time per sample
            batch_size = output.shape[0]
            batch_time = time.time() - batch_start
            per_sample_time = batch_time / batch_size
            inference_times.extend([per_sample_time] * batch_size)
            total_samples += batch_size
            
            # Progress indicator every 100 samples
            if total_samples % 100 == 0:
                elapsed = time.time() - start_time
                logger.info(
                    "[test] processed %d samples in %.2fs (%.1f samples/s, avg: %.2f ms/sample)",
                    total_samples,
                    elapsed,
                    total_samples / elapsed,
                    np.mean(inference_times[-100:]) * 1000,
                )

    test_predicted_list = t_test_predicted_list.tolist()
    test_ground_list = t_test_ground_list.tolist()

    avg_loss_mse = total_loss_mse / len(test_dataloader)
    
    # Print performance metrics (matching fast inference format)
    total_time = time.time() - start_time
    avg_time = np.mean(inference_times) if inference_times else 0
    median_time = np.median(inference_times) if inference_times else 0
    
    logger.info("✓ Full cgcn inference completed: %d samples", total_samples)
    logger.info("  Total time: %.3fs", total_time)
    logger.info("  Average time per sample: %.2f ms", avg_time * 1000)
    logger.info("  Median time per sample: %.2f ms", median_time * 1000)
    logger.info("  Throughput: %.1f samples/s", total_samples / total_time)
    logger.info("=" * 89)
    
    return avg_loss_mse, [test_predicted_list, test_ground_list]


def evaluate(model, device, eval_dataloader):
    loss_func = nn.MSELoss(reduction="sum").to(device)
    model.eval()
    total_loss_mse = 0
    start_time = time.time()
    total_samples = 0

    for X, Y in eval_dataloader:
        X, Y = [item.to(device, dtype=torch.float) for item in [X, Y]]

        with torch.no_grad():
            X = torch.unsqueeze(X, dim=1)
            output = model(X)
            output = torch.squeeze(output)
            loss = loss_func(output, Y)
            total_loss_mse += loss.item()
            total_samples += output.shape[0]

    elapsed = time.time() - start_time
    logger.info("[eval] %d samples in %.2fs (%.1f samples/s)",
                total_samples, elapsed, total_samples / elapsed)

    avg_loss_mse = total_loss_mse / len(eval_dataloader)
    return avg_loss_mse


def train(model, device, train_dataloader, epoch=None, total_epochs=None, accum_steps=1):
    """
    Single-epoch training loop.

    Uses a lower learning rate and gradient clipping for complex-mode models
    to improve numerical stability.
    """
    loss_func = nn.MSELoss(reduction="sum").to(device)
    model.train()
    total_loss = 0

    # Use smaller LR for complex-valued models, default LR otherwise
    is_complex = getattr(model, "complex_mode", False)
    #lr = 1e-4 if is_complex else 1e-3
    lr = 0.00001
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0)

    num_batches = len(train_dataloader)
    start_time = time.time()
    logger.info("[train] epoch %s/%s start - %d batches",
                epoch if epoch is not None else "?",
                total_epochs if total_epochs is not None else "?",
                num_batches)
    optimizer.zero_grad(set_to_none=True)
    for batch_idx, (X, Y) in enumerate(train_dataloader):
        X, Y = [item.to(device, dtype=torch.float) for item in [X, Y]]

        X = torch.unsqueeze(X, dim=1)
        output = model(X)
        output = torch.squeeze(output)

        loss = loss_func(output, Y)
        # Scale loss for gradient accumulation so overall magnitude stays the same
        loss_scaled = loss / accum_steps
        loss_scaled.backward()

        # Step every accum_steps or on the last batch
        if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == num_batches:
            # Gradient clipping to reduce risk of exploding gradients / NaNs
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()

        elapsed = time.time() - start_time
        #logger.info("[train] epoch %s/%s batch %d/%d loss %.4f elapsed %.1fs",
        #            epoch if epoch is not None else "?",
        #            total_epochs if total_epochs is not None else "?",
        #            batch_idx + 1, num_batches, loss.item(), elapsed)

    avg_loss = total_loss / len(train_dataloader)
    total_elapsed = time.time() - start_time
    logger.info("[train] done. avg_loss %.4f time %.1fs (%.1f samples/s)",
                avg_loss, total_elapsed,
                len(train_dataloader.dataset) / total_elapsed)
    return avg_loss
