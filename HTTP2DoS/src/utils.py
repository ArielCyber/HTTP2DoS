import torch
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
import pandas as pd
import random
import os
import logging

from src.process_adj import build_causal_graph
from scipy.stats import rankdata, iqr
from sklearn.metrics import precision_score, recall_score, roc_auc_score, f1_score
import numpy as np

# Basic logger setup (only if root not configured)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
logger = logging.getLogger(__name__)


class TimeDataset(Dataset):
    def __init__(self, raw_data, sequence_length, batch_size, mode="Training"):
        """
        Initialize a TimeDataset.

        Args:
            raw_data (torch.Tensor): The raw data.
            sequence_length (int): Length of the input sequence.
            batch_size (int): The batch size.
            mode (str, optional): The mode (e.g., 'Training'). Default is 'Training'.
        """
        self.raw_data = raw_data
        self.sequence_length = sequence_length
        self.mode = mode

        # Convert raw_data to tensor (use float32 to reduce memory)
        data = torch.tensor(raw_data, dtype=torch.float32)

        self.x, self.y = self.process(data, batch_size)

    def __len__(self):
        return len(self.x)

    def process(self, data, batch_size):
        x_arr, y_arr = [], []

        node_num, total_time_len = data.shape
        logger.info("-" * 89)
        logger.info("mode: %s", self.mode)
        logger.info("slide_win: %s", self.sequence_length)
        logger.info("total_time_len: %s", total_time_len)

        for i in range(self.sequence_length, total_time_len):
            input_sequence = data[:, i - self.sequence_length : i]
            target = data[:, i]

            x_arr.append(input_sequence)
            y_arr.append(target)

        x = torch.stack(x_arr).contiguous()
        y = torch.stack(y_arr).contiguous()

        if x.shape[0] % batch_size == 1:
            x = x[1:]
            y = y[1:]

        logger.info("x: %s", x.shape)
        logger.info("y: %s", y.shape)

        return x, y

    def __getitem__(self, idx):
        feature = self.x[idx].double()
        target = self.y[idx].double()
        return feature, target


def prepare_data(dataset, subset, batch_size, seq_in_len, distributed=False, rank=0, world_size=1):
    """
    Prepare data loaders for training, validation, and testing.
    
    Supports two directory structures:
    1. Flat structure (legacy): preprocessed_data/{dataset}/{subset}_train.npy
    2. Nested structure (multi-part): preprocessed_data/{dataset}/{subset}/train.npy
    """
    # Check for nested structure first (e.g., HTTP2DoS/122918/train.npy)
    subset_clean = subset.rstrip("_") if subset else ""
    
    # Try nested structure first
    nested_base = f"./preprocessed_data/{dataset}/{subset_clean}" if subset_clean else f"./preprocessed_data/{dataset}"
    if os.path.isdir(nested_base) and os.path.exists(f"{nested_base}/train.npy"):
        # Nested structure: preprocessed_data/{dataset}/{subset}/train.npy
        edge_index_loc = f"{nested_base}/edge_index.pt"
        edge_weight_loc = f"{nested_base}/edge_weight.pt"
        train_loc = f"{nested_base}/train.npy"
        test_loc = f"{nested_base}/test.npy"
        labels_loc = f"{nested_base}/labels.npy"
    else:
        # Flat structure (legacy): preprocessed_data/{dataset}/{subset}train.npy
        edge_index_loc = f"./preprocessed_data/{dataset}/{subset}edge_index.pt"
        edge_weight_loc = f"./preprocessed_data/{dataset}/{subset}edge_weight.pt"
        train_loc = f"./preprocessed_data/{dataset}/{subset}train.npy"
        test_loc = f"./preprocessed_data/{dataset}/{subset}test.npy"
        labels_loc = f"./preprocessed_data/{dataset}/{subset}labels.npy"

    if not os.path.exists(edge_index_loc) and not os.path.exists(edge_weight_loc):
        build_causal_graph(dataset, subset)

    train = np.load(train_loc, allow_pickle=True)
    test = np.load(test_loc, allow_pickle=True)
    labels = np.load(labels_loc, allow_pickle=True)

    train = np.transpose(train)
    test = np.transpose(test)

    edge_index = torch.load(edge_index_loc)
    edge_weight = torch.load(edge_weight_loc)
    num_nodes = len(train)

    train_dataset = TimeDataset(
        train, seq_in_len, batch_size=batch_size, mode="Training"
    )
    test_dataset = TimeDataset(test, seq_in_len, batch_size=batch_size, mode="Testing")

    val_start_index = int(0.80 * len(train_dataset))  # all is 80, try 0.95 for MSL

    train_indices = list(range(val_start_index))
    val_indices = list(range(val_start_index, len(train_dataset)))

    train_dataset_final = Subset(train_dataset, train_indices)
    val_dataset = Subset(train_dataset, val_indices)

    logger.info("len val %d", len(val_dataset))
    labels = labels[-len(test_dataset.x) :]

    train_sampler = None
    if distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_dataset_final,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=False,
        )

    train_dataloader = DataLoader(
        train_dataset_final,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=0,
        pin_memory=True,
    )
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return (
        train_dataloader,
        val_dataloader,
        test_dataloader,
        edge_index,
        edge_weight,
        num_nodes,
        labels,
        train_sampler,
    )


def result_to_excel(
    dataset,
    subset,
    precision,
    recall,
    auc,
    f1,
    tp,
    tn,
    fp,
    fn,
    lm,
    final_labels,
    pred,
    score,
):
    # Define the root directory for experiment results
    result_dir = "./experiment_results"

    # Store results in a CSV file
    result_data = {
        "subset": [subset],
        "P": [precision],
        "R": [recall],
        "AUC": [auc],
        "F1": [f1],
        "TP": [tp],
        "TN": [tn],
        "FP": [fp],
        "FN": [fn],
        "LM": [lm],
    }

    result_file_path = os.path.join(result_dir, f"{dataset}.csv")

    if not os.path.exists(result_file_path):
        result_df = pd.DataFrame(result_data)
        result_df.to_csv(result_file_path, index=False)
    else:
        new_row = pd.DataFrame(result_data)
        result_df = pd.read_csv(result_file_path)
        result_df = pd.concat([result_df, new_row], axis=0)
        result_df.to_csv(result_file_path, index=False)

    raw_result_file_path = os.path.join(result_dir, "raw", f"{dataset}_{subset}.csv")

    raw_result_data = {
        "Actual": final_labels,
        "Prediction": pred,
        "Anomaly Score": score,
    }
    raw_result_df = pd.DataFrame(raw_result_data)
    raw_result_df.to_csv(raw_result_file_path, index=False)
