# preprocess/build_dataset.py
import os
import re
import json
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from .feature_encoder import (
    extract_label,
    build_event_vocab,
    save_event_mapping,
    encode_features,
    canonicalize_api_route,
    build_route_context_features,
    build_route_vocab,
    save_route_mapping,
)


def sanitize_filename(route: str) -> str:
    """
    Sanitize API route for filename usage.
    e.g. "GET /users/{id}/" -> "get_users_id"
    """
    s = str(route).lower()
    # Replace non-alphanumeric with underscore
    s = re.sub(r'[^a-z0-9]', '_', s)
    # Collapse multiple underscores
    s = re.sub(r'_+', '_', s)
    # Strip leading/trailing underscores
    s = s.strip('_')
    return s or "unknown"


def _generate_edge_files(
    features: np.ndarray,
    dataset_dir: str,
    file_prefix: str,
    num_nodes: int
) -> None:
    """
    Generate edge_index.pt and edge_weight.pt files required by the model.
    
    For HTTP/2, we create a fully connected graph initially.
    The model's build_causal_graph will recompute these using Transfer Entropy,
    but we need placeholder files to exist.
    """
    # Create fully connected graph as initial placeholder
    edge_index_list = []
    edge_weight_list = []
    
    # Fully connected graph (excluding self-loops)
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                edge_index_list.append([i, j])
                edge_weight_list.append(1.0)  # Uniform weight initially
    
    if edge_index_list:
        edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(edge_weight_list, dtype=torch.float)
    else:
        # Empty graph (no edges)
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_weight = torch.empty((0,), dtype=torch.float)
    
    # Save files with subset prefix
    edge_index_path = os.path.join(dataset_dir, f"{file_prefix}edge_index.pt")
    edge_weight_path = os.path.join(dataset_dir, f"{file_prefix}edge_weight.pt")
    
    torch.save(edge_index, edge_index_path)
    torch.save(edge_weight, edge_weight_path)
    
    print(f"[+] Generated edge files:")
    print(f"    Edge index: {edge_index_path} (shape: {edge_index.shape})")
    print(f"    Edge weight: {edge_weight_path} (shape: {edge_weight.shape})")


def build_dataset(
    input_csv: str = "data/http2_events_with_delta.csv",
    output_dir: str = "preprocessed_data",
    dataset_type: str = "train",  # "train" or "test"
    dataset_name: str = "HTTP2DoS",  # Dataset name for directory structure
    subset: str = "",  # Subset identifier (e.g., "A-1", "default", or empty)
) -> None:
    # Create dataset directory structure
    # Pattern: preprocessed_data/{dataset_name}/
    dataset_dir = os.path.join(output_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)
    
    # Also ensure base output_dir exists
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    print(f"[+] Loading {input_csv}")
    df = pd.read_csv(input_csv)

    required = {"flow_id", "ts", "event", "delta"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Missing columns in {input_csv}: {missing}")
    
    # Validate dataset_type
    if dataset_type not in ["train", "test"]:
        raise ValueError(f"dataset_type must be 'train' or 'test', got: {dataset_type}")
    
    print(f"[+] Processing as {dataset_type.upper()} dataset")

    # Determine subset prefix for filenames (scaler/train/test/labels/routes/edge files)
    # Pattern: {subset}_train.npy, {subset}_test.npy, etc.
    file_prefix = f"{subset}_" if subset else ""

    # Filter frontend/static routes
    if "api_route" in df.columns:
        original_len = len(df)
        # Convert to string to handle potential NaNs safely, then check inclusion
        mask = df["api_route"].astype(str).str.contains("/static/rest_framework", na=False)
        df = df[~mask]
        print(f"[+] Filtered frontend static routes: {original_len} -> {len(df)} events")

    # Clean label
    df["clean_event"] = df["event"].apply(extract_label)

    # Build vocab & save mapping
    # Now loads from config/event_mapping.json to ensure full coverage
    vocab = build_event_vocab()  # Default path: config/event_mapping.json
    # Save event mapping in dataset directory
    mapping_json = os.path.join(dataset_dir, "event_mapping.json")
    mapping_txt = os.path.join(dataset_dir, "event_mapping.txt")
    save_event_mapping(vocab, mapping_json, mapping_txt)
    
    # Build/load a stable route/template vocabulary.
    # - Train: build from this subset's training captures, save to route_mapping.json
    # - Test : load the training vocabulary and compute route_known/route_unknown/route_missing
    route_mapping_json = os.path.join(dataset_dir, "route_mapping.json")
    route_mapping_txt = os.path.join(dataset_dir, "route_mapping.txt")

    if dataset_type == "train":
        all_routes = []
        for _, row in df.iterrows():
            route = row.get("api_route")
            if pd.isna(route) or str(route).strip() == "":
                continue
            route = canonicalize_api_route(route)
            if route != "unknown":
                all_routes.append(route)

        route_vocab = build_route_vocab(all_routes)
        save_route_mapping(route_vocab, route_mapping_json, route_mapping_txt, route_embedding_dim=8)
        known_routes = set(route_vocab)
    else:
        if not os.path.exists(route_mapping_json):
            raise FileNotFoundError(
                f"Missing route mapping for test build: {route_mapping_json}. "
                "Run preprocessing for the TRAIN split first to create the known route vocabulary."
            )
        with open(route_mapping_json, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        known_routes = set(mapping.keys())

    # Mark new sequence & end frame
    df = df.sort_values(["flow_id", "ts"]).reset_index(drop=True)
    df["is_new_seq"] = (df["flow_id"].shift(1) != df["flow_id"]).astype(int)
    df["is_end"] = df["clean_event"].eq("End").astype(int)

    # Define abnormal source IPs
    ABNORMAL_SOURCE_IPS = {
        "172.21.0.100", "172.21.0.99", "172.21.0.98", "172.21.0.97", 
        "172.21.0.96", "172.21.0.95", "172.21.0.94", "172.21.0.93", 
        "172.21.0.92", "172.21.0.91", "172.21.0.90"
    }
    
    features = []
    labels = []  # anomaly labels: 1 for abnormal, 0 for normal
    routes = []

    prev_flow = None
    seq_start_ts = None
    seq_pos_idx = 0
    flow_timestamps = {}  # Track timestamps of previous events per flow: {flow_id: [ts_prev, ts_prev2, ts_prev3, ...]}
    flow_data_bytes = {}  # Track cumulative DATA bytes per flow: {flow_id: total_bytes}
    flow_max_data_bytes = {}  # Track max data bytes per flow for normalization: {flow_id: max_bytes}

    for _, row in df.iterrows():
        ev = row["clean_event"]
        dt = float(row["delta"])
        flow = row["flow_id"]
        ts = float(row["ts"])
        
        # Get frame length and HTTP/2 type
        frame_length = 0
        if "frame_length" in row and pd.notna(row["frame_length"]):
            try:
                frame_length = int(float(row["frame_length"]))
            except (ValueError, TypeError):
                frame_length = 0
        
        http2_type = None
        if "http2_type" in row and pd.notna(row["http2_type"]):
            try:
                http2_type = int(float(row["http2_type"]))
            except (ValueError, TypeError):
                http2_type = None
        
        # Check if this is a DATA frame (type 0)
        is_data_frame = (http2_type == 0)
        
        # Route-related fields (populated by convert_to_events when headers are decodable).
        route = row.get("api_route")
        if pd.isna(route) or str(route).strip() == "":
            route = "unknown"
        else:
            route = canonicalize_api_route(route)

        http2_method = row.get("http2_method") if "http2_method" in row else None
        http2_path = row.get("http2_path") if "http2_path" in row else None
        http2_authority = row.get("http2_authority") if "http2_authority" in row else None
        http2_is_grpc = row.get("http2_is_grpc") if "http2_is_grpc" in row else 0

        if pd.isna(http2_method) or str(http2_method).strip() == "":
            http2_method = None
        if pd.isna(http2_path) or str(http2_path).strip() == "":
            http2_path = None
        if pd.isna(http2_authority) or str(http2_authority).strip() == "":
            http2_authority = None
        try:
            http2_is_grpc = int(http2_is_grpc) if not pd.isna(http2_is_grpc) else 0
        except Exception:
            http2_is_grpc = 0
        
        # Determine label based on source IP
        source_ip = row.get("source_ip")
        if pd.isna(source_ip) or str(source_ip).strip() == "":
            label = 0  # Unknown source IP -> normal
        else:
            source_ip_str = str(source_ip).strip()
            label = 1 if source_ip_str in ABNORMAL_SOURCE_IPS else 0

        if flow != prev_flow:
            seq_start_ts = ts
            seq_pos_idx = 0
            flow_timestamps[flow] = []  # Initialize timestamp history for new flow
            flow_data_bytes[flow] = 0  # Initialize cumulative data bytes for new flow
            flow_max_data_bytes[flow] = 0  # Initialize max data bytes for new flow
        
        seq_pos_idx += 1

        t_since_start = ts - seq_start_ts
        
        # Update cumulative data bytes (only for DATA frames)
        if is_data_frame:
            flow_data_bytes[flow] += frame_length
        
        # Calculate data_bytes_so_far_norm (normalized cumulative DATA bytes)
        # Normalize by the maximum cumulative bytes seen in this flow so far
        data_bytes_so_far = flow_data_bytes[flow]
        # Update max if current cumulative is higher
        if data_bytes_so_far > flow_max_data_bytes[flow]:
            flow_max_data_bytes[flow] = data_bytes_so_far
        # Normalize by max (will be 1.0 when we reach the peak)
        if flow_max_data_bytes[flow] > 0:
            data_bytes_so_far_norm = data_bytes_so_far / flow_max_data_bytes[flow]
        else:
            data_bytes_so_far_norm = 0.0
        
        # Calculate data_bytes_per_sec (progress velocity)
        if t_since_start > 0:
            data_bytes_per_sec = data_bytes_so_far / t_since_start
        else:
            data_bytes_per_sec = 0.0
        
        # Bucket frame length (use log scale for better distribution)
        # frame_length_bucket: log(frame_length + 1) to handle 0-length frames
        if frame_length > 0:
            frame_length_bucket = np.log1p(frame_length)  # log(1 + x) for stability
        else:
            frame_length_bucket = 0.0
        
        # Calculate delta_k2 and delta_k3
        # delta_k2: time since event 2 steps back
        # delta_k3: time since event 3 steps back
        ts_history = flow_timestamps[flow]
        delta_k2 = 0.0
        delta_k3 = 0.0
        
        # ts_history contains previous timestamps in order: [oldest, ..., newest]
        # ts_history[-1] is 1 step back (already used for delta)
        # ts_history[-2] is 2 steps back (for delta_k2)
        # ts_history[-3] is 3 steps back (for delta_k3)
        if len(ts_history) >= 2:
            delta_k2 = ts - ts_history[-2]  # 2 steps back
        if len(ts_history) >= 3:
            delta_k3 = ts - ts_history[-3]  # 3 steps back
        
        # Update timestamp history (keep last 3 for k2 and k3 calculations)
        ts_history.append(ts)
        if len(ts_history) > 3:
            ts_history.pop(0)  # Keep only last 3 timestamps

        route_features = build_route_context_features(
            api_route=route,
            method=http2_method,
            path=http2_path,
            authority=http2_authority,
            is_grpc=http2_is_grpc,
            known_routes=known_routes,
            num_buckets=64,
        )

        vec = encode_features(
            event_name=ev,
            delta=dt,
            delta_k2=delta_k2,
            delta_k3=delta_k3,
            pos_index=seq_pos_idx,
            t_since_start=t_since_start,
            is_new=int(row["is_new_seq"]),
            is_end=int(row["is_end"]),
            data_bytes_so_far_norm=data_bytes_so_far_norm,
            data_bytes_per_sec=data_bytes_per_sec,
            frame_length_bucket=frame_length_bucket,
            vocab=vocab,
            route_features=route_features,
        )

        features.append(vec)
        labels.append(label)
        routes.append(route)

        prev_flow = flow

    features = np.vstack(features)
    
    # Separate route context features from other features
    # Features 0-33: One-hot event (24) + numeric (10) - normalize these
    # Features 34-41: Route context (8) - keep as-is (already in [0,1] / binary)
    event_feature_dim = len(vocab) + 10  # 24 + 10 = 34
    route_ctx_dim = 8
    
    event_features = features[:, :event_feature_dim]
    route_ctx_features = features[:, event_feature_dim:]
    
    # Normalize only event features (one-hot + numeric)
    # Features 0..N-1 are One-Hot (already 0/1)
    # Features N..N+4 are Numeric (Delta, Pos, Time, New, End)
    # New/End are 0/1. Delta, Pos, Time need scaling.
    scaler_path = os.path.join(dataset_dir, f"{file_prefix}scaler.npz")
    if dataset_type == "train":
        scaler = MinMaxScaler()
        event_features_normalized = scaler.fit_transform(event_features)
        np.savez(
            scaler_path,
            scale_=scaler.scale_.astype(np.float32),
            min_=scaler.min_.astype(np.float32),
        )
        print(f"[+] Saved scaler (fit on TRAIN only): {scaler_path}")
    else:
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(
                f"Missing scaler for test build: {scaler_path}. "
                "Run preprocessing for the TRAIN split first to create it."
            )
        scaler_npz = np.load(scaler_path)
        scale = scaler_npz["scale_"]
        offset = scaler_npz["min_"]
        if scale.shape[0] != event_features.shape[1] or offset.shape[0] != event_features.shape[1]:
            raise ValueError(
                f"Scaler shape mismatch: expected {event_features.shape[1]} features, "
                f"got scale {scale.shape} min {offset.shape} from {scaler_path}"
            )
        event_features_normalized = event_features * scale + offset
        print(f"[+] Loaded scaler (fit on TRAIN) and transformed TEST: {scaler_path}")
    
    # Concatenate normalized event features with unnormalized route-context features
    features = np.concatenate([event_features_normalized, route_ctx_features], axis=1)
    
    labels = np.array(labels, dtype=int)
    routes = np.array(routes)

    print(f"[+] Encoded {features.shape[0]} events, {features.shape[1]} features each")
    print(f"[+] Feature vector includes {len(vocab)} one-hot event features + 10 numeric features + 8 route context features")
    
    # Label statistics
    labels_array = np.array(labels, dtype=int)
    normal_count = np.sum(labels_array == 0)
    abnormal_count = np.sum(labels_array == 1)
    print(f"[+] Label distribution:")
    print(f"    Normal (0): {normal_count} ({100*normal_count/len(labels_array):.1f}%)")
    print(f"    Abnormal (1): {abnormal_count} ({100*abnormal_count/len(labels_array):.1f}%)")

    # Save dataset based on type
    if dataset_type == "train":
        # Save as training data
        train_filename = f"{file_prefix}train.npy"
        train_path = os.path.join(dataset_dir, train_filename)
        np.save(train_path, features)
        print(f"[+] Saved training dataset: {train_path} ({len(features)} samples)")
        
        file_size = os.path.getsize(train_path)
        
        # Generate edge files from training data
        _generate_edge_files(
            features=features,
            dataset_dir=dataset_dir,
            file_prefix=file_prefix,
            num_nodes=features.shape[1]  # num_features = num_nodes
        )
    else:  # test
        # Save as test data
        test_filename = f"{file_prefix}test.npy"
        labels_filename = f"{file_prefix}labels.npy"
        
        test_path = os.path.join(dataset_dir, test_filename)
        labels_path = os.path.join(dataset_dir, labels_filename)
        
        np.save(test_path, features)
        
        # Reshape labels to match SMAP/MSL format: [num_timesteps, num_features]
        # Each row corresponds to a timestep, and each column in that row has the same label value
        # This matches the format expected by the model (see utils.py line 107)
        num_timesteps = features.shape[0]  # number of events/timesteps
        num_features = features.shape[1]    # number of features
        
        # Create labels array with shape [num_timesteps, num_features]
        # Broadcast the 1D labels array to 2D: each row has the same label value
        labels_2d = np.broadcast_to(
            labels_array.reshape(-1, 1),  # Reshape to [num_timesteps, 1]
            (num_timesteps, num_features)  # Broadcast to [num_timesteps, num_features]
        ).astype(int)
        
        np.save(labels_path, labels_2d)
        
        print(f"[+] Saved test dataset: {test_path} ({len(features)} samples, {num_features} features)")
        print(f"[+] Saved test labels: {labels_path} (shape: {labels_2d.shape})")
        
        file_size = os.path.getsize(test_path)
    
    # Route distribution stats
    unique_routes = sorted(list(set(routes)))
    route_counts = {route: np.sum(np.array(routes) == route) for route in unique_routes}
    
    # Write stats file
    stats_lines = []
    stats_lines.append(f"--- {dataset_type.upper()} DATASET STATISTICS ---")
    stats_lines.append(f"Total Events: {len(features)}")
    stats_lines.append(f"Feature Dimension: {features.shape[1]}")
    stats_lines.append(f"  - One-hot event features: {len(vocab)}")
    stats_lines.append(f"  - Numeric features: 10 (delta, delta_k2, delta_k3, pos, time, is_new, is_end, data_bytes_so_far_norm, data_bytes_per_sec, frame_length_bucket)")
    stats_lines.append("  - Route context features: 8 (route/method/authority/path-shape)")
    stats_lines.append("")
    stats_lines.append("--- LABEL STATISTICS ---")
    stats_lines.append(f"Normal (0): {normal_count} ({100*normal_count/len(labels_array):.1f}%)")
    stats_lines.append(f"Abnormal (1): {abnormal_count} ({100*abnormal_count/len(labels_array):.1f}%)")
    stats_lines.append("")

    # Event distribution (one-hot columns 0..len(vocab)-1)
    event_counts = []
    for i in range(len(vocab)):
        # Use a threshold because the event features are min-max scaled as part of event_features.
        event_counts.append(int(np.sum(features[:, i] > 0.5)))

    stats_lines.append("--- EVENT DISTRIBUTION ---")
    stats_lines.append(f"Sum of event one-hot counts: {sum(event_counts)} (expected ~{len(features)})")
    for i, event_name in enumerate(vocab):
        count = event_counts[i]
        stats_lines.append(f"  event_{i}_{event_name}: {count} ({100*count/len(features):.1f}%)")
    stats_lines.append("")

    # Events present only in TEST (relative to TRAIN for this subset)
    if dataset_type == "test":
        train_path_for_stats = os.path.join(dataset_dir, f"{file_prefix}train.npy")
        stats_lines.append("--- EVENTS ONLY IN TEST ---")
        if os.path.exists(train_path_for_stats):
            train_features = np.load(train_path_for_stats)
            train_counts = []
            for i in range(len(vocab)):
                train_counts.append(int(np.sum(train_features[:, i] > 0.5)))

            only_in_test = []
            for i, event_name in enumerate(vocab):
                if train_counts[i] == 0 and event_counts[i] > 0:
                    only_in_test.append((i, event_name, event_counts[i]))

            if only_in_test:
                for i, event_name, count in only_in_test:
                    stats_lines.append(f"  event_{i}_{event_name}: {count} ({100*count/len(features):.1f}%)")
            else:
                stats_lines.append("  None")
        else:
            stats_lines.append(f"  (train dataset not found: {train_path_for_stats})")
        stats_lines.append("")

    stats_lines.append("--- ABNORMAL SOURCE IPs ---")
    for ip in sorted(ABNORMAL_SOURCE_IPS):
        stats_lines.append(f"  {ip}")
    stats_lines.append("")
    stats_lines.append("--- FILE STATISTICS ---")
    if dataset_type == "train":
        stats_lines.append(f"Train file size: {file_size} bytes")
    else:
        stats_lines.append(f"Test file size: {file_size} bytes")
        labels_file_size = os.path.getsize(labels_path)
        stats_lines.append(f"Labels file size: {labels_file_size} bytes")
    stats_lines.append("")
    stats_lines.append("--- ROUTE DISTRIBUTION ---")
    stats_lines.append(f"Total unique routes: {len(unique_routes)}")
    for route in unique_routes:
        count = route_counts[route]
        stats_lines.append(f"  {route}: {count} ({100*count/len(features):.1f}%)")
    stats_lines.append("")
    stats_lines.append("--- SAMPLE FEATURES ---")
    if len(features) > 0:
        # Generate column names
        column_names = []
        
        # One-hot event features (0-23)
        for i, event_name in enumerate(vocab):
            column_names.append(f"event_{i}_{event_name}")
        
        # Numeric features (24-33)
        numeric_names = [
            "delta", "delta_k2", "delta_k3", "pos_index", "t_since_start",
            "is_new", "is_end", "data_bytes_so_far_norm", "data_bytes_per_sec", "frame_length_bucket"
        ]
        column_names.extend(numeric_names)
        
        # Route context features (34-41)
        column_names.extend(
            [
                "route_known",
                "route_unknown",
                "route_missing",
                "is_grpc",
                "is_connect",
                "authority_bucket_0",
                "authority_bucket_1",
                "path_shape_bucket",
            ]
        )
        
        # Show header
        stats_lines.append("Column Names:")
        stats_lines.append("\t".join(column_names))
        stats_lines.append("")
        
        # Show first 2 rows
        stats_lines.append("Row 0:")
        row0_values = [f"{val:.6f}" if isinstance(val, (float, np.floating)) else str(val) for val in features[0]]
        stats_lines.append("\t".join(row0_values))
        stats_lines.append(f"Label: {labels_array[0]}")
        stats_lines.append("")
        
        if len(features) > 1:
            stats_lines.append("Row 1:")
            row1_values = [f"{val:.6f}" if isinstance(val, (float, np.floating)) else str(val) for val in features[1]]
            stats_lines.append("\t".join(row1_values))
            stats_lines.append(f"Label: {labels_array[1]}")
    
    # Save stats file in dataset directory
    stats_file = os.path.join(dataset_dir, f"{file_prefix}{dataset_type}_dataset_stats.txt")
    with open(stats_file, "w", encoding="utf-8") as f:
        f.write("\n".join(stats_lines))
    
    print(f"[+] Stats written to: {stats_file}")
    print(f"[+] Dataset directory: {dataset_dir}")
    print("[+] All done.")


if __name__ == "__main__":
    build_dataset()
