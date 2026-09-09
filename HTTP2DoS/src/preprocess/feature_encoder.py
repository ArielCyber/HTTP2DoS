# preprocess/feature_encoder.py
import json
import hashlib
import re
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Union, Optional


_RE_MULTI_SLASH = re.compile(r"/+")
_RE_UUID = re.compile(
    r"/[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_RE_INT_SEGMENT = re.compile(r"/(\d+)")


def canonicalize_http2_path(path: str) -> str:
    """
    Canonicalize HTTP/2 :path values so the same semantic endpoint yields the same string.

    Fixes common capture-to-capture formatting drift:
    - remove query/fragment
    - collapse multiple slashes
    - normalize leading/trailing slashes
    - template dynamic UUID/ID segments
    """
    if path is None:
        return "/"

    p = str(path).strip()
    if p == "":
        return "/"

    # Strip query params and fragments.
    p = p.split("?", 1)[0]
    p = p.split("#", 1)[0]

    # Ensure leading slash and collapse repeats (e.g. //auth//login -> /auth/login).
    if not p.startswith("/"):
        p = "/" + p
    p = _RE_MULTI_SLASH.sub("/", p)

    # Template dynamic segments.
    p = _RE_UUID.sub("/{uuid}", p)
    p = _RE_INT_SEGMENT.sub("/{id}", p)

    # Strip trailing slashes (except root "/").
    if len(p) > 1:
        p = p.rstrip("/")
        if p == "":
            p = "/"

    return p


def canonicalize_method_path(method: str, path: str) -> str:
    """
    Canonicalize (method, path) into a stable 'METHOD /path' string.
    """
    m = "" if method is None else str(method).strip().upper()
    p = canonicalize_http2_path(path)
    if m == "":
        return p
    return f"{m} {p}"


def canonicalize_authority(authority: Optional[str]) -> str:
    """
    Canonicalize HTTP/2 :authority (host[:port]) for stable bucketing.
    """
    if authority is None:
        return ""
    a = str(authority).strip().lower()
    if a == "" or a == "nan":
        return ""

    # Strip a trailing port if present (e.g. example.com:443 -> example.com).
    if ":" in a:
        host, port = a.rsplit(":", 1)
        if port.isdigit():
            a = host

    return a


def stable_hash_bucket(value: str, *, seed: int, num_buckets: int = 64) -> float:
    """
    Stable scalar bucket feature in [0, 1] using md5 hashing.
    """
    if not value:
        return 0.0
    if num_buckets <= 1:
        return 0.0

    h = hashlib.md5(f"{seed}_{value}".encode()).hexdigest()
    idx = int(h[:8], 16) % num_buckets
    return float(idx) / float(num_buckets - 1)


def path_shape_bucket(path: str, *, seed: int = 101, num_buckets: int = 64) -> float:
    """
    Coarse, non-identity descriptor of path structure.
    Uses only segment count and a length bucket (no raw path tokens).
    """
    if not path:
        return 0.0

    p = canonicalize_http2_path(path)
    segs = [s for s in p.split("/") if s]
    n_seg = len(segs)
    # Coarse length bucket, capped (keeps this stable across long paths).
    len_bucket = min(15, len(p) // 16)
    shape = f"seg{n_seg}_len{len_bucket}"
    return stable_hash_bucket(shape, seed=seed, num_buckets=num_buckets)


def build_route_context_features(
    *,
    api_route: Optional[str],
    method: Optional[str],
    path: Optional[str],
    authority: Optional[str],
    is_grpc: Union[int, bool, None],
    known_routes: Optional[set],
    num_buckets: int = 64,
) -> np.ndarray:
    """
    Replacement for the previous 8D route hash projection (features 34..41).
    Produces 8 scalar, stable features:
      [route_known, route_unknown, route_missing, is_grpc, is_connect,
       authority_bucket_0, authority_bucket_1, path_shape_bucket]
    """
    # IMPORTANT: Route context is defined by *decoded* request pseudo-headers.
    # We therefore rely on explicit :method/:path extraction (and propagation),
    # not on the sequence-level `api_route` label, so control frames (stream 0)
    # correctly yield route_missing=1 even when they are interleaved into a
    # per-stream sequence.
    m = "" if method is None else str(method).strip().upper()
    p = "" if path is None else str(path).strip()

    missing = not (m and p)
    route_missing = 1.0 if missing else 0.0

    route_known = 0.0
    route_unknown = 0.0
    if not missing:
        route = canonicalize_method_path(m, p)
        if known_routes is not None and route in known_routes:
            route_known = 1.0
        else:
            route_unknown = 1.0

    is_grpc_f = 1.0 if bool(is_grpc) else 0.0
    is_connect_f = 1.0 if m == "CONNECT" else 0.0

    auth = canonicalize_authority(authority)
    authority_bucket_0 = stable_hash_bucket(auth, seed=17, num_buckets=num_buckets) if auth else 0.0
    authority_bucket_1 = stable_hash_bucket(auth, seed=29, num_buckets=num_buckets) if auth else 0.0

    path_bucket = path_shape_bucket(p, seed=101, num_buckets=num_buckets) if p else 0.0

    return np.array(
        [
            route_known,
            route_unknown,
            route_missing,
            is_grpc_f,
            is_connect_f,
            authority_bucket_0,
            authority_bucket_1,
            path_bucket,
        ],
        dtype=np.float32,
    )


def canonicalize_api_route(route: Optional[str]) -> str:
    """
    Canonicalize an 'api_route' string stored in CSVs: 'METHOD /path'.
    Returns 'unknown' for missing/empty routes.
    """
    if route is None:
        return "unknown"
    s = str(route).strip()
    if s == "" or s.lower() == "nan":
        return "unknown"
    if s.lower() == "unknown":
        return "unknown"

    parts = s.split(None, 1)
    if len(parts) != 2:
        # Handle legacy placeholders like "CONN_SETUP"/"CONN_TEARDOWN" safely.
        # Only accept a single-token route if it looks like a real HTTP method.
        token = parts[0].strip().upper() if parts else ""
        known_methods = {
            "GET",
            "POST",
            "PUT",
            "DELETE",
            "PATCH",
            "OPTIONS",
            "HEAD",
            "CONNECT",
            "TRACE",
        }
        if token in known_methods:
            return canonicalize_method_path(token, "/")
        return "unknown"
    return canonicalize_method_path(parts[0], parts[1])


def extract_label(event_str: str) -> str:
    """
    For our pipeline, event_str is already a clean label like:
      'Start', 'Hdr_frame', 'Settings_UNACK', 'End', etc.
    But we keep this as a hook in case you change it later.
    """
    return str(event_str).strip()


def build_event_vocab(config_path: str = None) -> List[str]:
    """
    Load fixed vocabulary from JSON config.
    Ensures consistent feature vector size/order across datasets.
    """
    # Resolve config path relative to this script if not provided
    if config_path is None:
        # Script is in src/preprocess/, config is in config/ (at project root)
        # Go up: src/preprocess -> src -> project root
        config_path = Path(__file__).resolve().parent.parent.parent / "config" / "event_mapping.json"
        config_path = str(config_path)
    
    print(f"[+] Loading event vocabulary from {config_path}...")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # Extract "label" field from each mapping entry
        # Structure: { "mappings": { "KEY": { "label": "..." } } }
        mappings = data.get("mappings", {})
        unique_labels = {item["label"] for item in mappings.values()}
        
        # Deterministic sort
        vocab = sorted(list(unique_labels))
        
        print(f"[+] Loaded {len(vocab)} unique event labels from config:")
        for i, ev in enumerate(vocab):
            print(f"    {i:3d}: {ev}")
            
        return vocab

    except FileNotFoundError:
        print(f"[!] Config file not found at {config_path}. Please check path.")
        raise


def save_event_mapping(vocab: List[str], json_path: str, txt_path: str) -> None:
    mapping: Dict[str, int] = {ev: i for i, ev in enumerate(vocab)}

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)

    with open(txt_path, "w", encoding="utf-8") as f:
        for ev, idx in mapping.items():
            f.write(f"{idx}\t{ev}\n")

    print(f"[+] Event mapping saved to {json_path} and {txt_path}")


def build_route_vocab(routes: List[str]) -> List[str]:
    """
    Build vocabulary of unique routes.
    Returns sorted list of unique routes.
    """
    unique_routes = sorted(list(set(routes)))
    print(f"[+] Found {len(unique_routes)} unique routes")
    return unique_routes


def save_route_mapping(vocab: List[str], json_path: str, txt_path: str, route_embedding_dim: int = 8) -> None:
    """
    Save the canonical route/template vocabulary for reference.
    
    Args:
        vocab: List of route strings
        json_path: Path to save JSON mapping
        txt_path: Path to save text mapping
        route_embedding_dim: Kept for backward compatibility (unused).
    """
    # Create mapping with stable indices.
    # (We no longer embed routes via hash projection in the model features.)
    mapping = {route: {"index": i} for i, route in enumerate(vocab)}

    # Save JSON mapping: route -> {index}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)

    # Save text file with index and route string
    with open(txt_path, "w", encoding="utf-8") as f:
        for route, data in mapping.items():
            idx = data["index"]
            f.write(f"{idx}\t{route}\n")

    print(f"[+] Route mapping saved to {json_path} and {txt_path}")


def onehot_event(event_name: str, vocab: List[str]) -> np.ndarray:
    vec = np.zeros(len(vocab), dtype=float)
    try:
        idx = vocab.index(event_name)
    except ValueError:
        # If event in dataset is not in config, map to Frame_UNKNOWN as fallback
        # This handles cases where new event types appear that aren't in the config
        if "Frame_UNKNOWN" in vocab:
            print(f"[!] Warning: Event '{event_name}' not in vocabulary, mapping to 'Frame_UNKNOWN'")
            idx = vocab.index("Frame_UNKNOWN")
        else:
            # If Frame_UNKNOWN doesn't exist either, use first event as last resort
            print(f"[!] Warning: Event '{event_name}' not in vocabulary and 'Frame_UNKNOWN' not available, using first event")
            idx = 0
    vec[idx] = 1.0
    return vec


def encode_features(
    event_name: str,
    delta: float,
    delta_k2: float,
    delta_k3: float,
    pos_index: float,
    t_since_start: float,
    is_new: int,
    is_end: int,
    data_bytes_so_far_norm: float,
    data_bytes_per_sec: float,
    frame_length_bucket: float,
    vocab: List[str],
    route_features: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Feature vector per timestep:
      [ onehot(event),
        delta_time,
        delta_k2 (time since event 2 steps back),
        delta_k3 (time since event 3 steps back),
        position_index_in_sequence,
        time_since_sequence_start,
        is_new_sequence,
        is_end_frame,
        data_bytes_so_far_norm (normalized cumulative DATA bytes),
        data_bytes_per_sec (progress velocity),
        frame_length_bucket (log-scaled frame length),
        route_context_features (8 dims) ]
    
    Args:
        delta: Time elapsed since the previous event in the same flow (in seconds)
        delta_k2: Time elapsed since the event 2 steps back in the same flow (in seconds)
        delta_k3: Time elapsed since the event 3 steps back in the same flow (in seconds)
        data_bytes_so_far_norm: Normalized cumulative DATA payload bytes per flow (0-1)
        data_bytes_per_sec: Data transfer rate (bytes per second)
        frame_length_bucket: Log-scaled HTTP/2 frame length (log(1 + length))
        route_features: 8-dim route context vector:
          [route_known, route_unknown, route_missing, is_grpc, is_connect,
           authority_bucket_0, authority_bucket_1, path_shape_bucket]
    """
    onehot = onehot_event(event_name, vocab)
    numeric = np.array(
        [
            float(delta),
            float(delta_k2),
            float(delta_k3),
            float(pos_index),
            float(t_since_start),
            float(is_new),
            float(is_end),
            float(data_bytes_so_far_norm),
            float(data_bytes_per_sec),
            float(frame_length_bucket),
        ],
        dtype=float,
    )
    
    if route_features is None:
        route_features = np.zeros(8, dtype=np.float32)
    return np.concatenate([onehot, numeric, route_features])
