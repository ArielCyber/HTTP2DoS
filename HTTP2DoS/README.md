# HTTP/2 Low-Slow DDoS Modeling

This project processes PCAP files containing HTTP/2 traffic to model and detect Low-Slow DDoS attacks (and other patterns) using event sequences.

Each event in a sequence is encoded into a feature vector of length **42**, comprising **24** one-hot encoded event types, **10** numeric features, and **8** route context features (no raw route hashing).

### 1. One-Hot Encoded Event (Features 0 to 23)
The first **24** features represent the event type. Only one index is set to `1.0`, corresponding to the specific event; all others are `0.0`.

The vocabulary is fixed and defined in `config/event_mapping.json`. It includes all possible event types, ensuring consistent vector positions across different datasets.

**Vocabulary List (Sorted Alphabetically):**
- CONT INUAT ION
- Data frame
- Data frame !ES
- Data frame ES
- End
- Frame_UNKNOWN
- GOAW AY
- Hdr frame
- Hdr frame ! (reset)
- Hdr frame !(ESEH)
- Hdr frame !ES EH
- Hdr frame (ESEH)
- Ini W in Size = 0
- Ini W in Size!0
- Max Con Strm = 0
- Max Con Strm!0
- Ping_ACK
- Ping_UNACK
- Pref
- Settings ACK
- Settings UNACK
- Start
- win size incr = 0
- win size incr!0

### 2. Numeric Features (Features 24 to 33)
The next 10 features provide temporal, structural, and size/progress context for the event within its flow. These features are normalized to `[0, 1]` during preprocessing.

- **Index 24 (`delta`)**: Time elapsed since the previous event in the same flow (in seconds).
- **Index 25 (`delta_k2`)**: Time elapsed since the event 2 steps back in the same flow (in seconds).
- **Index 26 (`delta_k3`)**: Time elapsed since the event 3 steps back in the same flow (in seconds).
- **Index 27 (`pos_index`)**: The 1-based position index of the event within the sequence.
- **Index 28 (`t_since_start`)**: Cumulative time elapsed since the start of the sequence (in seconds).
- **Index 29 (`is_new`)**: Binary flag (`1.0` or `0.0`). Set to `1.0` if this event marks the start of a new sequence.
- **Index 30 (`is_end`)**: Binary flag (`1.0` or `0.0`). Set to `1.0` if this is the final event of the sequence.
- **Index 31 (`data_bytes_so_far_norm`)**: Normalized cumulative DATA payload bytes per flow/stream (0-1). Tracks progress of data transfer.
- **Index 32 (`data_bytes_per_sec`)**: Data transfer rate (bytes per second). Calculated as cumulative bytes divided by time since sequence start.
- **Index 33 (`frame_length_bucket`)**: Log-scaled HTTP/2 frame length (`log(1 + length)`). Provides size information while handling large variations.

### 3. Route Context Features (Features 34 to 41)
The last 8 features provide stable, non-identity routing context. This avoids brittle behavior from raw-string route hashing (e.g., trailing slash differences like `/auth/login` vs `/auth/login/`).

Routes are canonicalized during preprocessing:
- query strings removed
- multiple slashes collapsed
- trailing slash removed (except `/`)
- UUID and integer path segments templated to `/{uuid}` and `/{id}`

**Indices 34-41:**
- **Index 34 (`route_known`)**: `1.0` if a valid canonical route exists and is in the known (train) route/template vocabulary, else `0.0`.
- **Index 35 (`route_unknown`)**: `1.0` if a route string exists but is not in the known vocabulary (OOV), else `0.0`.
- **Index 36 (`route_missing`)**: `1.0` if there is no route information (no decodable `:path`), else `0.0`.
- **Index 37 (`is_grpc`)**: `1.0` if headers indicate gRPC (e.g., `content-type` contains `application/grpc`), else `0.0`.
- **Index 38 (`is_connect`)**: `1.0` if `:method` is `CONNECT`, else `0.0`.
- **Index 39 (`authority_bucket_0`)**: stable hashed bucket scalar in `[0,1]` derived from `:authority` (host), seed 17.
- **Index 40 (`authority_bucket_1`)**: second independent `:authority` bucket scalar in `[0,1]`, seed 29.
- **Index 41 (`path_shape_bucket`)**: coarse bucket scalar in `[0,1]` derived from path shape (segment count + length bucket), seed 101.

The known route/template vocabulary is built from the **train** split and saved to `route_mapping.json` for reference.

### Example Vector
`[0, 0, ..., 1, ..., 0, 0.001, 0.1, 0.05, 0.0, 1.0, 0.00, 0.0, 1.0, 0.0, 0.0, 0.38, 0.73, 0.19]`

- **Event**: Index corresponding to "End" is `1.0`.
- **Numeric Context**: Normalized values for delta, position, etc.
- **Route Context**: route presence/knownness + gRPC/CONNECT + authority/path-shape buckets.

## Dataset Structure

The preprocessing pipeline generates a **combined dataset** with all API routes merged together:

- **`train.npy`**: Training features (all routes combined)
- **`test.npy`**: Test features (all routes combined)
- **`labels.npy`**: Test labels (anomaly labels)
- **`event_mapping.json`**: Event vocabulary mapping
- **`route_mapping.json`**: Route vocabulary mapping
- **`dataset_stats.txt`**: Detailed statistics including route distribution

The route context features allow the model to learn request context patterns while training on the combined dataset without relying on brittle raw-string route hashing.

## Multi-Part Dataset Support (HTTP2DoS)

For datasets with multiple subsets (e.g., HTTP2DoS), each subset contains:
- **`{subset_id}-NORMAL/`**: Normal traffic used for training
- **`{subset_id}-MIXED/`**: Mixed traffic (normal + attack) used for testing

### Directory Structure

```
data/HTTP2DoS/
├── 122918-NORMAL/
│   ├── api-traffic.pcap
│   └── tls-keys.log
├── 122918-MIXED/
│   ├── api-traffic.pcap
│   ├── tls-keys.log
│   └── README.md  # Attack description
├── 123116-NORMAL/
│   └── ...
└── 123116-MIXED/
    └── ...
```

### Preprocessing Multi-Part Datasets

Use `main_preprocess_multipart.py` to auto-discover and process all subsets:

```bash
# Process all subsets
python main_preprocess_multipart.py --dataset-name HTTP2DoS

# Process a specific subset
python main_preprocess_multipart.py --dataset-name HTTP2DoS --subset 122918
```

This creates the following structure:

```
preprocessed_data/HTTP2DoS/
├── 122918/
│   ├── train.npy
│   ├── test.npy
│   ├── labels.npy
│   ├── edge_index.pt
│   ├── edge_weight.pt
│   ├── event_mapping.json
│   └── route_mapping.json
├── 123116/
│   └── ...
```

### Training on Multi-Part Datasets

To train and evaluate on all subsets with aggregated metrics:

```bash
python main.py --device cuda --complex_mode --subset ALL --classifier_model student --epochs 10 --seq_in_len 64 --batch_size 128 --score_agg topk --score_topk 4

python main.py --device cuda --complex_mode --subset ALL --classifier_model teacher --epochs 10 --seq_in_len 64 --batch_size 128 --score_agg topk --score_topk 4 
```

This will:
1. Train/evaluate on each subset separately
2. Save per-subset results
3. Calculate and report average metrics across all subsets
4. Save aggregated results to `experiment_results/HTTP2DoS_aggregated_metrics.json`

### Output Metrics

The aggregated results include:
- **F1 scores**: Point-adjust (m0), point-wise (m1), composite (m2)
- **AUC**: Area under ROC curve
- **Precision/Recall**: Classification metrics
- **Throughput**: Samples/second during inference
- **Train time**: Training duration per subset


Example output:
```
FINAL SUMMARY FOR DATASET HTTP2DoS
================================================================================
Subset          | F1(m0)     | F1(m1)     | F1(m2)     | AUC        | ...
--------------------------------------------------------------------------------
122918          | 0.9234     | 0.8765     | 0.8890     | 0.9512     | ...
123116          | 0.9145     | 0.8623     | 0.8812     | 0.9423     | ...
--------------------------------------------------------------------------------
AVERAGE         | 0.9190     | 0.8694     | 0.8851     | 0.9468     | ...
================================================================================
```

## MIL Inference

In sequence-dump mode, MIL is applied as:
- Instance = one sliding window.
- Bag = one full sequence.
- Bag label = anomaly decision for the sequence.

`inference.py` supports five MIL methods:
- `--mil-method instance_pooling`
- `--mil-method embedding_pooling`
- `--mil-method attention_pooling`
- `--mil-method additive_pooling`
- `--mil-method conjunctive_pooling`

### Approach 1: Instance-Pooling

Instance-pooling computes a scalar score per window, then aggregates window scores to a sequence score (`--sequence-agg`), then applies thresholding (`--threshold-mode` + `--threshold-dataset`).

Mapping to current flags:
- `--score-agg topk --score-topk 4`: feature/node errors to one window score.
- `--sequence-agg max`: sequence score is max window score.
- `--threshold-mode pot_adjust`: detect_anomaly-style adjusted prediction logic.
- `--threshold-dataset auto|val|test`: score source used for threshold calibration.

Command:


```
student:

python inference.py --subsets-dir Delays_Have_Dangerous_Ends/HTTP2DoS --model student --seq-in-len 64 --score-agg topk --score-topk 4 --batch-size 128 --sequence-agg max --debug-sequence-scores --debug-max-sequences 50 --debug-max-windows-per-sequence 80 --debug-max-error-features 42 --score-pipeline legacy --threshold-mode pot_adjust --threshold-dataset test

teacher:

python inference.py  --subsets-dir Delays_Have_Dangerous_Ends/HTTP2DoS  --model teacher --seq-in-len 64 --mil-method instance_pooling --threshold-mode best_f1 --threshold-dataset test  --batch-size 128 --score-agg topk --score-topk 4 --sequence-agg max --score-pipeline legacy --threshold-mode pot_adjust

```

### Approach 2: Embedding-Pooling

Embedding-pooling uses unsupervised detection on sequence embeddings:
- Train on TRAIN split embeddings (normal-only expected).
- Test on TEST split embeddings (mixed labels).
- Thresholding is controlled by `--threshold-mode`:
  - `train_percentile`: TRAIN-score percentile.
  - `best_f1|pot|pot_adjust|composite`: calibrated on TEST sequence scores.

Current implementation details:
- Step 1: run model forward pass per window.
- Step 2: extract window embeddings from model internals by default (`--embedding-window-source model_latent`):
  - teacher: pre-GCN node embeddings
  - student: last intermediate node embeddings
- Step 3: project per-node embeddings `[N, C]` to one window vector using
  `--embedding-node-pool flatten|mean|max` (default: `flatten`).
- Step 4: pool window embeddings to one sequence embedding with `--embedding-agg mean|max|sum`.
- Step 5: fit unsupervised detector with `--embedding-detector ocsvm|gmm|iforest|lof|distance_mean|mahalanobis|mahalanobis2|mahalanobis_lw|cosine_mean` on TRAIN embeddings.
- Step 6: compute anomaly scores on TEST embeddings and classify with selected threshold mode:
  - `--threshold-mode train_percentile`: `score > percentile(TRAIN_scores, --embedding-threshold-percentile)`.
  - `--threshold-mode best_f1|pot|pot_adjust|composite`: threshold calibrated on TEST sequence scores.

Notes:
- `--threshold-dataset` is not used by `embedding_pooling`.
- `--threshold-mode` is used by `embedding_pooling`:
  - use `train_percentile` for unsupervised percentile thresholding from TRAIN scores.
  - use `best_f1|pot|pot_adjust|composite` for label-based calibration on TEST sequence scores.
- Teacher latent extraction can be selected with `--teacher-embedding-stage pre_gcn|last_intermediate`.
- TRAIN dump is expected at sibling path: `<subset>/train/<pcap_base>/sequences.npz`.
- You can override TRAIN location with `--embedding-train-sequence-dir`.
- If needed for backward compatibility, use `--embedding-window-source predictions`
  to reuse raw model output vectors as window embeddings.

Command:


```
student:

  python inference.py  --subsets-dir Delays_Have_Dangerous_Ends/HTTP2DoS  --model student --seq-in-len 64 --mil-method embedding_pooling --embedding-agg mean --embedding-detector gmm  --embedding-threshold-percentile 99 --threshold-mode train_percentile --batch-size 128 --embedding-node-pool flatten


teacher:

  python inference.py  --subsets-dir Delays_Have_Dangerous_Ends/HTTP2DoS  --model teacher --seq-in-len 64 --mil-method embedding_pooling --embedding-agg mean --embedding-detector gmm  --embedding-threshold-percentile 99 --threshold-mode train_percentile --batch-size 128 --embedding-node-pool flatten



```

### Approach 3: Attention-Pooling (One-Class MIL)

Attention-pooling replaces fixed sequence aggregation with learnable attention weights over window embeddings.

Training (normal TRAIN bags only):
- compute bag embedding `z = sum_i a_i h_i`
- optimize one-class compactness `||z-c||^2` to a learned center `c`
- optionally regularize attention with:
  - entropy: `lambda_entropy * (-H(a))`
  - temporal smoothness: `lambda_smooth * TV(a)`

Inference:
- sequence score = `||z-c||^2` (higher means more anomalous)
- threshold:
  - `--threshold-mode train_percentile` for strict unsupervised thresholding from TRAIN scores
  - `--threshold-mode best_f1|pot|pot_adjust|composite` for label-based calibration on TEST scores

Key flags:
- `--mil-method attention_pooling`
- `--teacher-embedding-stage pre_gcn|last_intermediate` (teacher only when using `model_latent`)
- `--attention-hidden-dim`
- `--attention-train-epochs`
- `--attention-lr`
- `--attention-batch-size`
- `--attention-lambda-entropy`
- `--attention-lambda-smooth`
- `--attention-center-update-interval`
- `--attention-grad-clip`
- `--attention-seed`

```bash
# student
python inference.py   --subsets-dir Delays_Have_Dangerous_Ends/HTTP2DoS   --model student   --seq-in-len 64   --mil-method attention_pooling   --embedding-window-source model_latent   --embedding-node-pool flatten   --embedding-pca-components 32   --attention-hidden-dim 64   --attention-train-epochs 20   --attention-lr 1e-3   --attention-batch-size 64   --attention-lambda-entropy 1e-3   --attention-lambda-smooth 0.0   --threshold-mode pot_adjust   --batch-size 128

# teacher
python inference.py   --subsets-dir Delays_Have_Dangerous_Ends/HTTP2DoS   --model teacher   --seq-in-len 64   --mil-method attention_pooling   --embedding-window-source model_latent   --embedding-node-pool flatten   --embedding-pca-components 32   --attention-hidden-dim 64   --attention-train-epochs 20   --attention-lr 1e-3   --attention-batch-size 64   --attention-lambda-entropy 1e-3   --attention-lambda-smooth 0.0   --threshold-mode pot_adjust   --batch-size 128 --teacher-embedding-stage last_intermediate

```

### Approach 4: Additive-Pooling (Attention-Weighted Instance Logits)

Additive-pooling uses attention weights over window embeddings, applies an instance predictor on weighted embeddings, and aggregates instance logits to a bag score with `logsumexp` (or length-normalized `logsumexp_mean`).

Setup used:

```bash
# student
python inference.py --subsets-dir Delays_Have_Dangerous_Ends/HTTP2DoS  --model student --seq-in-len 64 --mil-method additive_pooling --embedding-window-source model_latent --embedding-node-pool flatten  --embedding-pca-components 32 --additive-agg logsumexp_mean --additive-inst-hidden-dim 64 --additive-lambda-core 1.0 --attention-hidden-dim 64 --attention-train-epochs 20 --attention-lr 1e-3 --attention-batch-size 64 --attention-lambda-entropy 1e-3 --attention-lambda-smooth 0.0 --threshold-mode pot_adjust --batch-size 128

# teacher
python inference.py --subsets-dir Delays_Have_Dangerous_Ends/HTTP2DoS  --model teacher --seq-in-len 64 --mil-method additive_pooling --embedding-window-source model_latent --embedding-node-pool flatten  --embedding-pca-components 32 --additive-agg logsumexp_mean --additive-inst-hidden-dim 64 --additive-lambda-core 1.0 --attention-hidden-dim 64 --attention-train-epochs 20 --attention-lr 1e-3 --attention-batch-size 64 --attention-lambda-entropy 1e-3 --attention-lambda-smooth 0.0 --threshold-mode pot_adjust --batch-size 128 --teacher-embedding-stage last_intermediate
```

### Approach 5: Conjunctive-Pooling (Attention * Instance Score)

Conjunctive-pooling computes per-window attention `a_i`, per-window instance score `s_i`, combines them multiplicatively `c_i = a_i * s_i`, then aggregates to a bag score with `--conjunctive-agg`.

Setup used:

```bash
# student
python inference.py --subsets-dir Delays_Have_Dangerous_Ends/HTTP2DoS --model student --seq-in-len 64 --mil-method conjunctive_pooling --embedding-window-source model_latent --embedding-node-pool flatten --embedding-pca-components 32 --conjunctive-agg logsumexp --conjunctive-logsumexp-temperature 0.1 --inst-hidden-dim 64 --lambda-core 1.0 --lambda-entropy 1e-3 --lambda-smooth 0.0 --attention-hidden-dim 64 --attention-train-epochs 20 --attention-lr 1e-3 --attention-batch-size 64 --threshold-mode pot_adjust --batch-size 128


# teacher
python inference.py --subsets-dir Delays_Have_Dangerous_Ends/HTTP2DoS --model teacher --seq-in-len 64 --mil-method conjunctive_pooling --embedding-window-source model_latent --embedding-node-pool flatten --embedding-pca-components 32 --conjunctive-agg logsumexp --conjunctive-logsumexp-temperature 0.1 --inst-hidden-dim 64 --lambda-core 1.0 --lambda-entropy 1e-3 --lambda-smooth 0.0 --attention-hidden-dim 64 --attention-train-epochs 20 --attention-lr 1e-3 --attention-batch-size 64 --threshold-mode pot_adjust --batch-size 128 --teacher-embedding-stage last_intermediate
```

### Output Locations

Per-subset outputs are written under:
- Instance-pooling: `<subset>/<pcap_base>/Instance-Pooling/`
- Embedding-pooling: `<subset>/<pcap_base>/Embedding-Pooling/`
- Attention-pooling: `<subset>/<pcap_base>/Attention-Pooling/`
- Additive-pooling: `<subset>/<pcap_base>/Additive-Pooling/`
- Conjunctive-pooling: `<subset>/<pcap_base>/Conjunctive-Pooling/`

Multi-subset summary outputs are written under:
- Instance-pooling: `<subsets_dir>/Instance-Pooling-Summary/`
- Embedding-pooling: `<subsets_dir>/Embedding-Pooling-Summary/`
- Attention-pooling: `<subsets_dir>/Attention-Pooling-Summary/`
- Additive-pooling: `<subsets_dir>/Additive-Pooling-Summary/`
- Conjunctive-pooling: `<subsets_dir>/Conjunctive-Pooling-Summary/`


### ablation plots

```bash
python ablation_plot.py   --status-map HTTP2DoS/ablation_logs/status_map.json   --run-dir HTTP2DoS/ablation_logs/20260228_215154
```