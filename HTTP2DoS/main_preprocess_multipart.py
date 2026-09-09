# main_preprocess_multipart.py
"""
Multi-part dataset preprocessing for HTTP2DoS.

This script auto-discovers subsets from the data directory and processes them.
For HTTP2DoS, the convention is:
  - {subset_id}-NORMAL/ -> training data
  - {subset_id}-MIXED/  -> test data

Each subset is preprocessed and stored in:
  preprocessed_data/{dataset_name}/{subset_id}/

Usage:
  python main_preprocess_multipart.py --dataset-name HTTP2DoS
  python main_preprocess_multipart.py --dataset-name HTTP2DoS --subset 122918  # Process specific subset
"""
import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from src.preprocess.pcap_parse import parse_pcap
from src.preprocess.convert_to_events import convert_to_events
from src.preprocess.add_delta_time import add_delta_time
from src.preprocess.event_order import generate_event_orders
from src.preprocess.create_full_pairs import create_pairs
from src.preprocess.build_dataset import build_dataset


def discover_subsets(data_dir: Path) -> Dict[str, Dict[str, Path]]:
    """
    Discover subsets from the data directory.
    
    Looks for directories matching the pattern:
      {subset_id}-NORMAL/  and  {subset_id}-MIXED/
    
    Args:
        data_dir: Path to the dataset directory (e.g., data/HTTP2DoS/)
    
    Returns:
        Dictionary mapping subset_id -> {"train": path, "test": path}
    """
    subsets: Dict[str, Dict[str, Path]] = {}
    
    if not data_dir.exists():
        print(f"[!] Data directory not found: {data_dir}")
        return subsets
    
    # Find all directories
    for item in data_dir.iterdir():
        if not item.is_dir():
            continue
        
        name = item.name
        
        # Match patterns like "122918-NORMAL" or "122918-MIXED"
        match = re.match(r"^(\d+)-(NORMAL|MIXED)$", name)
        if match:
            subset_id = match.group(1)
            data_type = match.group(2).lower()
            
            if subset_id not in subsets:
                subsets[subset_id] = {}
            
            if data_type == "normal":
                subsets[subset_id]["train"] = item
            elif data_type == "mixed":
                subsets[subset_id]["test"] = item
    
    # Filter out incomplete subsets (missing either train or test)
    complete_subsets = {}
    for subset_id, paths in subsets.items():
        if "train" in paths and "test" in paths:
            complete_subsets[subset_id] = paths
        else:
            missing = []
            if "train" not in paths:
                missing.append("NORMAL (train)")
            if "test" not in paths:
                missing.append("MIXED (test)")
            print(f"[!] Skipping incomplete subset {subset_id}: missing {', '.join(missing)}")
    
    return complete_subsets


def process_single_part(
    data_path: Path,
    output_dir: Path,
    dataset_name: str,
    subset_id: str,
    dataset_type: str,
) -> bool:
    """
    Process a single part (train or test) of a subset.
    
    Args:
        data_path: Path to the data folder (e.g., data/HTTP2DoS/122918-NORMAL/)
        output_dir: Output directory for preprocessed data
        dataset_name: Name of the dataset (e.g., "HTTP2DoS")
        subset_id: Subset identifier (e.g., "122918")
        dataset_type: "train" or "test"
    
    Returns:
        True if successful, False otherwise
    """
    print(f"\n{'='*60}")
    print(f"Processing {dataset_type.upper()} data for subset {subset_id}")
    print(f"Source: {data_path}")
    print(f"{'='*60}")
    
    # Input paths
    pcap_path = data_path / "api-traffic.pcap"
    keylog_path = data_path / "tls-keys.log"
    
    if not pcap_path.exists():
        print(f"[!] PCAP file not found: {pcap_path}")
        return False
    
    if not keylog_path.exists():
        print(f"[!] TLS keylog file not found: {keylog_path}")
        return False
    
    # Intermediate files (in data_path to avoid conflicts)
    decoded_csv = data_path / "decoded-http2.csv"
    events_csv = data_path / "http2_events.csv"
    events_delta_csv = data_path / "http2_events_with_delta.csv"
    event_orders_file = data_path / "http2_event_orders.txt"
    timestamp_orders_file = data_path / "http2_timestamp_orders.txt"
    event_pairs_csv = data_path / "event_pairs.csv"
    
    try:
        # 1) PCAP → decoded HTTP/2 CSV using tshark
        print(f"\n[Step 1/6] Parsing PCAP file...")
        parse_pcap(
            tshark_path="tshark",
            pcap_path=str(pcap_path),
            tls_keylog=str(keylog_path),
            out_csv=str(decoded_csv),
        )
        
        # 2) decoded-http2.csv → one event per HTTP/2 frame
        print(f"\n[Step 2/6] Converting to events...")
        convert_to_events(
            input_csv=str(decoded_csv),
            output_csv=str(events_csv),
        )
        
        # 3) Add delta-time between consecutive events per flow
        print(f"\n[Step 3/6] Adding delta time...")
        add_delta_time(
            input_csv=str(events_csv),
            output_csv=str(events_delta_csv),
        )
        
        # 4) Build event-order and timestamp-order sequences
        print(f"\n[Step 4/6] Generating event orders...")
        generate_event_orders(
            input_csv=str(events_delta_csv),
            event_file=str(event_orders_file),
            time_file=str(timestamp_orders_file),
        )
        
        # 5) Build all event pairs
        print(f"\n[Step 5/6] Creating event pairs...")
        create_pairs(
            event_file=str(event_orders_file),
            time_file=str(timestamp_orders_file),
            output_csv=str(event_pairs_csv),
        )
        
        # 6) Build dataset (.npy files + event mapping)
        # Output goes to preprocessed_data/{dataset_name}/{subset_id}/
        print(f"\n[Step 6/6] Building dataset...")
        subset_output_dir = output_dir / dataset_name / subset_id
        subset_output_dir.mkdir(parents=True, exist_ok=True)
        
        build_dataset(
            input_csv=str(events_delta_csv),
            output_dir=str(output_dir),
            dataset_type=dataset_type,
            dataset_name=f"{dataset_name}/{subset_id}",  # Creates nested structure
            subset="",  # No additional prefix needed since we have separate directories
        )
        
        print(f"\n[+] Successfully processed {dataset_type.upper()} for subset {subset_id}")
        return True
        
    except Exception as e:
        print(f"\n[!] Error processing {dataset_type} for subset {subset_id}: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Multi-part dataset preprocessing for HTTP2DoS"
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="HTTP2DoS",
        help="Dataset name (default: HTTP2DoS)"
    )
    parser.add_argument(
        "--subset",
        type=str,
        default=None,
        help="Specific subset to process (e.g., '122918'). If not specified, all subsets are processed."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="preprocessed_data",
        help="Output directory for preprocessed data (default: preprocessed_data)"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Data directory (default: data/{dataset_name})"
    )
    
    args = parser.parse_args()
    
    # Set up paths
    data_dir = Path(args.data_dir) if args.data_dir else Path("data") / args.dataset_name
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"[+] Dataset name: {args.dataset_name}")
    print(f"[+] Data directory: {data_dir}")
    print(f"[+] Output directory: {output_dir}")
    
    # Discover subsets
    print(f"\n[+] Discovering subsets in {data_dir}...")
    subsets = discover_subsets(data_dir)
    
    if not subsets:
        print(f"[!] No complete subsets found in {data_dir}")
        print("[!] Expected directories matching pattern: {id}-NORMAL and {id}-MIXED")
        return
    
    print(f"[+] Found {len(subsets)} complete subset(s): {sorted(subsets.keys())}")
    
    # Filter to specific subset if requested
    if args.subset:
        if args.subset not in subsets:
            print(f"[!] Subset '{args.subset}' not found. Available: {sorted(subsets.keys())}")
            return
        subsets = {args.subset: subsets[args.subset]}
        print(f"[+] Processing only subset: {args.subset}")
    
    # Process each subset
    results = {}
    for subset_id in sorted(subsets.keys()):
        paths = subsets[subset_id]
        
        print(f"\n{'#'*60}")
        print(f"# SUBSET: {subset_id}")
        print(f"{'#'*60}")
        
        subset_results = {}
        
        # Process training data (NORMAL)
        train_success = process_single_part(
            data_path=paths["train"],
            output_dir=output_dir,
            dataset_name=args.dataset_name,
            subset_id=subset_id,
            dataset_type="train",
        )
        subset_results["train"] = train_success
        
        # Process test data (MIXED)
        test_success = process_single_part(
            data_path=paths["test"],
            output_dir=output_dir,
            dataset_name=args.dataset_name,
            subset_id=subset_id,
            dataset_type="test",
        )
        subset_results["test"] = test_success
        
        results[subset_id] = subset_results
    
    # Print summary
    print(f"\n\n{'='*60}")
    print("PREPROCESSING SUMMARY")
    print(f"{'='*60}")
    
    all_success = True
    for subset_id in sorted(results.keys()):
        subset_results = results[subset_id]
        train_status = "✓" if subset_results["train"] else "✗"
        test_status = "✓" if subset_results["test"] else "✗"
        
        if not (subset_results["train"] and subset_results["test"]):
            all_success = False
        
        print(f"Subset {subset_id}: train={train_status}, test={test_status}")
    
    print(f"\n[+] Output location: {output_dir / args.dataset_name}")
    
    if all_success:
        print("\n[+] All subsets preprocessed successfully!")
    else:
        print("\n[!] Some subsets had errors. Check the logs above.")


if __name__ == "__main__":
    main()

