# main.py
import argparse
from pathlib import Path

from src.preprocess.pcap_parse import parse_pcap
from src.preprocess.convert_to_events import convert_to_events
from src.preprocess.add_delta_time import add_delta_time
from src.preprocess.event_order import generate_event_orders
from src.preprocess.create_full_pairs import create_pairs
from src.preprocess.build_dataset import build_dataset


def main():
    parser = argparse.ArgumentParser(description="Process PCAP files and build HTTP/2 event dataset")
    parser.add_argument(
        "--dataset-type",
        type=str,
        choices=["train", "test"],
        default="train",
        help="Type of dataset: 'train' or 'test' (default: 'train')"
    )
    parser.add_argument(
        "--pcap",
        type=str,
        default=None,
        help="Path to input PCAP file (default: data/api-traffic.pcap)"
    )
    parser.add_argument(
        "--keylog",
        type=str,
        default=None,
        help="Path to TLS keylog file (default: data/tls-keys.log)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for preprocessed data (default: preprocessed_data)"
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="HTTP2DoS",
        help="Dataset name for directory structure (default: HTTP2DoS)"
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="",
        help="Subset identifier (e.g., 'A-1', 'default'). Omit this argument to use empty string (default)."
    )
    
    args = parser.parse_args()
    # Use dataset-specific data directory
    data_dir = Path("data") / args.dataset_name
    out_dir = Path(args.output_dir) if args.output_dir else Path("preprocessed_data")
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Input paths (default to dataset-specific directory)
    pcap_path = Path(args.pcap) if args.pcap else data_dir / "api-traffic.pcap"
    keylog_path = Path(args.keylog) if args.keylog else data_dir / "tls-keys.log"
    
    dataset_type = args.dataset_type
    print(f"[+] Dataset type: {dataset_type.upper()}")
    print(f"[+] Dataset name: {args.dataset_name}")
    print(f"[+] Data directory: {data_dir}")

    # Intermediate files (in dataset-specific directory)
    decoded_csv = data_dir / "decoded-http2.csv"
    events_csv = data_dir / "http2_events.csv"
    events_delta_csv = data_dir / "http2_events_with_delta.csv"
    event_orders_file = data_dir / "http2_event_orders.txt"
    timestamp_orders_file = data_dir / "http2_timestamp_orders.txt"
    event_pairs_csv = data_dir / "event_pairs.csv"

    # 1) PCAP → decoded HTTP/2 CSV using tshark
    parse_pcap(
        tshark_path="tshark",          # change if you need a full path
        pcap_path=str(pcap_path),
        tls_keylog=str(keylog_path),
        out_csv=str(decoded_csv),
    )

    # 2) decoded-http2.csv → one event per HTTP/2 frame
    convert_to_events(
        input_csv=str(decoded_csv),
        output_csv=str(events_csv),
    )

    # 3) Add delta-time between consecutive events per flow
    add_delta_time(
        input_csv=str(events_csv),
        output_csv=str(events_delta_csv),
    )

    # 4) Build event-order and timestamp-order sequences (for analysis/pairs)
    generate_event_orders(
        input_csv=str(events_delta_csv),
        event_file=str(event_orders_file),
        time_file=str(timestamp_orders_file),
    )

    # 5) Build all event pairs (seq_id, event_i, event_j, time_i, time_j, delta, rank)
    create_pairs(
        event_file=str(event_orders_file),
        time_file=str(timestamp_orders_file),
        output_csv=str(event_pairs_csv),
    )

    # 6) Build dataset (.npy files + event mapping)
    build_dataset(
        input_csv=str(events_delta_csv),
        output_dir=str(out_dir),
        dataset_type=dataset_type,
        dataset_name=args.dataset_name,
        subset=args.subset,
    )

    print("\n[+] Full preprocessing pipeline finished.")
    print(f"[+] data files are in: {out_dir}")


if __name__ == "__main__":
    main()
