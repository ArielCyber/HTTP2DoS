# preprocess/add_delta_time.py
import pandas as pd


def add_delta_time(input_csv: str, output_csv: str) -> None:
    """
    For each flow_id, compute delta time between consecutive events.
    """
    print(f"[+] Loading events CSV: {input_csv}")
    df = pd.read_csv(input_csv)

    required = {"flow_id", "ts", "event", "frame_no"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Missing columns in {input_csv}: {missing}")

    df = df.sort_values(["flow_id", "ts", "frame_no"]).reset_index(drop=True)

    deltas = []
    prev_flow = None
    prev_ts = None

    for _, row in df.iterrows():
        flow = row["flow_id"]
        ts = float(row["ts"])

        if flow != prev_flow:
            delta = 0.0
        else:
            delta = ts - prev_ts

        deltas.append(delta)
        prev_flow = flow
        prev_ts = ts

    df["delta"] = deltas

    print(f"[+] Writing events-with-delta CSV: {output_csv}")
    df.to_csv(output_csv, index=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    add_delta_time(args.input, args.output)
