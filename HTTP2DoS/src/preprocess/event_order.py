# preprocess/event_order.py
import pandas as pd


def generate_event_orders(
    input_csv: str,
    event_file: str,
    time_file: str,
) -> None:
    """
    Build simple per-flow sequences:
      event_file: one line per flow:  Event1 → Event2 → Event3 ...
      time_file : one line per flow:  t1,t2,t3,...
    """
    print(f"[+] Loading {input_csv}")
    df = pd.read_csv(input_csv)

    required = {"flow_id", "ts", "event"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Missing columns in {input_csv}: {missing}")

    # Filter frontend/static routes
    if "api_route" in df.columns:
        original_len = len(df)
        mask = df["api_route"].astype(str).str.contains("/static/rest_framework", na=False)
        df = df[~mask]
        print(f"[+] Filtered frontend static routes: {original_len} -> {len(df)} events")

    # Sort by flow_id, then timestamp, then frame_no (if available) to ensure correct order
    sort_cols = ["flow_id", "ts"]
    if "frame_no" in df.columns:
        sort_cols.append("frame_no")
    
    df = df.sort_values(sort_cols).reset_index(drop=True)

    with open(event_file, "w", encoding="utf-8") as ev_out, open(
        time_file, "w", encoding="utf-8"
    ) as ts_out:
        for flow_id, g in df.groupby("flow_id"):
            events = g["event"].tolist()
            times = g["ts"].tolist()
            
            # Extract route (take first non-null)
            route = "Unknown"
            if "api_route" in g.columns:
                r = g["api_route"].dropna().first_valid_index()
                if r is not None:
                    route = g.loc[r, "api_route"]

            ev_line = f"Route: [{route}] Sequence: " + " → ".join(events)
            ts_line = ",".join(f"{float(t):.9f}" for t in times)

            ev_out.write(ev_line + "\n")
            ts_out.write(ts_line + "\n")

    print(f"[+] Event sequences written to: {event_file}")
    print(f"[+] Timestamp sequences written to: {time_file}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--events_out", required=True)
    parser.add_argument("--times_out", required=True)
    args = parser.parse_args()

    generate_event_orders(args.input, args.events_out, args.times_out)
