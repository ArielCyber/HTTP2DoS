# preprocess/create_full_pairs.py
import csv
from typing import List, Tuple


def _load_sequences(event_file: str, time_file: str) -> Tuple[List[List[str]], List[List[float]]]:
    events_all: List[List[str]] = []
    times_all: List[List[float]] = []

    with open(event_file, "r", encoding="utf-8") as ev_f, open(
        time_file, "r", encoding="utf-8"
    ) as ts_f:
        for ev_line, ts_line in zip(ev_f, ts_f):
            events = [e.strip() for e in ev_line.strip().split("→")]
            if len(events) == 1 and "→" not in ev_line:
                # maybe separated by spaces
                events = [e for e in ev_line.strip().split() if e]

            times = [float(x) for x in ts_line.strip().split(",") if x.strip()]

            if len(events) != len(times):
                # Best effort: skip inconsistent lines
                continue

            events_all.append(events)
            times_all.append(times)

    return events_all, times_all


def create_pairs(event_file: str, time_file: str, output_csv: str) -> None:
    """
    Build all ordered pairs (i < j) per sequence:
      seq_id, i, j, event_i, event_j, time_i, time_j, delta_t, rank
    """
    print(f"[+] Loading sequences from {event_file} and {time_file}")
    all_events, all_times = _load_sequences(event_file, time_file)

    print(f"[+] Building pairs into {output_csv}")
    with open(output_csv, "w", newline="", encoding="utf-8") as f_out:
        writer = csv.writer(f_out)
        writer.writerow(
            [
                "seq_id",
                "i",
                "j",
                "event_i",
                "event_j",
                "time_i",
                "time_j",
                "delta_t",
                "rank",
            ]
        )

        for seq_id, (events, times) in enumerate(zip(all_events, all_times), start=1):
            n = len(events)
            for i in range(n):
                for j in range(i + 1, n):
                    e_i = events[i]
                    e_j = events[j]
                    t_i = times[i]
                    t_j = times[j]
                    delta_t = t_j - t_i
                    rank = j - i  # how far apart they are
                    writer.writerow(
                        [
                            seq_id,
                            i,
                            j,
                            e_i,
                            e_j,
                            f"{t_i:.9f}",
                            f"{t_j:.9f}",
                            f"{delta_t:.9f}",
                            rank,
                        ]
                    )

    print(f"[+] Event pairs written to: {output_csv}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--events", required=True)
    parser.add_argument("--times", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    create_pairs(args.events, args.times, args.output)
