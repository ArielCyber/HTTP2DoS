# preprocess/convert_to_events.py
import pandas as pd
import re
import json
import functools
from pathlib import Path
from typing import Tuple, Dict, List, Any

from .feature_encoder import canonicalize_authority, canonicalize_http2_path, canonicalize_method_path


def load_mapping_config():
    try:
        # Resolve config path relative to this script
        # Script is in src/preprocess/, config is in config/ (at project root)
        # Go up: src/preprocess -> src -> project root
        config_path = Path(__file__).resolve().parent.parent.parent / "config" / "event_mapping.json"
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)["mappings"]
    except Exception as e:
        print(f"[!] Warning: Could not load event mapping config: {e}")
        return {}

# Load config globally for simplicity in apply()
EVENT_MAPPINGS = load_mapping_config()


def get_label(key: str, default: str = None) -> str:
    if key in EVENT_MAPPINGS:
        return EVENT_MAPPINGS[key]["label"]
    return default if default is not None else f"UNKNOWN_{key}"


def is_true(v):
    if pd.isna(v):
        return False
    s = str(v).strip().lower()
    return s in ("1", "true", "yes", "on")


def get_first_nonnull(*vals):
    for v in vals:
        if v is not None and str(v).strip() != "":
            return str(v)
    return ""


def _parse_flags(row: pd.Series) -> int:
    """Parse http2.flags (hex string) into an integer."""
    flags_val = row.get("http2.flags", "0x00")
    if pd.isna(flags_val) or str(flags_val).strip() == "":
        return 0
    try:
        # Handle hex strings like "0x04" or just "4"
        s = str(flags_val).strip()
        # Multi-frame rows may carry caret-separated flags like "0x00^0x00".
        # Use the first flag (aligned with the first http2.type) for row-level classification.
        if "^" in s:
            s = s.split("^", 1)[0].strip()
        if s.lower().startswith("0x"):
            return int(s, 16)
        return int(s)
    except ValueError:
        return 0


def _is_flag_set(flags_int: int, mask: int) -> bool:
    return (flags_int & mask) != 0


def _extract_api_route(row: pd.Series) -> str:
    """
    Extract the API route (Method + Path) from headers if present.
    Headers are separated by '^' due to tshark aggregator config.
    Canonicalizes and templates the route to reduce capture-to-capture drift:
    - remove query params
    - normalize repeated/trailing slashes
    - template UUID/ID path segments
    """
    names = str(row.get("http2.header.name", "")).split("^")
    values = str(row.get("http2.header.value", "")).split("^")
    
    method = None
    path = None

    if ":method" in names:
        try:
            idx = names.index(":method")
            if idx < len(values):
                method = values[idx]
        except ValueError:
            pass
            
    if ":path" in names:
        try:
            idx = names.index(":path")
            if idx < len(values):
                path = values[idx]
        except ValueError:
            pass

    if method and path:
        return canonicalize_method_path(method, path)
        
    return None


def _extract_route_context(row: pd.Series) -> Dict[str, Any]:
    """
    Extract route-related context from HTTP/2 headers, when available:
      - :method
      - :path
      - :authority
      - content-type (grpc hint)

    Returns a dict with canonicalized fields that can be propagated to every event in a flow/stream.
    """
    names = str(row.get("http2.header.name", "")).split("^")
    values = str(row.get("http2.header.value", "")).split("^")

    header_map: Dict[str, str] = {}
    for i, name in enumerate(names):
        if not name:
            continue
        key = str(name).strip().lower()
        if key == "":
            continue
        if key in header_map:
            continue
        if i < len(values):
            header_map[key] = str(values[i]).strip()

    method = header_map.get(":method")
    path = header_map.get(":path")
    authority = header_map.get(":authority")
    content_type = header_map.get("content-type", "")

    api_route = None
    path_canon = None
    if method and path:
        api_route = canonicalize_method_path(method, path)
        path_canon = canonicalize_http2_path(path)

    is_grpc = 1 if ("application/grpc" in str(content_type).lower()) else 0

    return {
        "api_route": api_route,
        "http2_method": str(method).strip().upper() if method else None,
        "http2_path": path_canon,
        "http2_authority": canonicalize_authority(authority) if authority else None,
        "http2_is_grpc": is_grpc,
    }


def _classify_connection_sequence(events: List[Dict], flow_id: str, original_group: pd.DataFrame = None) -> str:
    """
    Classify an entire sequence (flow) as connection setup/teardown if 100% certain.
    Returns a label if the sequence is clearly identifiable, otherwise returns None.
    
    Args:
        events: List of event dicts with 'event' field
        flow_id: Flow ID (format: tcp_stream-http2_stream)
        original_group: Optional original DataFrame rows for this connection (for TCP flags)
    """
    if not events:
        return None
    
    # Check if this is a stream 0 sequence (connection-level only)
    # Flow ID format: "tcp_stream-http2_stream"
    parts = flow_id.split('-')
    if len(parts) != 2:
        return None
    
    try:
        http2_stream_id = int(parts[1])
    except ValueError:
        return None
    
    # Only classify stream 0 sequences (connection-level)
    if http2_stream_id != 0:
        return None
    
    # Get event names (excluding Start/End markers)
    event_names = [e.get("event", "") for e in events if e.get("frame_no", 0) not in (-1, 999999999)]
    event_names_lower = [e.lower() for e in event_names]
    
    # Check for connection teardown first (highest priority)
    # Pattern 1: GOAWAY frame (100% certain)
    has_goaway = any("goaway" in e for e in event_names_lower)
    if has_goaway:
        return "CONN_TEARDOWN"
    
    # Pattern 2: TCP-level teardown (check original data if available)
    if original_group is not None:
        has_tcp_fin = original_group["tcp.flags.fin"].apply(lambda x: is_true(x)).any()
        has_tcp_rst = original_group["tcp.flags.reset"].apply(lambda x: is_true(x)).any()
        if has_tcp_fin or has_tcp_rst:
            return "CONN_TEARDOWN"
    
    # Pattern 3: Connection Setup Sequence (100% certain)
    # Must have: PREFACE (Magic frame) AND SETTINGS
    has_preface = any("preface" in e for e in event_names_lower)
    has_settings = any("settings" in e for e in event_names_lower)
    
    if has_preface and has_settings:
        return "CONN_SETUP"
    
    # Not clearly identifiable - return None
    # (Previously classified as CONN_CONTROL sequences are now treated as unknown)
    return None


def _map_http2_type_to_base_event(row: pd.Series) -> str:
    """
    Map http2.type (numeric) + streamid + flags into a base event name.
    Follows the detailed logic from the old Event_Sequences_Old implementation.
    """
    # Wireshark decoded CSVs may use either casing for the Info column depending on the extractor.
    info = get_first_nonnull(
        row.get("_ws.col.info", ""),
        row.get("_ws.col.Info", ""),
        row.get("data.data", ""),
    )
    info_l = info.lower()

    http2_type_raw = row.get("http2.type", "")
    # Multi-frame rows can have caret-separated types like "4^8".
    # Use the first type for row-level classification.
    http2_type_primary = str(http2_type_raw).strip()
    if "^" in http2_type_primary:
        http2_type_primary = http2_type_primary.split("^", 1)[0].strip()
    if http2_type_primary.endswith(".0"):
        http2_type_primary = http2_type_primary[:-2]
    http2_type = get_first_nonnull(http2_type_primary, info).lower()
    data_data = str(row.get("data.data", "") or "").lower()

    # ---------------------------
    # PRIORITY 2 — Pref
    # ---------------------------
    if "pri * http/2.0" in data_data or "connection preface" in info_l:
        return get_label("PREFACE")

    # ---------------------------
    # PRIORITY 3 — GOAWAY
    # ---------------------------
    if "goaway" in info_l or http2_type == "goaway" or http2_type == "7":
        return get_label("GOAWAY")

    # ---------------------------
    # PRIORITY 4 — CONTINUATION
    # ---------------------------
    if "continuation" in info_l or http2_type == "continuation" or http2_type == "9":
        return get_label("CONTINUATION")

    # ---------------------------
    # PRIORITY 5 — SETTINGS
    # ---------------------------
    flags_int = _parse_flags(row)
    
    if "settings" in info_l or http2_type in ("settings", "4"):
        # ACK is bit 0x01
        if _is_flag_set(flags_int, 0x01):
            return get_label("SETTINGS_ACK")
        
        # Parse Settings Parameters from Info column
        # Example: "SETTINGS[0], INITIAL_WINDOW_SIZE=65535, MAX_CONCURRENT_STREAMS=100"
        
        # Regex for Initial Window Size
        match_iws = re.search(r'(?:INITIAL_WINDOW_SIZE|WindowSize)\s*[:=]\s*(\d+)', info, re.IGNORECASE)
        if match_iws:
            val = int(match_iws.group(1))
            if val == 0:
                return get_label("SETTINGS_IWS_0")
            else:
                return get_label("SETTINGS_IWS_NON0")
        
        # Regex for Max Concurrent Streams
        match_mcs = re.search(r'(?:MAX_CONCURRENT_STREAMS|MaxConcurrentStreams)\s*[:=]\s*(\d+)', info, re.IGNORECASE)
        if match_mcs:
            val = int(match_mcs.group(1))
            if val == 0:
                return get_label("SETTINGS_MCS_0")
            else:
                return get_label("SETTINGS_MCS_NON0")
                
        return get_label("SETTINGS_UNACK")

    # ---------------------------
    # PRIORITY 5.1 — PING
    # ---------------------------
    if "ping" in info_l or http2_type in ("ping", "6"):
        # ACK is bit 0x01
        if _is_flag_set(flags_int, 0x01):
            return get_label("PING_ACK")
        return get_label("PING_UNACK")

    # ---------------------------
    # PRIORITY 6 — WINDOW_UPDATE
    # ---------------------------
    if "window" in info_l or http2_type in ("window_update", "8"):
        # Extract window size increment from Info column if field is missing
        # Format usually: "WINDOW_UPDATE[0] window=12345"
        incr = 1  # Default to non-zero
        
        # Try to parse from Info column
        match = re.search(r'window=(\d+)', info_l)
        if match:
            try:
                incr = int(match.group(1))
            except ValueError:
                pass
        
        if incr == 0:
            return get_label("WINDOW_UPDATE_0")
        else:
            return get_label("WINDOW_UPDATE_NON0")

    # ---------------------------
    # PRIORITY 7 — HEADERS
    # ---------------------------
    if "headers" in info_l or http2_type in ("headers", "1"):
        # ES = 0x01, EH = 0x04
        es = _is_flag_set(flags_int, 0x01)
        eh = _is_flag_set(flags_int, 0x04)
        rst = is_true(row.get("tcp.flags.reset"))

        if es and eh and rst:
            return get_label("HEADERS_RST_ES_EH")
        if rst and es:
            return get_label("HEADERS_RST_ES") 
        if es and eh:
            return get_label("HEADERS_ES_EH")
        if rst:
            return get_label("HEADERS_RST")
        return get_label("HEADERS_DEFAULT")

    # ---------------------------
    # PRIORITY 8 — DATA
    # ---------------------------
    if "data" in info_l or http2_type in ("data", "0"):
        # Check TCP RST first
        if is_true(row.get("tcp.flags.reset")):
             return get_label("DATA_RST") 
             
        if _is_flag_set(flags_int, 0x01): # ES=1
            return get_label("DATA_ES")
            
        # Default DATA (ES=0) -> "Data frame !ES"
        return get_label("DATA_RST") 
        
    if is_true(row.get("tcp.flags.fin")) or is_true(row.get("tcp.flags.reset")):
        return get_label("END")

    # ---------------------------
    # PRIORITY 10 — fallback
    # ---------------------------
    return f"Frame_{http2_type or 'UNKNOWN'}"


def _append_sequence(
    container: List[Dict],
    flow_id: str,
    events: List[Dict],
    api_route: str,
    *,
    stream_ctx: Dict | None = None,
):
    """
    Helper to append a full sequence (with Start/End markers) to the results list.
    events: List of dicts {ts, frame_no, event, route, source_ip, ...}
    """
    if not events:
        return

    # Classify the entire sequence
    conn_sequence_label = _classify_connection_sequence(events, flow_id)
    
    # Use connection sequence label if available, otherwise use api_route
    final_route = api_route  # conn_sequence_label if conn_sequence_label else api_route

    # Extract source IP from events (should be consistent across all events in a flow)
    source_ip = events[0].get("source_ip") if events else None

    ctx = stream_ctx or {}

    # Start Marker
    first_ts = events[0]["ts"]
    container.append({
        "flow_id": flow_id,
        "frame_no": -1,
        "ts": first_ts - 0.001,
        "event": get_label("START"),
        "api_route": final_route,
        "http2_method": ctx.get("http2_method") or events[0].get("http2_method"),
        "http2_path": ctx.get("http2_path") or events[0].get("http2_path"),
        "http2_authority": ctx.get("http2_authority") or events[0].get("http2_authority"),
        "http2_is_grpc": int(ctx.get("http2_is_grpc") or events[0].get("http2_is_grpc", 0) or 0),
        "source_ip": source_ip,
        "frame_length": 0,
        "http2_type": None
    })

    # Real Events
    for e in events:
        container.append({
            "flow_id": flow_id,
            "frame_no": e["frame_no"],
            "ts": e["ts"],
            "event": e["event"],
            "api_route": final_route,
            "http2_method": e.get("http2_method"),
            "http2_path": e.get("http2_path"),
            "http2_authority": e.get("http2_authority"),
            "http2_is_grpc": int(e.get("http2_is_grpc", 0) or 0),
            "source_ip": source_ip,
            "frame_length": e.get("frame_length", 0),
            "http2_type": e.get("http2_type", None)
        })

    # End Marker
    last_ts = events[-1]["ts"]
    container.append({
        "flow_id": flow_id,
        "frame_no": 999999999,
        "ts": last_ts + 0.001,
        "event": get_label("END"),
        "api_route": final_route,
        "http2_method": ctx.get("http2_method") or events[-1].get("http2_method"),
        "http2_path": ctx.get("http2_path") or events[-1].get("http2_path"),
        "http2_authority": ctx.get("http2_authority") or events[-1].get("http2_authority"),
        "http2_is_grpc": int(ctx.get("http2_is_grpc") or events[-1].get("http2_is_grpc", 0) or 0),
        "source_ip": source_ip,
        "frame_length": 0,
        "http2_type": None
    })


def convert_to_events(input_csv: str, output_csv: str) -> None:
    """
    Convert decoded HTTP/2 CSV (from tshark) into a per-event CSV.
    Implements 'Shared Context' splitting:
    - Group by TCP Connection.
    - Duplicate Stream 0 (Control) events into every Stream X (Data) sequence.
    - If a connection has multiple data streams (routes), they become separate sequences
      but both inherit the shared control history.
    """
    print(f"[+] Loading decoded HTTP/2 CSV: {input_csv}")
    try:
        df = pd.read_csv(input_csv, sep='\t')
    except pd.errors.ParserError:
        print("[!] Warning: Failed to read with tab separator, retrying with comma...")
        df = pd.read_csv(input_csv, sep=',')

    # Ensure required columns
    for col in ["frame.time_epoch", "frame.number", "tcp.stream", "http2.type"]:
        if col not in df.columns:
            raise RuntimeError(f"Missing column in decoded CSV: {col}")

    all_new_rows = []
    
    # Group by TCP Stream (Connection)
    grouped = df.groupby("tcp.stream")
    print(f"[+] Processing {len(grouped)} TCP connections...")

    for tcp_stream_id, group in grouped:
        # Sort by time to ensure correct interleaving order initially
        group = group.sort_values(["frame.time_epoch", "frame.number"])
        
        # Track first and last frames for connection labeling
        first_frame_no = int(group["frame.number"].min())
        last_frame_no = int(group["frame.number"].max())
        
        # Extract source IP from the first row (assuming consistent direction)
        # Use ip.src if available, otherwise try to infer from the connection
        source_ip = None
        if "ip.src" in group.columns:
            # Get the most common source IP in this TCP stream (should be consistent)
            source_ips = group["ip.src"].dropna().unique()
            if len(source_ips) > 0:
                # Use the first non-null source IP (should be consistent across the stream)
                source_ip = str(source_ips[0]).strip()
        
        control_events = []
        stream_events = {} # {stream_id (int): [event_dicts]}
        
        for _, row in group.iterrows():
            # Parse Stream IDs (can be "0", "1", "0^1")
            s_ids_str = str(row.get("http2.streamid", "0"))
            s_ids = set()
            for part in s_ids_str.split('^'):
                try:
                    val = int(part)
                    s_ids.add(val)
                except ValueError:
                    pass
            if not s_ids: 
                s_ids.add(0) # Default to 0 if empty/parse error

            base_event = _map_http2_type_to_base_event(row)
            ts = float(row["frame.time_epoch"])
            frame_no = int(row["frame.number"])
            route_ctx = _extract_route_context(row)
            route = route_ctx.get("api_route")  # Extract route if present (e.g. HEADERS)
            
            # Extract frame length (http2.length)
            frame_length = 0
            if "http2.length" in row and pd.notna(row["http2.length"]):
                try:
                    # Handle multiple values (e.g., "42^4" for multiple frames)
                    length_str = str(row["http2.length"])
                    if '^' in length_str:
                        # Sum all frame lengths if multiple
                        lengths = [int(x) for x in length_str.split('^') if x.strip()]
                        frame_length = sum(lengths)
                    else:
                        frame_length = int(float(length_str))
                except (ValueError, TypeError):
                    frame_length = 0
            
            # Extract HTTP/2 type to identify DATA frames
            http2_type = None
            if "http2.type" in row and pd.notna(row["http2.type"]):
                try:
                    type_str = str(row["http2.type"])
                    if '^' in type_str:
                        # Use first type if multiple
                        http2_type = int(type_str.split('^')[0])
                    else:
                        http2_type = int(float(type_str))
                except (ValueError, TypeError):
                    http2_type = None

            event_obj = {
                "ts": ts,
                "frame_no": frame_no,
                "event": base_event,
                "route": route,
                "http2_method": route_ctx.get("http2_method"),
                "http2_path": route_ctx.get("http2_path"),
                "http2_authority": route_ctx.get("http2_authority"),
                "http2_is_grpc": route_ctx.get("http2_is_grpc", 0),
                "source_ip": source_ip,
                "frame_length": frame_length,
                "http2_type": http2_type
            }

            # Logic: 
            # - If packet concerns purely Stream 0 -> Add to Control List.
            # - If packet concerns Stream > 0 -> Add to Specific Stream List.
            # - If packet concerns both (rare "0^1") -> Add to Specific Stream (it's data-related context).
            
            has_data_stream = any(s > 0 for s in s_ids)
            
            if not has_data_stream:
                event_obj["is_control"] = True
                control_events.append(event_obj)
            else:
                event_obj["is_control"] = False
                for s in s_ids:
                    if s == 0: continue
                    if s not in stream_events:
                        stream_events[s] = []
                    stream_events[s].append(event_obj)

        # Build Sequences for this Connection
        
        # Case A: No Data Streams (Only Control) -> One sequence
        # Check if we can classify it as connection setup/teardown
        if not stream_events:
            flow_id = f"{tcp_stream_id}-0"
            # Classify the sequence (pass original group for TCP flag checking)
            conn_label = _classify_connection_sequence(control_events, flow_id, group)
            final_route = conn_label if conn_label else "unknown"
            _append_sequence(all_new_rows, flow_id, control_events, final_route)
            continue
            
        # Case B: Data Streams Exist -> Create sequence per stream
        for s_id, s_rows in stream_events.items():
            # 1. Merge Shared Control + Specific Stream
            merged = control_events + s_rows
            
            # 2. Sort by time/frame to interleave correctly
            merged.sort(key=lambda x: (x["ts"], x["frame_no"]))
            
            # 3. Determine Route for this specific stream
            # Iterate through stream-specific rows to find route (Control rows don't have it)
            final_route = "unknown"
            final_method = None
            final_path = None
            final_authority = None
            final_is_grpc = 0
            for r in s_rows:
                if r["route"]:
                    final_route = r["route"]
                if not final_method and r.get("http2_method"):
                    final_method = r.get("http2_method")
                if not final_path and r.get("http2_path"):
                    final_path = r.get("http2_path")
                if not final_authority and r.get("http2_authority"):
                    final_authority = r.get("http2_authority")
                if not final_is_grpc and r.get("http2_is_grpc"):
                    final_is_grpc = int(r.get("http2_is_grpc") or 0)

                if final_route != "unknown" and final_method and final_path and final_authority:
                    break

            # Propagate the resolved stream context to all *non-control* events in this sequence.
            for e in merged:
                if e.get("is_control"):
                    continue
                if final_method and not e.get("http2_method"):
                    e["http2_method"] = final_method
                if final_path and not e.get("http2_path"):
                    e["http2_path"] = final_path
                if final_authority and not e.get("http2_authority"):
                    e["http2_authority"] = final_authority
                if final_is_grpc and not e.get("http2_is_grpc"):
                    e["http2_is_grpc"] = final_is_grpc
            
            # 4. Construct ID and Append
            flow_id = f"{tcp_stream_id}-{s_id}"
            _append_sequence(
                all_new_rows,
                flow_id,
                merged,
                final_route,
                stream_ctx={
                    "http2_method": final_method,
                    "http2_path": final_path,
                    "http2_authority": final_authority,
                    "http2_is_grpc": final_is_grpc,
                },
            )

    # Convert to DataFrame
    events_df = pd.DataFrame(all_new_rows)

    # Final sort for the whole file
    events_df.sort_values(["flow_id", "ts", "frame_no"], inplace=True)
    events_df.reset_index(drop=True, inplace=True)

    print(f"[+] Writing event table to: {output_csv}")
    events_df.to_csv(output_csv, index=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    convert_to_events(args.input, args.output)
