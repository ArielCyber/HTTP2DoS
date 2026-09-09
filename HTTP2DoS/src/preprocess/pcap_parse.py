# preprocess/pcap_parse.py
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import List


# Fields to extract. You can extend this if needed.
TSHARK_FIELDS_ALL: List[str] = [
    # Basic metadata
    "frame.time_epoch",
    "frame.number",
    "tcp.stream",
    "ip.src",
    "ip.dst",
    "tcp.srcport",
    "tcp.dstport",
    "_ws.col.Info",  # Frame description like "HEADERS{0}", "SETTINGS", "DATA"

    # HTTP/2 core fields
    "http2.streamid",
    "http2.type",
    "http2.length",
    "http2.flags",
    # Specific flag fields removed for compatibility; we will parse http2.flags
    
    # TCP flags for connection state
    "tcp.flags.reset",
    "tcp.flags.fin",

    # Raw data (for checking connection preface)
    "data.data",

    #"http2.headers", # Contains raw HPACK header block (looks like encrypted data)
    "http2.header.name",
    "http2.header.value",
    #"http2.data.len",
    "http2.padding",
    #"http2.priority.exclusive",
    #"http2.priority.weight",
    #"http2.priority.dependson",
    #"http2.window_size_increment",

    # TLS info (optional)
    # "ssl.record.content_type", # Deprecated in newer Wireshark versions
    "tls.record.content_type",
]


def ensure_tshark_exists(tshark_path: str) -> bool:
    """
    Try to check if tshark exists locally.
    Return True if found, False otherwise.
    """
    try:
        subprocess.run(
            [tshark_path, "-v"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        return True
    except Exception:
        return False


def count_packets_in_pcap(tshark_path: str, pcap_path: str, use_docker: bool = False) -> int:
    """
    Count total packets in PCAP file using capinfos (Docker) or tshark (local).
    Returns the total packet count.
    """
    if use_docker:
        pcap = Path(pcap_path).resolve()
        data_dir = pcap.parent
        # Use capinfos with Debian image for consistency and reliability
        # Install wireshark-common (includes capinfos) on-the-fly
        capinfos_cmd = f"capinfos /data/{pcap.name}"
        shell_cmd = (
            "export DEBIAN_FRONTEND=noninteractive && "
            "if ! command -v capinfos >/dev/null 2>&1; then "
            "echo 'wireshark-common wireshark-common/install-setuid boolean false' | debconf-set-selections && "
            "apt-get update -qq >/dev/null 2>&1 && "
            "apt-get install -y -qq --no-install-recommends wireshark-common >/dev/null 2>&1 || "
            "(apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends wireshark-common); "
            "fi && "
            f"{capinfos_cmd}"
        )
        cmd = [
            "docker", "run", "--rm",
            "-v", f"{data_dir}:/data",
            "-e", "DEBIAN_FRONTEND=noninteractive",
            "debian:bookworm-slim",
            "/bin/bash", "-c", shell_cmd,
        ]
    else:
        # Try capinfos first (faster), fallback to tshark
        pcap_file = Path(pcap_path)
        capinfos_cmd = ["capinfos", str(pcap_file)]
        try:
            subprocess.run(
                ["capinfos", "-v"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=2,
            )
            cmd = capinfos_cmd
        except (FileNotFoundError, subprocess.TimeoutExpired):
            # Fallback to tshark
            cmd = [
                tshark_path,
                "-r", pcap_path,
                "-T", "fields",
                "-e", "frame.number",
            ]
    
    try:
        # Use Popen with communicate() to avoid hanging
        # Use binary mode and decode manually to handle encoding issues
        with open(os.devnull, 'wb') as devnull:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=devnull,  # Redirect stderr to avoid buffer issues
                text=False,  # Use binary mode
            )
            
            # Use communicate with shorter timeout for counting (should be fast)
            try:
                stdout_bytes, _ = proc.communicate(timeout=30)  # Shorter timeout for counting
            except subprocess.TimeoutExpired:
                print("[!] Packet counting timed out, killing process...")
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    # Force terminate if still hanging
                    try:
                        proc.terminate()
                        proc.wait(timeout=2)
                    except Exception:
                        pass
                return 0
        
        # Decode stdout with error handling
        try:
            stdout = stdout_bytes.decode('utf-8', errors='replace')
        except (UnicodeDecodeError, AttributeError):
            # Fallback to latin-1 or ignore errors
            try:
                stdout = stdout_bytes.decode('latin-1', errors='replace')
            except (UnicodeDecodeError, AttributeError):
                stdout = ""
        
        # Process stdout output
        if stdout:
            # Check if we used capinfos (output format: "Number of packets:   2009")
            if "Number of packets" in stdout:
                # Parse capinfos output - look for "Number of packets:   2009"
                for line in stdout.split('\n'):
                    if "Number of packets" in line:
                        # Extract number from line like "Number of packets:   2009"
                        parts = line.split(':')
                        if len(parts) > 1:
                            try:
                                count = int(parts[1].strip().split()[0])
                                return count
                            except (ValueError, IndexError):
                                pass
            else:
                # Process tshark output (one frame number per line)
                lines = [line.strip() for line in stdout.strip().split('\n') if line.strip()]
                # Filter out header line if it exists
                lines = [line for line in lines if not line.startswith('frame.number')]
                # Only return count if we have valid numeric frame numbers
                if lines and all(line.isdigit() for line in lines):
                    return len(lines)
        
        return 0
    except subprocess.TimeoutExpired:
        # If counting fails, return 0 (unknown)
        return 0
    except Exception as e:
        # Log the exception for debugging but don't crash
        print(f"[!] Warning: Could not count packets: {e}")
        return 0


def _run_tshark_local(tshark_path: str, pcap_path: str, tls_keylog: str, out_csv: str, timeout: int = 300):
    """
    Original local execution mode.
    """
    field_args = []
    for f in TSHARK_FIELDS_ALL:
        field_args += ["-e", f]

    cmd = [
        tshark_path,
        "-r",
        pcap_path,
        "-o",
        "tls.keylog_file:" + tls_keylog,
        "-2",
        "-Y",  # Changed from -R (deprecated) to -Y (display filter)
        "http2",
        "-T",
        "fields",
        *field_args,
        "-E",
        "header=y",
        "-E",
        "separator=/t",
        "-E",
        "quote=d",
        "-E",
        "occurrence=a",
        "-E",
        "aggregator=^",
    ]

    print("[*] Running local tshark…")
    print(f"[*] Processing PCAP file: {pcap_path}")
    print("[*] Starting tshark processing (this may take a while)...")

    env = os.environ.copy()
    env["SSLKEYLOGFILE"] = tls_keylog

    try:
        with open(out_csv, "w", encoding="utf-8", newline="") as f_out:
            proc = subprocess.Popen(cmd, stdout=f_out, stderr=subprocess.PIPE, env=env, bufsize=1)
            # Poll for completion with progress indication
            start_time = time.time()
            last_update = start_time
            
            while proc.poll() is None:
                time.sleep(1)
                elapsed = time.time() - start_time
                # Update progress every 5 seconds
                if elapsed - last_update >= 5:
                    print(f"[*] Still processing... ({int(elapsed)}s elapsed)")
                    last_update = elapsed
                
                # Check timeout
                if elapsed > timeout:
                    proc.kill()
                    proc.wait()
                    raise subprocess.TimeoutExpired(cmd, timeout)
            
            # Get stderr after process completes
            _, stderr = proc.communicate()
    except subprocess.TimeoutExpired:
        if 'proc' in locals():
            proc.kill()
            proc.wait()
        raise SystemExit(f"tshark timed out after {timeout} seconds. The PCAP file might be too large or corrupted.")

    if proc.returncode != 0:
        stderr_text = (stderr or b"").decode("utf-8", errors="ignore")
        raise SystemExit(f"tshark failed with code {proc.returncode}:\n{stderr_text}")

    print(f"[+] Local tshark: output written to {out_csv}")


def _run_tshark_docker(pcap_path: str, tls_keylog: str, out_csv: str, timeout: int = 300):
    """
    Executes tshark inside a Docker container named `tshark-only`.
    """
    print("[*] Running tshark inside Docker…")
    print(f"[*] Processing PCAP file: {pcap_path}")
    print(f"[*] This may take a while for large files...")

    pcap = Path(pcap_path).resolve()
    keylog = Path(tls_keylog).resolve()
    out_csv_path = Path(out_csv).resolve()

    # Both must be inside /data mount
    data_dir = pcap.parent

    if keylog.parent != data_dir:
        raise RuntimeError(
            f"TLS keylog file must be in the same directory as the PCAP.\n"
            f"PCAP dir: {data_dir}\nTLS keylog dir: {keylog.parent}"
        )

    # Build field args for tshark
    field_args = []
    for f in TSHARK_FIELDS_ALL:
        field_args += ["-e", f]

    # Build field args for tshark
    field_args = []
    for f in TSHARK_FIELDS_ALL:
        field_args += ["-e", f]

    # Use Debian-based image and install tshark on-the-fly
    # This is more reliable than trying to find tshark in linuxserver/wireshark
    tshark_args = [
        "-r", f"/data/{pcap.name}",
        "-o", "tls.keylog_file:/data/tls-keys.log",
        "-2", "-Y", "http2",
        "-T", "fields",
    ]
    tshark_args.extend(field_args)
    tshark_args.extend([
        "-E", "header=y",
        "-E", "separator=/t",
        "-E", "quote=d",
        "-E", "occurrence=a",
        "-E", "aggregator=^",
    ])
    
    # Build shell command that installs tshark if needed and runs it
    # Pre-configure wireshark-common to avoid prompts
    tshark_args_str = " ".join(shlex.quote(str(arg)) for arg in tshark_args)
    shell_cmd = (
        "export DEBIAN_FRONTEND=noninteractive && "
        "if ! command -v tshark >/dev/null 2>&1; then "
        "echo 'wireshark-common wireshark-common/install-setuid boolean false' | debconf-set-selections && "
        "apt-get update -qq >/dev/null 2>&1 && "
        "apt-get install -y -qq --no-install-recommends tshark >/dev/null 2>&1 || "
        "(apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends tshark); "
        "fi && "
        f"tshark {tshark_args_str}"
    )
    
    cmd = [
        "docker", "run", "--rm",
        "-v", f"{data_dir}:/data",
        "-e", "SSLKEYLOGFILE=/data/tls-keys.log",
        "-e", "DEBIAN_FRONTEND=noninteractive",  # Prevent installation prompts
        "debian:bookworm-slim",  # Use Debian image with tshark available
        "/bin/bash", "-c", shell_cmd,
    ]

    # Run Docker and write stdout into your output CSV
    # Suppress Docker's own logging by redirecting stderr to devnull initially
    # We'll capture tshark errors separately
    print("[*] Starting tshark processing (this may take a while)...")
    print("[*] Installing tshark in container (first run only)...")
    
    try:
        # Capture stderr temporarily to see errors
        stderr_capture = subprocess.PIPE
        with open(out_csv_path, "w", encoding="utf-8", newline="") as f_out:
            proc = subprocess.Popen(
                cmd, 
                stdout=f_out, 
                stderr=stderr_capture,
            )
            # Poll for completion with progress indication
            start_time = time.time()
            last_update = start_time
            
            while proc.poll() is None:
                time.sleep(1)
                elapsed = time.time() - start_time
                # Update progress every 5 seconds
                if elapsed - last_update >= 5:
                    print(f"[*] Still processing... ({int(elapsed)}s elapsed)")
                    last_update = elapsed
                
                # Check timeout
                if elapsed > timeout:
                    proc.kill()
                    proc.wait()
                    raise subprocess.TimeoutExpired(cmd, timeout)
            
            # Get stderr after process completes
            _, stderr_bytes = proc.communicate()
            
    except subprocess.TimeoutExpired:
        if 'proc' in locals():
            proc.kill()
            proc.wait()
        raise SystemExit(f"Docker tshark timed out after {timeout} seconds. The PCAP file might be too large or corrupted.")

    if proc.returncode != 0:
        # Check if output file was created
        if out_csv_path.exists() and out_csv_path.stat().st_size > 0:
            # File was created, might be a warning rather than error
            print(f"[!] Warning: Docker tshark exited with code {proc.returncode}, but output file was created")
        else:
            # Decode stderr to show error message
            stderr_text = ""
            if stderr_bytes:
                try:
                    stderr_text = stderr_bytes.decode('utf-8', errors='replace')
                except Exception:
                    try:
                        stderr_text = stderr_bytes.decode('latin-1', errors='replace')
                    except Exception:
                        stderr_text = str(stderr_bytes)
            
            error_msg = f"Docker tshark failed with code {proc.returncode}."
            if stderr_text:
                # Show last few lines of error
                error_lines = [line for line in stderr_text.split('\n') if line.strip()][-10:]
                error_msg += f"\nLast error lines:\n" + "\n".join(error_lines)
            raise SystemExit(error_msg)

    print(f"[+] Docker tshark: output written to {out_csv}")


def parse_pcap(tshark_path: str, pcap_path: str, tls_keylog: str, out_csv: str, timeout: int = 300) -> None:
    """
    Public API used by main.py.

    Behavior:
      - If tshark exists locally -> use local tshark.
      - Else -> automatically fallback to Docker container 'tshark-only'.
    
    Args:
        timeout: Maximum time in seconds to wait for tshark to complete (default: 300)
    """

    pcap_path = str(pcap_path)
    tls_keylog = str(tls_keylog)
    out_csv = str(out_csv)

    if not Path(pcap_path).exists():
        raise FileNotFoundError(f"PCAP not found: {pcap_path}")
    if not Path(tls_keylog).exists():
        raise FileNotFoundError(f"TLS key log not found: {tls_keylog}")

    # Check if tshark exists locally
    print("[*] Checking for local tshark binary…")
    use_local = ensure_tshark_exists(tshark_path)
    
    # Count total packets before starting
    print("[*] Counting total packets in PCAP file...")
    packet_count = count_packets_in_pcap(tshark_path, pcap_path, use_docker=not use_local)
    if packet_count > 0:
        print(f"[+] Total packets in PCAP: {packet_count:,}")
    else:
        print("[!] Could not determine packet count (will proceed anyway)")
    
    if use_local:
        return _run_tshark_local(tshark_path, pcap_path, tls_keylog, out_csv, timeout)

    print("[!] Local tshark not found — switching to Docker mode.")
    return _run_tshark_docker(pcap_path, tls_keylog, out_csv, timeout)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--tshark", required=True)
    parser.add_argument("--pcap", required=True)
    parser.add_argument("--keylog", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    parse_pcap(args.tshark, args.pcap, args.keylog, args.out)
