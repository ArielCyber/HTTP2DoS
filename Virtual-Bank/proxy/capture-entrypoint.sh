#!/bin/sh
set -e

# Start tcpdump in background (rotate hourly, keep 48 files)
mkdir -p "$CAP_DIR"
# Ensure key log file exists and writable
touch "$SSLKEYLOGFILE" && chmod 666 "$SSLKEYLOGFILE"

# Generate self-signed certificate if not present
# allow custom CN
CERT_CN=${SERVER_CN:-localhost}

if [ ! -f /etc/nginx/ssl/server.crt ]; then
  mkdir -p /etc/nginx/ssl
  openssl req -x509 -nodes -days 3650 -newkey rsa:2048 \
      -subj "/CN=${CERT_CN}" \
      -keyout /etc/nginx/ssl/server.key \
      -out /etc/nginx/ssl/server.crt
fi

#tcpdump -i any -w "$CAP_DIR/traffic_%Y-%m-%dT%H:%M:%S.pcap" -G 3600 -W 48 port 443 &
#
## Background process to convert latest pcap to CSV every hour using tshark
#(
#  while true; do
#    sleep 60
#    LATEST=$(ls -t $CAP_DIR/traffic_*.pcap 2>/dev/null | head -n 1)
#    if [ -n "$LATEST" ]; then
#      CSV="${LATEST%.pcap}.csv"
#      TMP_PCAP="$CAP_DIR/tmp_processing.pcap"
#      cp "$LATEST" "$TMP_PCAP" 2>/dev/null || true
#      if [ ! -f "$CSV" ]; then
#        echo "frame_number,timestamp,source,destination,tcp_stream,tcp_seq,tcp_ack,protocol,frame_type_number,stream_id,flags,info,headers,data,enable_push,max_concurrent_streams,initial_window_size,max_frame_size" > "$CSV"
#      fi
#      tshark -r "$TMP_PCAP" \
#        -o tls.keylog_file:$SSLKEYLOGFILE \
#        -T fields -E header=n -E separator=, \
#        -e frame.number \
#        -e frame.time \
#        -e ip.src \
#        -e ip.dst \
#        -e tcp.stream \
#        -e tcp.seq \
#        -e tcp.ack \
#        -e _ws.col.Protocol \
#        -e http2.type \
#        -e http2.streamid \
#        -e http2.flags \
#        -e _ws.col.Info \
#        -e http2.header \
#        -e http2.data.data \
#        -e http2.settings.enable_push \
#        -e http2.settings.max_concurrent_streams \
#        -e http2.settings.initial_window_size \
#        -e http2.settings.max_frame_size \
#        >> "$CSV" 2>/dev/null || true
#    fi
#    rm -f "$TMP_PCAP"
#  done
#) &

# Run nginx in foreground with LD_PRELOAD for TLS key logging
# libsslkeylog.so hooks into OpenSSL and logs keys when SSLKEYLOGFILE is set
if [ -f /usr/local/lib/libsslkeylog.so ]; then
    echo "Using libsslkeylog.so for TLS key logging to $SSLKEYLOGFILE"
    export LD_PRELOAD=/usr/local/lib/libsslkeylog.so
else
    echo "Warning: libsslkeylog.so not found, TLS key logging may not work"
fi
exec nginx -g "daemon off;" 