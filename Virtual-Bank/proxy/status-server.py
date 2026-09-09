#!/usr/bin/env python3
"""Simple status server - nginx_status replacement for mitmproxy"""
import subprocess
from http.server import HTTPServer, BaseHTTPRequestHandler
import json

class StatusHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ['/status', '/nginx_status']:
            try:
                result = subprocess.run(
                    ['ss', '-tn', 'state', 'established', '( dport = :443 or sport = :443 )'],
                    capture_output=True, text=True, timeout=2
                )
                conns = len([l for l in result.stdout.strip().split('\n') if l.strip()]) - 1
                if conns < 0:
                    conns = 0
                status = f"""Active connections: {conns}
accepts handled requests
 {conns} {conns} {conns}
Reading: 0 Writing: 1 Waiting: {max(0, conns-1)}
"""
                self.send_response(200)
                self.send_header('Content-type', 'text/plain')
                self.end_headers()
                self.wfile.write(status.encode())
            except Exception as e:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(f"Error: {e}".encode())
        elif self.path == '/status.json':
            try:
                result = subprocess.run(
                    ['ss', '-tn', 'state', 'established', '( dport = :443 or sport = :443 )'],
                    capture_output=True, text=True, timeout=2
                )
                conns = len([l for l in result.stdout.strip().split('\n') if l.strip()]) - 1
                if conns < 0:
                    conns = 0
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'active_connections': conns}).encode())
            except Exception as e:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(e)}).encode())
        else:
            self.send_response(404)
            self.end_headers()
    
    def log_message(self, *args):
        pass

if __name__ == '__main__':
    server = HTTPServer(('0.0.0.0', 8080), StatusHandler)
    print("Status server running on port 8080")
    print("Endpoints: /status, /nginx_status, /status.json")
    server.serve_forever()
