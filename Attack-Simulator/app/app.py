from http.server import BaseHTTPRequestHandler, HTTPServer
import time

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/data":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"data ok")
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/api/upload":
            length = int(self.headers.get("Content-Length", 0))
            self.rfile.read(length)   # BLOCKS until body arrives
            time.sleep(0.1)           # simulate processing
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"upload ok")
        else:
            self.send_response(404)
            self.end_headers()

HTTPServer(("0.0.0.0", 9000), Handler).serve_forever()
