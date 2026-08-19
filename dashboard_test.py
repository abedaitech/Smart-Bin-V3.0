import http.server
import socketserver
import json
import os
from urllib.parse import urlparse
import random

PORT = 8080
DATA_FOLDER = "data"

fake_state = 0
state_names = ["IDLE", "OPENING", "WAITING", "CLOSING"]

class CustomHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        parsed_path = urlparse(self.path)
        
        if parsed_path.path == "/data":
            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.end_headers()
            
            global fake_state
            if random.random() < 0.03: fake_state = (fake_state + 1) % 4
            fake_person = random.choice([True, False])
            fake_is_open = fake_state == 1 or fake_state == 2
            
            response = {
                "fill": random.randint(10, 95),
                "isOpen": fake_is_open,
                "personDetected": fake_person,
                "state": state_names[fake_state]
            }
            self.wfile.write(json.dumps(response).encode())
            return

        elif parsed_path.path.startswith("/mode") or parsed_path.path.startswith("/open") or parsed_path.path.startswith("/close"):
            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"success":true}')
            return

        else:
            if self.path == "/":
                self.path = "/index.html"
            self.path = DATA_FOLDER + self.path
            if os.path.exists(self.path):
                return super().do_GET()
            else:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"File not found")

print(f"\n🚀 DASHBOARD RUNNING! Open http://localhost:{PORT}")
httpd = socketserver.TCPServer(("", PORT), CustomHandler)
httpd.serve_forever()
