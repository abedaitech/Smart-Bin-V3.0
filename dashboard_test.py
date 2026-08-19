import http.server
import socketserver
import json
import os
from urllib.parse import urlparse

PORT = 8080
DATA_FOLDER = "data"

# FAKE DATA GENERATOR FOR DASHBOARD
import random
fake_state = 0 # 0=IDLE, 1=OPENING, 2=WAITING, 3=CLOSING
state_names = ["IDLE", "OPENING", "WAITING", "CLOSING"]

class CustomHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        parsed_path = urlparse(self.path)
        
        # --- 1. FAKE DATA ENDPOINT ---
        if parsed_path.path == "/data":
            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.end_headers()
            
            # Randomly toggle fake states so you see the UI change
            global fake_state
            if random.random() < 0.02: fake_state = (fake_state + 1) % 4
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

        # --- 2. AUTO MODE / MANUAL MODE ---
        elif parsed_path.path.startswith("/mode"):
            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"success":true}')
            return

        # --- 3. OPEN / CLOSE ACTIONS ---
        elif parsed_path.path.startswith("/open") or parsed_path.path.startswith("/close"):
            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"success":true}')
            return

        # --- 4. SERVE STATIC FILES FROM DATA FOLDER ---
        else:
            # Redirect root to index.html
            if self.path == "/":
                self.path = "/index.html"
            
            # Prepend the data folder path
            self.path = DATA_FOLDER + self.path
            
            # Check if file exists and serve it
            if os.path.exists(self.path):
                return super().do_GET()
            else:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"File not found")

# START THE SERVER
with socketserver.TCPServer(("", PORT), CustomHandler) as httpd:
    print(f"\n🚀 DASHBOARD IS RUNNING!")
    print(f"   Open your web browser and go to: http://localhost:{PORT}")
    print(f"   Press CTRL + C in this terminal to stop the server.\n")
    httpd.serve_forever()