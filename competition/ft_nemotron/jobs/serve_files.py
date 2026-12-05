"""Serve a directory over HTTP until told to stop: GET /<path> returns a file, GET /__finish ends the process.
A manifest.txt (path and size per file) is written first. Usage: serve_files.py <dir> <port> <max minutes>"""

import functools
import http.server
import os
import sys
import threading
import time

root, port, cap = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
with open(os.path.join(root, "manifest.txt"), "w") as out:
    for base, _, files in os.walk(root):
        for f in files:
            path = os.path.join(base, f)
            rel = os.path.relpath(path, root)
            if rel != "manifest.txt":
                out.write(f"{rel} {os.path.getsize(path)}\n")


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/__finish":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"finishing\n")
            threading.Thread(target=lambda: (time.sleep(2), os._exit(0))).start()
            return
        super().do_GET()


server = http.server.ThreadingHTTPServer(("0.0.0.0", port), functools.partial(Handler, directory=root))
threading.Thread(target=server.serve_forever, daemon=True).start()
print(f"serving {root} on {port} for at most {cap} min", flush=True)
time.sleep(cap * 60)
print("serve_files: time limit reached", flush=True)
os._exit(0)
