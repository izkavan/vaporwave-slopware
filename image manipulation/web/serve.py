"""Zero-dependency local static HTTP server for testing the Vaporwave PWA on desktop and mobile."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket

WEB_DIR = Path(__file__).resolve().parent


class VaporStaticHandler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".webmanifest": "application/manifest+json",
        ".mjs": "application/javascript",
        ".js": "application/javascript",
        ".svg": "image/svg+xml",
        ".py": "text/plain; charset=utf-8",
        ".json": "application/json",
    }

    def end_headers(self):
        # Allow SharedArrayBuffer / WASM tooling if served over localhost/HTTPS
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main():
    parser = argparse.ArgumentParser(description="Serve the static Vaporwave Web App locally.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0 for LAN/phone access)")
    parser.add_argument("--port", type=int, default=8080, help="Port number (default: 8080)")
    args = parser.parse_args()

    handler = partial(VaporStaticHandler, directory=str(WEB_DIR))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    lan_ip = _detect_lan_ip()

    print("Vaporwave Static Web App (100% client-side WASM/WebGL2)")
    print(f"  Desktop : http://localhost:{args.port}/")
    print(f"  Phone   : http://{lan_ip}:{args.port}/  (same Wi-Fi)")
    print("  Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
