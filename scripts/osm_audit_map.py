#!/usr/bin/env python
"""Open the OSM audit map in the browser through a small local web server.

    python scripts/osm_audit_map.py           # Ctrl+C to stop
    python scripts/osm_audit_map.py --demo

OpenStreetMap's tile server refuses requests without a Referer, which a page opened from
disk (file://) never sends: served from http://localhost the map tiles load normally.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--dir", type=Path, help="folder with osm_audit_map.html")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    d = a.dir or PROC / ("osm_audit_demo" if a.demo else "osm_audit")
    if not (d / "osm_audit_map.html").exists():
        sys.exit(f"missing {d / 'osm_audit_map.html'}; run scripts/osm_audit_sample.py first")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(d))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler)
    url = f"http://localhost:{a.port}/osm_audit_map.html"
    print(f"map at {url}  (leave this window open, Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
