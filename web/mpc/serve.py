"""Serve the MPC Lab and generate EV2Gym episodes on demand over loopback."""

import argparse
import json
from functools import lru_cache
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from web.mpc.export_traces import episode


SCENARIOS = {
    "workplace_10": ("Workplace", "workplace_10", False),
    "public_10": ("Public charging", "public_10", False),
    "price-spike": ("V2G price-spike demo", "workplace_10", True),
}
MAX_SEED = 2**32 - 1


@lru_cache(maxsize=16)
def episode_json(scenario, seed):
    name, config, stress = SCENARIOS[scenario]
    return json.dumps(
        episode(name, config, seed=seed, stress=stress), allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


class LabHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=Path(__file__).resolve().parent, **kwargs)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path != "/api/episode":
            return super().do_GET()

        query = parse_qs(url.query, keep_blank_values=True)
        scenario, = query.get("scenario", [""])[:1]
        raw_seed, = query.get("seed", [""])[:1]
        digits = raw_seed.lstrip("0") or "0"
        if (
            not raw_seed.isascii() or not raw_seed.isdecimal() or len(digits) > 10
            or int(digits) > MAX_SEED
        ):
            return self.write_json(400, b'{"error":"Enter a whole-number seed from 0 to 4,294,967,295."}')
        if scenario not in SCENARIOS:
            return self.write_json(400, b'{"error":"Select a valid scenario."}')

        try:
            data = episode_json(scenario, int(digits))
        except Exception as exc:
            self.log_error("Episode generation failed for %s seed %s: %s", scenario, digits, exc)
            return self.write_json(500, b'{"error":"EV2Gym could not generate this episode. See the server log."}')
        return self.write_json(200, data)

    def write_json(self, status, data):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    # EV2Gym seeds NumPy and Python's global random generators on reset.
    # Handle one request at a time to keep simulation runs reproducible.
    with HTTPServer(("127.0.0.1", args.port), LabHandler) as server:
        print(f"FlexPark MPC Lab: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
