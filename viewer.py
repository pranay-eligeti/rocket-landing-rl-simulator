"""Local web viewer: replay any policy on any scenario seed (standard library server)."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from policies import HeuristicPolicy, NumpyPolicy, RandomPolicy, load_tuned_heuristic
from rocket_env import PAD_HALF_WIDTH, LanderEnv
from rollout import EVAL_SEED0, run_episode

PAGE = Path(__file__).resolve().parent / "viewer.html"
POLICIES = {"ppo": NumpyPolicy.load, "heuristic_tuned": load_tuned_heuristic,
            "heuristic_hand": HeuristicPolicy, "random": RandomPolicy}
MAX_SEED = 2**31 - 1


def episode_payload(query):
    """Validate the query string and simulate one episode."""
    params = parse_qs(query)
    name = params.get("policy", ["ppo"])[0]
    if name not in POLICIES:
        raise ValueError(f"policy must be one of {', '.join(POLICIES)}")
    raw = params.get("seed", [str(EVAL_SEED0)])[0]
    if not raw.isascii() or not raw.isdigit() or len(raw) > 10 or int(raw) > MAX_SEED:
        raise ValueError(f"seed must be an integer from 0 to {MAX_SEED}")
    episode = run_episode(LanderEnv(), POLICIES[name](), int(raw), record=True)
    episode.update(policy=name, pad_half_width=PAD_HALF_WIDTH)
    return episode


class Handler(BaseHTTPRequestHandler):
    def send(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, payload):
        self.send(status, "application/json", json.dumps(payload).encode("utf-8"))

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/":
            self.send(200, "text/html; charset=utf-8", PAGE.read_bytes())
        elif url.path == "/api/episode":
            try:
                self.send_json(200, episode_payload(url.query))
            except ValueError as error:
                self.send_json(400, {"error": str(error)})
        else:
            self.send_json(404, {"error": "not found"})

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8700)
    args = p.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Viewer at http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
