import json
import os
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from make_gif import make_gif
from policies import load_tuned_heuristic
from viewer import Handler, episode_payload


@pytest.fixture(scope="module")
def base_url():
    port = int(os.environ.get("LANDER_TEST_PORT", "0"))  # 0 lets the OS choose
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_page_and_episode_api(base_url):
    with urlopen(base_url + "/", timeout=10) as response:
        assert "policy viewer" in response.read().decode("utf-8")
    for policy in ("ppo", "heuristic_tuned", "heuristic_hand", "random"):
        with urlopen(f"{base_url}/api/episode?policy={policy}&seed=3", timeout=20) as response:
            episode = json.load(response)
        assert episode["policy"] == policy and len(episode["frames"]) == episode["steps"] + 1


@pytest.mark.parametrize("path,status", [
    ("/api/episode?policy=nope", 400), ("/api/episode?seed=-1", 400),
    ("/api/episode?seed=abc", 400), ("/api/episode?seed=99999999999", 400),
    ("/../policies.py", 404),
])
def test_bad_requests(base_url, path, status):
    with pytest.raises(HTTPError) as error:
        urlopen(base_url + path, timeout=10)
    assert error.value.code == status


def test_default_payload_and_gif(tmp_path):
    assert episode_payload("")["policy"] == "ppo"
    out = tmp_path / "demo.gif"
    assert make_gif([("heuristic", load_tuned_heuristic())], [1], out) > 1
    assert out.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
