import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1] / "tools/mujoco/airport_mvp"
sys.path.insert(0, str(ROOT))
import passenger_audit as audit  # noqa: E402

SEEN = {"who": "adult", "bags": ["backpack"], "top_tone": "dark"}


def labelled(videos=3, people=20):
    return [
        {"id": f"{v:02d}-0m00/{i:03d}", "clip": f"{v:02d}-0m00", "who": "adult"}
        | {"bags": ["trolley"], "same_as": f"{v:02d}-0m00/000" if i == 1 else None}
        for v in range(videos)
        for i in range(people)
    ]


def test_the_sample_is_even_repeatable_and_hides_the_labels():
    picked = audit.sample(labelled(), 8)
    assert len(picked) == len({p["id"] for p in picked}) == 24
    assert picked == audit.sample(labelled(), 8)
    assert all(set(p) == {"id", "clip"} for p in picked)
    assert not any(p["id"].endswith("/001") for p in picked)


@pytest.mark.parametrize(
    "said",
    [
        {"who": "staff"},
        SEEN | {"bottom": "shorts"},
        SEEN | {"bottom": "trousers", "fit": "wide"},
        SEEN | {"bags": [], "bottom": None},
        SEEN | {"bags": None, "bottom": "skirt"},
    ],
)
def test_answers_come_back_in_the_labellers_words(said):
    assert audit.accept(said) == said


@pytest.mark.parametrize(
    "said",
    [
        {},
        {"who": "adult"},
        SEEN | {"bottom": "trousers"},
        SEEN | {"bottom": "kilt"},
        SEEN | {"bags": "backpack", "bottom": "shorts"},
    ],
)
def test_half_an_answer_is_refused(said):
    assert audit.accept(said) is None


def test_an_answer_is_on_disk_at_once_and_survives_a_restart(tmp_path):
    people = [{"id": "01-0m00/003", "clip": "01-0m00"}]
    (tmp_path / "01-0m00").mkdir()
    (tmp_path / "01-0m00/003.jpg").write_bytes(b"strip")
    log = tmp_path / "audit.jsonl"

    def ask(server, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        url = f"http://127.0.0.1:{server.server_port}/{path}"
        with urllib.request.urlopen(urllib.request.Request(url, data)) as reply:
            return reply.read()

    for _ in range(2):
        server = audit.serve(people, tmp_path, log, 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        assert ask(server, "strip/0") == b"strip"
        with pytest.raises(urllib.error.HTTPError):
            ask(server, "strip/../audit.jsonl")
        with pytest.raises(urllib.error.HTTPError):
            ask(server, "answer", {"at": 0, "said": {"who": "robot"}})
        ask(server, "answer", {"at": 0, "said": SEEN | {"bottom": "shorts"}})
        assert b'"shorts"' in ask(server, "")
        server.shutdown()
        server.server_close()
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert rows == [people[0] | SEEN | {"bottom": "shorts"}]
