import re
import pytest
from utils import *

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server(tmp_path):
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 4
    server.n_ctx = 1024
    server.n_predict = 8
    server.temperature = 0.0
    server.kv_unified = False  # one KV stream per slot
    server.debug = True
    server.log_path = str(tmp_path / "server.log")
    yield


def decode_ubatch_seq_sets(path):
    # ubatch_print lines (LLAMA_BATCH_DEBUG=1): the seq sets of the ubatches after the last prompt ubatch
    # (more than one token per sequence), i.e. the decode steps of the request; this skips the start-up warmup
    ubatches = []
    reading_split = False
    n_seq_tokens = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "added ubatch to split" in line or "input batch info" in line:
                reading_split = "added ubatch to split" in line
                n_seq_tokens = None
                continue
            if not reading_split:
                continue
            m = re.search(r"n_seq_tokens\s+= (\d+)", line)
            if m:
                n_seq_tokens = int(m.group(1))
                continue
            m = re.search(r"seq_id_unq\s+= \[ ([0-9 ]*)\]", line)
            if m and n_seq_tokens is not None:
                reading_split = False
                ubatches.append((n_seq_tokens, tuple(int(x) for x in m.group(1).split())))
    last_prompt = max(i for i, (n, _) in enumerate(ubatches) if n is not None and n > 1)
    return [s for _, s in ubatches[last_prompt + 1:]]


# a parent that is not in the lowest slot must still decode with its children in one ubatch per step:
# split streams only group consecutive rising seq ids
def test_n_cmpl_parent_not_in_lowest_slot(monkeypatch):
    global server
    monkeypatch.setenv("LLAMA_BATCH_DEBUG", "1")
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little girl",
        "n_cmpl": 4,
        "id_slot": 1,
        "ignore_eos": True,
        "cache_prompt": False,
    })
    assert res.status_code == 200
    assert len(res.body) == 4
    slots = {r["index"]: r["id_slot"] for r in res.body}
    assert slots[0] == 1
    assert sorted(slots.values()) == [0, 1, 2, 3]
    sets = decode_ubatch_seq_sets(server.log_path)
    assert len(sets) > 0
    for s in sets:
        assert s == (0, 1, 2, 3), f"decode ubatch {s} does not hold all four sequences"
