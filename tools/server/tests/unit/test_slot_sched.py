import pytest
from utils import *

server = ServerPreset.tinygemma3()

# the system prompt is a message of its own, so that two chats can share it
CHAT_TEMPLATE = (
    "{% for m in messages %}<start_of_turn>{{ m.role }}\n{{ m.content }}<end_of_turn>\n{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>assistant\n{% endif %}"
)


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinygemma3()
    server.jinja = True
    server.chat_template = CHAT_TEMPLATE
    server.n_ctx = 4096
    server.n_batch = 256
    server.n_slots = 2
    server.n_predict = 8
    server.temperature = 0.0
    server.cache_ram = 100


# more than half of a request, so that the chats look similar
SYSTEM = "You are a helpful assistant. " + "The little dog likes to play with the big red ball. " * 12

# the template adds a few tokens for the next assistant message, these are not part of the next prompt
N_SLACK = 8


# a chat is its list of user messages, the replies are fixed
def _chat(*user, system=SYSTEM):
    messages = [{"role": "system", "content": system}]
    for i, content in enumerate(user):
        if i > 0:
            messages.append({"role": "assistant", "content": "The dog is happy."})
        messages.append({"role": "user", "content": content})
    return messages


def _complete(messages):
    res = server.make_request("POST", "/v1/chat/completions", data={
        "messages": messages,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    timings = res.body["timings"]
    return timings["cache_n"], timings["cache_n"] + timings["prompt_n"], res.body["choices"][0]["message"]["content"]


A = ["Tell me about the sun and the moon.", "Why is the sky blue?", "Where does the river go?"]
B = ["What did the cat eat today?", "Who lives in the old house?", "When will the rain stop?"]


# two chats with the same system prompt take turns: each one continues from its own previous turn
@pytest.mark.parametrize("n_slots, kv_unified", [(1, False), (2, False), (4, False), (2, True)])
def test_alternating_chats_keep_their_state(n_slots: int, kv_unified: bool):
    server.n_slots = n_slots
    server.n_ctx = 4096 * (1 if kv_unified else n_slots)
    server.kv_unified = kv_unified
    server.start()

    _, n_a, _ = _complete(_chat(*A[:1]))

    # the first request of the second chat still starts from the shared system prompt
    cache_n, n_b, _ = _complete(_chat(*B[:1]))
    assert cache_n > n_b // 2

    for i in range(2, len(A) + 1):
        cache_n, n, _ = _complete(_chat(*A[:i]))
        assert cache_n >= n_a - N_SLACK
        n_a = n

        cache_n, n, _ = _complete(_chat(*B[:i]))
        assert cache_n >= n_b - N_SLACK
        n_b = n


# the output does not depend on which chat the shared part came from
def test_alternating_chats_output():
    server.start()
    seq = [_chat(*A[:1]), _chat(*B[:1]), _chat(*A[:2]), _chat(*B[:2])]
    shared = [_complete(m)[2] for m in seq]
    server.stop()

    alone = []
    for m in seq:
        server.start()
        alone.append(_complete(m)[2])
        server.stop()

    assert shared == alone


# a cached chat is copied, not moved, when another chat starts from it
def test_cached_chat_survives_a_copy():
    server.n_slots = 1
    server.start()

    _, n_a, _ = _complete(_chat(*A[:1]))
    _complete(_chat("Hello", system="Sing a song. " * 30))  # A goes to the cache

    cache_n, n_b, _ = _complete(_chat(*B[:1]))
    assert cache_n > n_b // 2

    cache_n, _, _ = _complete(_chat(*A[:2]))
    assert cache_n >= n_a - N_SLACK


# nowhere to keep the first chat: the second one continues in its slot
def test_similar_chat_continues_in_place_without_cache():
    server.cache_ram = 0
    server.start()

    _, n_a, _ = _complete(_chat(*A[:1]))

    cache_n, n_b, _ = _complete(_chat(*B[:1]))
    assert cache_n > n_b // 2

    cache_n, _, _ = _complete(_chat(*A[:2]))
    assert n_a // 2 < cache_n < n_a - N_SLACK
