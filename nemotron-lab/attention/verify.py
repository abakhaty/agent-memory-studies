"""Smoke test native LoRA loading, detachment, and independent packed decoding."""

from benchmark import generate
from engine import Engine, np

net = Engine()
messages = [["user", "Return only the integer. What is 6 times 17?"]]


def logits():
    net.lib.reset()
    ids = net.prompt(messages)
    return net.decode(ids, 0, len(ids) - 1)[1][0]


base = logits()
net.attach()
active = logits()
net.attach(0)
restored = logits()
delta = float(np.max(np.abs(active - base)))
error = float(np.max(np.abs(restored - base)))
print("Max absolute logit change", delta, "after detachment", error)
assert delta > 0.001 and error < 0.001
for scale in [0, 1]:
    net.attach(scale)
    single = net.text(list(net.gen(messages, limit=8)))
    pair = generate(net, [messages, [["user", "A different context."]]], 8)
    print(scale, repr(single), repr(pair[0]["answer"]))
    assert single == pair[0]["answer"]
