"""Post-hoc length control. First two test cases of each long-response type."""

import json
import sys
from benchmark import Engine, run

mode = sys.argv[1]
assert mode in ["base", "tuned"]
test = list(map(json.loads, open("test.jsonl")))
samples = []
for k in ["code", "sql", "analysis"]:
    samples.extend([r for r in test if r["kind"] == k][:2])
net = Engine()
if mode == "tuned":
    net.attach()
with open(mode + "_long.jsonl", "w") as f:
    run(net, samples, 600, f)
