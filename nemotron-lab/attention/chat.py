import argparse

from calculator import calculate, flexible
from data import tool
from engine import Engine

p = argparse.ArgumentParser()
p.add_argument("question", nargs="?")
p.add_argument("--lora", action="store_true")
p.add_argument("--calc", action="store_true")
p.add_argument("--limit", type=int, default=256)
p.add_argument(
    "--flex",
    action="store_true",
    help="Also accept bare arithmetic or an integer in calculator mode.",
)
args = p.parse_args()
if args.flex:
    args.calc = True
net = Engine()
if args.lora:
    net.attach()
history = []
while True:
    try:
        q = args.question or input("You> ")
    except (KeyboardInterrupt, EOFError):
        break
    if q == "/quit":
        break
    if q == "/reset":
        history = []
        continue
    history.append(("user", q + (" " + tool if args.calc else "")))
    ids = list(net.gen(history, limit=args.limit))
    out = net.text(ids)
    print(out)
    if args.calc:
        value = (
            (flexible if args.flex else calculate)(out)
            if len(ids) < args.limit
            else None
        )
        print("Calculator result", value if value is not None else "unavailable")
        if value is not None:
            out += " = " + str(value)
    history.append(("model", out))
    if args.question:
        break
