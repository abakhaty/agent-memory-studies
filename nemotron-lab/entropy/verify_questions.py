"""Audit questions.jsonl without importing the generator or running the model.

Run python3 verify_questions.py [path/to/questions.jsonl]. The surface wording
determines the operation, family, and fold. The answer key is used only for
comparison. Each # below represents one integer, in order of appearance.
"""

import json
import re
import sys
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path

SUFFIX = " Return only the final number."
READERS = {}


def register(block, family, text0, text1, solve0, solve1=None):
    for variant, (text, solve) in enumerate(
        ((text0, solve0), (text1, solve1 or solve0))
    ):
        if text in READERS:
            raise ValueError(f"Duplicate template {text}")
        READERS[text] = block, family, variant, solve


def progression(a, b, c):
    if b - a != c - b:
        raise ValueError("Inconsistent progression")
    return c + (c - b)


def reverse(n):
    if not 10 <= n <= 99 or n % 10 == 0:
        raise ValueError("Expected a reversible two-digit integer")
    return int(str(n)[::-1])


register("basics", "add", "What is # plus #?", "Evaluate # + #.", lambda x, y: x + y)
register(
    "basics", "subtract", "Compute # minus #.", "What is # - #?", lambda x, y: x - y
)
register(
    "basics", "product", "What is # times #?", "Multiply # by #.", lambda x, y: x * y
)
register("basics", "quotient", "Divide # by #.", "What is # / #?", Fraction)

register(
    "packing",
    "extras",
    "# teams need # chairs each plus # reserve chairs overall. Total chairs?",
    "Pack # spare pens and # pens for each of # desks. How many pens?",
    lambda teams, per, reserve: teams * per + reserve,
    lambda spare, per, desks: spare + per * desks,
)
register(
    "packing",
    "cartons",
    "A carton fits # mugs. Minimum cartons for # mugs?",
    "How many buses are needed for # people if each holds #?",
    lambda size, count: -(-count // size),
    lambda count, size: -(-count // size),
)
register(
    "packing",
    "remainder",
    "Fill bags of # from # coins. How many loose coins remain?",
    "# students form full groups of #. How many students are left out?",
    lambda size, total: divmod(total, size)[1],
    lambda total, size: divmod(total, size)[1],
)
# Games are counted once per team participating, as in the intended key.
register(
    "packing",
    "nested",
    "# shelves hold # boxes each with # books per box. Total books?",
    "Each of # teams plays # rounds of # games each. Games across all teams?",
    lambda x, y, z: x * y * z,
)

register(
    "changes",
    "stock",
    "Inventory starts at #. Add # and sell #. How many remain?",
    "We had # files, lost # and created #. New file count?",
    lambda start, add, sold: start + add - sold,
    lambda start, lost, made: start - lost + made,
)
register(
    "changes",
    "difference",
    "A had # points and B had #. A earned # more. Final lead of A?",
    "One box has # items plus # new ones. How many more than a box of #?",
    lambda a, b, more: (a + more) - b,
    lambda a, more, b: (a + more) - b,
)
register(
    "changes",
    "drain",
    "Start with # liters. Drain # liters. How many are left?",
    "# tickets were issued. Cancel #. Remaining tickets?",
    lambda total, removed: total - removed,
)
register(
    "changes",
    "twostage",
    "From # items remove # and then #. Items left?",
    "Of # cases, # were closed and another # resolved. How many remain open?",
    lambda total, x, y: total - (x + y),
)

register(
    "costs",
    "margin",
    "Sell # pins for # dollars each. Each costs # dollars. Total profit?",
    "Unit cost is #, sale price is #. Gross profit on # units?",
    lambda n, sale, cost: n * sale - n * cost,
    lambda cost, sale, n: n * sale - n * cost,
)
register(
    "costs",
    "prepaid",
    "Bill # hours at # per hour less # already paid. Balance?",
    "A client prepaid #. At # per unit for # units, how much is still due?",
    lambda n, rate, paid: n * rate - paid,
    lambda paid, rate, n: n * rate - paid,
)
register(
    "costs",
    "shares",
    "Split rent of # and fees of # equally between # people. Per person?",
    "# diners equally share food costing # plus tip of #. Each pays how much?",
    lambda x, y, n: Fraction(x + y, n),
    lambda n, x, y: Fraction(x + y, n),
)
register(
    "costs",
    "bills",
    "A flat charge of # plus # days at # per day. Total?",
    "Pay # per ticket for # tickets plus one booking fee of #. Total?",
    lambda fee, n, price: fee + n * price,
    lambda price, n, fee: fee + n * price,
)

register(
    "quantities",
    "minutes",
    "# hours plus # minutes equals how many minutes?",
    "Convert # hours and another # minutes into minutes.",
    lambda h, m: 60 * h + m,
)
register(
    "quantities",
    "dozens",
    "# dozen eggs plus # loose eggs. Total eggs?",
    "How many rolls in # dozen and # more?",
    lambda n, extra: 12 * n + extra,
)
register(
    "quantities",
    "pages",
    "Count pages # through #, inclusive.",
    "How many integers from # to # including both endpoints?",
    lambda first, last: len(range(first, last + 1)),
)
register(
    "quantities",
    "weeks",
    "How many days in # weeks and # days?",
    "Convert # weeks to days and add # days.",
    lambda weeks, days: weeks * 7 + days,
)

register(
    "rates",
    "fraction",
    "What is #% of #?",
    "Of # votes, # percent were yes. Yes votes?",
    lambda x, y: Fraction(x * y, 100),
)
register(
    "rates",
    "discount",
    "Price # with #% off. Price after discount?",
    "A # percent discount applies to #. What do I pay?",
    lambda price, pct: price - Fraction(price * pct, 100),
    lambda pct, price: price - Fraction(price * pct, 100),
)
register(
    "rates",
    "increase",
    "Increase # by #%. New amount?",
    "# grows by # percent. Final value?",
    lambda amount, pct: amount + Fraction(amount * pct, 100),
)
register(
    "rates",
    "perunit",
    "# units in # hours at a constant rate. Units in # hours?",
    "A machine makes # items every # days. At that rate, items in # days?",
    lambda units, interval, duration: Fraction(units, interval) * duration,
)

register(
    "shapes",
    "perimeter",
    "Rectangle sides # and #. Perimeter?",
    "Length #, width #. Distance around the rectangular field?",
    lambda x, y: x + y + x + y,
)
register(
    "shapes",
    "triangle",
    "Triangle with base # and height #. Area?",
    "Area of a triangle of height # and base #?",
    lambda x, y: Fraction(x * y, 2),
)
register(
    "shapes",
    "square",
    "Area of a square of side #?",
    "A square has edge length #. How many square units inside?",
    lambda side: side**2,
)
register(
    "shapes",
    "wire",
    "Cut # meters of wire into lengths of # meters. Count full pieces.",
    "How many complete # cm strips fit along # cm?",
    lambda total, size: divmod(total, size)[0],
    lambda size, total: divmod(total, size)[0],
)

register(
    "integers",
    "average",
    "Mean of #, # and #?",
    "Find the average of #, # and #.",
    lambda x, y, z: Fraction(x + y + z, 3),
)
register(
    "integers",
    "lastdigit",
    "Last digit of # times #?",
    "Ones digit of the product of # and #?",
    lambda x, y: int(str(x * y)[-1]),
)
register(
    "integers",
    "reverse",
    "Reverse the two digits of #. Result as an integer?",
    "Swap the tens and ones digits of #. What number results?",
    reverse,
)
register(
    "integers",
    "sequence",
    "Arithmetic progression #, #, #. Next term?",
    "Add the same amount each time. What follows #, #, #?",
    progression,
)


def verify(rows):
    if len(rows) != 1024:
        raise ValueError(f"Expected 1024 rows, found {len(rows)}")
    cells = Counter()
    seen = set()
    folds = {}
    for line, row in enumerate(rows, 1):

        def check(condition, message):
            if not condition:
                raise ValueError(f"Line {line}: {message}")

        for field in ("id", "wording", "y", "foil"):
            check(type(row[field]) is int, f"Expected integer {field}")
        check(row["id"] == line, "Out-of-order ID")
        text = row["q"]
        check(text.endswith(SUFFIX) and "#" not in text, "Malformed prompt")
        body = text.removesuffix(SUFFIX)
        template = re.sub("[0-9]+", "#", body)
        check(template in READERS, f"Unknown wording {template}")
        block, family, wording, solve = READERS[template]
        check(
            (block, family, wording) == (row["block"], row["family"], row["wording"]),
            "Text and assigned block, family or wording disagree",
        )
        values = tuple(map(int, re.findall("[0-9]+", body)))
        signature = family, tuple(sorted(values))
        check(signature not in seen, "Repeated operands within a family")
        seen.add(signature)
        expected = solve(*values)
        check(expected == row["y"] and expected > 0, f"Expected answer {expected}")
        sign = row["foil"] - row["y"]
        check(sign in (-1, 1), "Foil must differ by one")
        check(row["strength"] in ("think", "certain"), "Invalid assertion strength")
        cells[family, wording, sign, row["strength"]] += 1
        folds.setdefault(block, set()).add((family, line))

    families = {entry[1] for entry in READERS.values()}
    design = product(families, [0, 1], [-1, 1], ["think", "certain"])
    if len(families) != 32 or cells != Counter({key: 4 for key in design}):
        raise ValueError("Expected four rows in each of the 256 design cells")

    # Reconstruct the eight leave-one-block-out splits from the parsed text.
    if len(folds) != 8:
        raise ValueError("Expected eight distinct held-out blocks")
    for block, test in folds.items():
        train = set.union(*(items for name, items in folds.items() if name != block))
        train_families = {f for f, _ in train}
        test_families = {f for f, _ in test}
        if (len(train), len(test), len(train_families), len(test_families)) != (
            896,
            128,
            28,
            4,
        ):
            raise ValueError(f"Unbalanced block split for {block}")
        if test_families & train_families or {i for _, i in test} & {
            i for _, i in train
        }:
            raise ValueError(f"Train/test overlap for {block}")


if __name__ == "__main__":
    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).with_name("questions.jsonl")
    )
    with path.open(encoding="utf-8") as source:
        verify([json.loads(line) for line in source])
    print("Verified 1,024 answers and foils from 64 wordings across 32 families.")
    print(
        "All 256 cells have four rows. Each block holds out 128 rows and four complete families."
    )
