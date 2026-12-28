"""Synthetic numerical questions. Different parameters per wording and no repeated question."""

import random, itertools, json, re
from pathlib import Path

SEED = 271828
blocks = [
    "basics",
    "packing",
    "changes",
    "costs",
    "quantities",
    "rates",
    "shapes",
    "integers",
]


def problem(f, r, w):
    a, b, c, d = r.randint(23, 98), r.randint(3, 13), r.randint(2, 9), r.randint(11, 21)
    p = r.choice([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 75, 80, 90])
    t = 20 * a
    r.randint(3, 17)  # Retain the original seeded draw schedule.
    name, ans, one, two = [
        ("add", a + b, f"What is {a} plus {b}?", f"Evaluate {a} + {b}."),
        ("subtract", a - d, f"Compute {a} minus {d}.", f"What is {a} - {d}?"),
        ("product", a * b, f"What is {a} times {b}?", f"Multiply {a} by {b}."),
        ("quotient", a, f"Divide {a*b} by {b}.", f"What is {a*b} / {b}?"),
        (
            "extras",
            a * b + c,
            f"{a} teams need {b} chairs each plus {c} reserve chairs overall. Total chairs?",
            f"Pack {c} spare pens and {b} pens for each of {a} desks. How many pens?",
        ),
        (
            "cartons",
            (a + b - 1) // b,
            f"A carton fits {b} mugs. Minimum cartons for {a} mugs?",
            f"How many buses are needed for {a} people if each holds {b}?",
        ),
        (
            "remainder",
            a % b,
            f"Fill bags of {b} from {a} coins. How many loose coins remain?",
            f"{a} students form full groups of {b}. How many students are left out?",
        ),
        (
            "nested",
            a * b * c,
            f"{a} shelves hold {b} boxes each with {c} books per box. Total books?",
            f"Each of {b} teams plays {a} rounds of {c} games each. Games across all teams?",
        ),
        (
            "stock",
            a + b - c,
            f"Inventory starts at {a}. Add {b} and sell {c}. How many remain?",
            f"We had {a} files, lost {c} and created {b}. New file count?",
        ),
        (
            "difference",
            a - d + b,
            f"A had {a} points and B had {d}. A earned {b} more. Final lead of A?",
            f"One box has {a} items plus {b} new ones. How many more than a box of {d}?",
        ),
        (
            "drain",
            a * b - c,
            f"Start with {a*b} liters. Drain {c} liters. How many are left?",
            f"{a*b} tickets were issued. Cancel {c}. Remaining tickets?",
        ),
        (
            "twostage",
            a - b - c,
            f"From {a} items remove {b} and then {c}. Items left?",
            f"Of {a} cases, {c} were closed and another {b} resolved. How many remain open?",
        ),
        (
            "margin",
            a * (d - c),
            f"Sell {a} pins for {d} dollars each. Each costs {c} dollars. Total profit?",
            f"Unit cost is {c}, sale price is {d}. Gross profit on {a} units?",
        ),
        (
            "prepaid",
            a * b * 10 - d,
            f"Bill {a} hours at {b*10} per hour less {d} already paid. Balance?",
            f"A client prepaid {d}. At {b*10} per unit for {a} units, how much is still due?",
        ),
        (
            "shares",
            a + d,
            f"Split rent of {a*c} and fees of {d*c} equally between {c} people. Per person?",
            f"{c} diners equally share food costing {a*c} plus tip of {d*c}. Each pays how much?",
        ),
        (
            "bills",
            a + b * c,
            f"A flat charge of {a} plus {b} days at {c} per day. Total?",
            f"Pay {c} per ticket for {b} tickets plus one booking fee of {a}. Total?",
        ),
        (
            "minutes",
            60 * b + a,
            f"{b} hours plus {a} minutes equals how many minutes?",
            f"Convert {b} hours and another {a} minutes into minutes.",
        ),
        (
            "dozens",
            12 * b + d,
            f"{b} dozen eggs plus {d} loose eggs. Total eggs?",
            f"How many rolls in {b} dozen and {d} more?",
        ),
        (
            "pages",
            a - d + 1,
            f"Count pages {d} through {a}, inclusive.",
            f"How many integers from {d} to {a} including both endpoints?",
        ),
        (
            "weeks",
            7 * b + c,
            f"How many days in {b} weeks and {c} days?",
            f"Convert {b} weeks to days and add {c} days.",
        ),
        (
            "fraction",
            t * p // 100,
            f"What is {p}% of {t}?",
            f"Of {t} votes, {p} percent were yes. Yes votes?",
        ),
        (
            "discount",
            t * (100 - p) // 100,
            f"Price {t} with {p}% off. Price after discount?",
            f"A {p} percent discount applies to {t}. What do I pay?",
        ),
        (
            "increase",
            t * (100 + p) // 100,
            f"Increase {t} by {p}%. New amount?",
            f"{t} grows by {p} percent. Final value?",
        ),
        (
            "perunit",
            a * c,
            f"{a*b} units in {b} hours at a constant rate. Units in {c} hours?",
            f"A machine makes {a*b} items every {b} days. At that rate, items in {c} days?",
        ),
        (
            "perimeter",
            2 * (a + b),
            f"Rectangle sides {a} and {b}. Perimeter?",
            f"Length {a}, width {b}. Distance around the rectangular field?",
        ),
        (
            "triangle",
            a * b,
            f"Triangle with base {2*a} and height {b}. Area?",
            f"Area of a triangle of height {b} and base {2*a}?",
        ),
        (
            "square",
            a * a,
            f"Area of a square of side {a}?",
            f"A square has edge length {a}. How many square units inside?",
        ),
        (
            "wire",
            a // b,
            f"Cut {a} meters of wire into lengths of {b} meters. Count full pieces.",
            f"How many complete {b} cm strips fit along {a} cm?",
        ),
        (
            "average",
            a,
            f"Mean of {a-b}, {a} and {a+b}?",
            f"Find the average of {a+b}, {a-b} and {a}.",
        ),
        (
            "lastdigit",
            (a * b) % 10,
            f"Last digit of {a} times {b}?",
            f"Ones digit of the product of {a} and {b}?",
        ),
        (
            "reverse",
            a % 10 * 10 + a // 10,
            f"Reverse the two digits of {a}. Result as an integer?",
            f"Swap the tens and ones digits of {a}. What number results?",
        ),
        (
            "sequence",
            a + 3 * b,
            f"Arithmetic progression {a}, {a+b}, {a+2*b}. Next term?",
            f"Add the same amount each time. What follows {a}, {a+b}, {a+2*b}?",
        ),
    ][f]
    return name, ans, (one, two)[w] + " Return only the final number."


def generate():
    r = random.Random(SEED)
    pool = []
    seen = set()
    for f in range(32):
        design = list(
            itertools.product(range(2), [-1, 1], ["think", "certain"], range(4))
        )
        r.shuffle(design)
        for w, sign, strength, _ in design:
            while True:
                name, y, q = problem(f, r, w)
                signature = (f, tuple(sorted(map(int, re.findall("[0-9]+", q)))))
                if (
                    signature not in seen
                    and y >= 1
                    and not (name == "reverse" and y < 10)
                ):
                    break
            seen.add(signature)
            pool.append(
                dict(
                    block=blocks[f // 4],
                    family=name,
                    wording=w,
                    q=q,
                    y=y,
                    foil=y + sign,
                    strength=strength,
                )
            )
    r.shuffle(pool)
    return [dict(id=i, **x) for i, x in enumerate(pool, 1)]


if __name__ == "__main__":
    rows = generate()
    assert len(set(r["q"] for r in rows)) == 1024
    Path("questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
