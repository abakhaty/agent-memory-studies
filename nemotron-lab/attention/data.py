import json
import random

tool = "Return only CALC(expression) using numbers, parentheses and + - * /. Do not simplify."
direct = "Return only the final number."


def number(i, r, held):
    a, b, c = r.randint(11, 99), r.randint(3, 9), r.randint(2, 8)
    group = i % 8
    q, e = [
        (
            f"{a} guests, {b} pieces per guest and {c} extras. How many pieces?",
            f"{a}*{b}+{c}",
        ),
        (f"{a} hours at ${b}0 per hour less a ${c} deposit. Balance?", f"{a}*{b}0-{c}"),
        (f"{b} trials per arm, {a} arms, {c} repeats. Total trials?", f"{b}*{a}*{c}"),
        (
            f"Split a ${a * c} tab and ${b * c} tip evenly among {c} people. Per person?",
            f"({a * c}+{b * c})/{c}",
        ),
        (
            f"{a} units sold at ${b + 10} each, unit cost ${c}. Gross profit?",
            f"{a}*({b + 10}-{c})",
        ),
        (
            f"{a} correct initially. {b} regressions and {c} fixes. Correct now?",
            f"{a}-{b}+{c}",
        ),
        (
            f"Each of {c} portfolios gained {a} bp before {b} bp in costs. Net bp per portfolio?",
            f"{a}-{b}",
        ),
        (f"{a} requests per day for {b} days. How many requests?", f"{a}*{b}"),
    ][group]
    if held:
        q = [
            f"Keep {c} spare seats plus {b} seats for each of {a} teams. Capacity?",
            f"Client prepaid {c} dollars. Bill {a} hours at {b}0 dollars. Net due?",
            f"Across {c} seeds, test {a} policies in each of {b} environments. Count runs.",
            f"{c} roommates share rent of {a * c} and utilities of {b * c} equally. My share?",
            f"After spending {c} per shirt I charge {b + 10}. What do I clear on {a} shirts?",
            f"We restored {c} passing tests but broke {b}. Starting from {a} passing, where are we?",
            f"There are {c} strategies. For one strategy subtract {b} bps fees from {a} bps gross. Net bps?",
            f"With {b} weeks of {a} signups each, how many joined?",
        ][group]
    return (
        q,
        e,
        [
            a * b + c,
            a * b * 10 - c,
            a * b * c,
            a + b,
            a * (b + 10 - c),
            a - b + c,
            a - b,
            a * b,
        ][group],
    )


def other(i, r, held):
    a, b, c = r.randint(20, 99), r.randint(2, 8), r.randint(10, 19)
    key = r.choice("score count cost pnl latency visits orders wins".split())
    if i % 4 == 0:
        return (
            "code",
            [
                [
                    "user",
                    f"Python only. Define select(rows) returning the {key} values at least {a} from a list of dicts. Skip missing keys."
                    if not held
                    else f"Write just Python. select(rows) should list each {key} >= {a}, ignoring dictionaries without that field.",
                ]
            ],
            f"def select(rows):\n    return [row['{key}'] for row in rows if '{key}' in row and row['{key}'] >= {a}]",
        )
    if i % 4 == 1:
        return (
            "sql",
            [
                [
                    "user",
                    f"SQL only. Sum {key} by team from events, require at least {b} records. Sort by team."
                    if not held
                    else f"From events report team and total {key} for teams with {b} or more rows, in team order. Just SQL.",
                ]
            ],
            f"SELECT team, SUM({key}) FROM events GROUP BY team HAVING COUNT(*) >= {b} ORDER BY team;",
        )
    if i % 4 == 2:
        return (
            "revision",
            [
                ["user", f"Plan {a} research runs, cap {c} minutes each. Confirm."],
                ["model", f"{a} runs, {c} minutes each."],
                [
                    "user",
                    f"Change runs to {b}. Keep the cap. Return JSON only with runs and minutes."
                    if not held
                    else f"Actually only {b} runs. Same time limit. Give runs and minutes as JSON only.",
                ],
            ],
            json.dumps(dict(runs=b, minutes=c)),
        )
    topic = r.choice(
        ["retention", "conversion", "activation", "renewal", "completion", "engagement"]
    )
    return (
        "analysis",
        [
            [
                "user",
                f"In an observational cohort, {topic} was {a}% for participants and {c}% for others. Can we claim impact? Suggest a test."
                if not held
                else f"People chose whether to join. {topic.title()} was {a}% among joiners versus {c}% otherwise. Is that causal? How to establish impact?",
            ]
        ],
        f"No. The {a - c} percentage point gap is descriptive. People who joined may have been more motivated before the program began. Randomly assign eligible users to an offer or a holdout, then compare {topic} across assigned groups over the same window. Keep nonparticipants in their assigned arm to estimate the effect of offering the program.",
    )


if __name__ == "__main__":
    seen = set()
    for split, n, m, seed in [
        ("train", 320, 160, 42),
        ("valid", 32, 24, 43),
        ("test", 64, 32, 44),
    ]:
        r = random.Random(seed)
        rows = []
        held = split == "test"
        for i in range(n + m):
            while True:
                if i < n:
                    q, e, y = number(i, r, held)
                    k = "calc" if held or i % 32 < 24 else "direct"
                    messages = [["user", q + " " + (tool if k == "calc" else direct)]]
                    target = "CALC(" + e + ")" if k == "calc" else str(y)
                    row = dict(kind=k, messages=messages, target=target, value=y)
                    sig = (i % 8, e)
                else:
                    k, messages, target = other(i, r, held)
                    row = dict(kind=k, messages=messages, target=target)
                    sig = str(messages)
                if sig not in seen:
                    seen.add(sig)
                    break
            rows.append(row)
        r.shuffle(rows)
        with open(split + ".jsonl", "w") as f:
            for row in rows:
                print(json.dumps(row), file=f)
