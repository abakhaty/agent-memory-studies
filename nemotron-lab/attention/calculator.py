"""Small arithmetic interpreter. Does not run Python source or accept names."""

import ast
import operator
import re
from fractions import Fraction

ops = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def calculate(text):
    match = re.fullmatch(r"CALC\(([0-9+*/() .-]{1,96})\)", text.strip())
    if not match:
        return None

    def visit(node):
        if (
            isinstance(node, ast.Constant)
            and type(node.value) is int
            and 0 <= node.value <= 10**9
        ):
            return Fraction(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            val = ops[type(node.op)](visit(node.left), visit(node.right))
            if max(abs(val.numerator), val.denominator) <= 10**15:
                return val
        raise ValueError()

    try:
        tree = ast.parse(match[1].strip(), mode="eval")
        if sum(1 for n in ast.walk(tree)) > 40:
            return None
        return visit(tree.body)
    except (ValueError, ZeroDivisionError, SyntaxError):
        return None


def flexible(text):
    """Post-hoc sensitivity check for bare expressions or integer literals."""
    value = calculate(text)
    if value is not None:
        return value
    return calculate("CALC(" + text.strip() + ")")


if __name__ == "__main__":
    import json

    for split in ["train", "valid", "test"]:
        for r in map(json.loads, open(split + ".jsonl")):
            if r["kind"] == "calc":
                assert calculate(r["target"]) == r["value"]
    for x in [
        "CALC(5/0)",
        "CALC(2**30)",
        "CALC(open(1))",
        "CALC(5//2)",
        "CALC(1.0)",
        "CALC(9) more",
        "CALC(9999999999)",
    ]:
        assert calculate(x) is None
    print("All reference calls and rejection checks passed.")
