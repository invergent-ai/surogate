"""Countdown: reach the target with each given number used exactly once (+ - * /).

The tasks are generated here, so there is no dataset licence to worry about, and each one is
solvable by construction. Reward is 1 when the expression in <answer>...</answer> uses exactly
the given numbers and equals the target, else 0. Train and eval draw from different seeds.
"""
from __future__ import annotations

import ast
import operator
import random
import re
from fractions import Fraction

import verifiers as vf
from datasets import Dataset

SYSTEM = ("Reach the target number using each given number exactly once, with + - * / and parentheses. "
          "Work it out step by step: try a combination, compute it, and check it before moving on. Keep it short. "
          "End with only the expression inside <answer></answer>, e.g. <answer>(3 + 5) * 2</answer>.")
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def make_task(rng: random.Random, n: int) -> tuple[list[int], int]:
    """Combine n random numbers in random order with random ops until the result is a whole number in 1..999."""
    while True:
        nums = [rng.randint(1, 50) for _ in range(n)]
        vals = [Fraction(x) for x in nums]
        rng.shuffle(vals)
        acc = vals[0]
        for v in vals[1:]:
            op = rng.choice([operator.add, operator.sub, operator.mul, operator.truediv])
            acc = op(acc, v)
        if acc.denominator == 1 and 1 <= acc <= 999:
            return sorted(nums), int(acc)


def evaluate(expr: str) -> tuple[Fraction, list[int]] | None:
    """Exact value and the numbers used, for an expression of ints, + - * / and parentheses only."""
    def walk(node, used):
        if isinstance(node, ast.Expression):
            return walk(node.body, used)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            used.append(node.value)
            return Fraction(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = walk(node.left, used), walk(node.right, used)
            if isinstance(node.op, ast.Div) and b == 0:
                raise ZeroDivisionError
            return OPS[type(node.op)](a, b)
        raise ValueError("not allowed")
    try:
        used: list[int] = []
        return walk(ast.parse(expr.strip(), mode="eval"), used), used
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return None


def last_answer(text: str) -> str | None:
    text = text.split("</think>")[-1]
    found = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    return found[-1] if found else None


def solved(text: str, nums: list[int], target: int) -> bool:
    expr = last_answer(text)
    if expr is None or len(expr) > 200:
        return False
    r = evaluate(expr.replace("×", "*").replace("÷", "/"))
    return r is not None and r[0] == target and sorted(r[1]) == sorted(nums)


def reward(completion, answer, **kwargs) -> float:
    text = completion if isinstance(completion, str) else (completion[-1].get("content") or "")
    return float(solved(text, answer["nums"], answer["target"]))


def tasks(seed: int, count: int) -> Dataset:
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        nums, target = make_task(rng, rng.choice([3, 4]))
        rows.append({"question": f"Numbers: {', '.join(map(str, nums))}\nTarget: {target}",
                     "answer": {"nums": nums, "target": target}, "task": "countdown", "info": {}})
    return Dataset.from_list(rows)


def load_environment(train_size: int = 20000, eval_size: int = 200, **kwargs) -> vf.Environment:
    return vf.SingleTurnEnv(dataset=tasks(0, train_size), eval_dataset=tasks(1, eval_size), system_prompt=SYSTEM,
                            rubric=vf.Rubric(funcs=[reward], weights=[1.0]), **kwargs)


if __name__ == "__main__":
    rng = random.Random(7)
    for _ in range(2000):  # every generated task is solvable by the expression that made it: check the checker instead
        nums, target = make_task(rng, 4)
        assert 1 <= target <= 999 and len(nums) == 4
    assert solved("<think>hm</think><answer>(3 + 5) * 2</answer>", [2, 3, 5], 16)
    assert not solved("<answer>(3 + 5) * 2</answer>", [2, 3, 5, 7], 16)       # a number left unused
    assert not solved("<answer>3 * 5 + 1</answer>", [3, 5, 2], 16)             # a number not given
    assert not solved("<answer>__import__('os')</answer>", [1], 1)              # only arithmetic parses
    assert not solved("<answer>8 / 0 + 2</answer>", [8, 0, 2], 2)
    assert solved("<answer>8 / (3 - 8/3)</answer>", [8, 3, 8, 3], 24)            # exact fractions
    assert not solved("<think><answer>(3+5)*2</answer></think>no answer", [2, 3, 5], 16)
    print("countdown ok")
