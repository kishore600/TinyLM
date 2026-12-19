"""
gradcheck.py - Step 3: prove every gradient from engine.py is right (Day 7).

The idea (the "wiggle test"):
    For every input x, nudge it up and down by a tiny h and watch the output.
        numerical slope = (f(x + h) - f(x - h)) / (2h)
    Then compare that measured slope with the grad that backward() gave.
    If they agree to within 1 part in a million, that gradient is proven correct.

Run it:              python gradcheck.py
Watch it catch a bug: python gradcheck.py --demo-bug
Writes:              results/gradcheck.csv   (this table is your last slide)
"""
import csv
import os
import random
import sys

from engine import Value

H = 1e-5          # size of the nudge (1e-6 or smaller starts to suffer from rounding noise)
PASS_REL = 1e-6   # pass rule: relative error below one millionth
TINY = 1e-6       # if both grads are smaller than this, relative error is meaningless...
PASS_ABS = 1e-9   # ...so judge those by absolute difference instead


# ---- The two ways of getting a gradient ---------------------------------------

def autograd_grads(f, xs):
    """Gradient from YOUR engine: build the expression from Values, call backward()."""
    vals = [Value(x) for x in xs]
    out = f(vals)
    out.backward()
    return out.data, [v.grad for v in vals]


def numerical_grad(f, xs, i, h=H):
    """Gradient by MEASUREMENT: nudge input i up and down, see how far the output moves."""
    up = list(xs)
    up[i] += h
    down = list(xs)
    down[i] -= h
    f_up = f([Value(x) for x in up]).data
    f_down = f([Value(x) for x in down]).data
    return (f_up - f_down) / (2 * h)


def compare(auto, num):
    """Return (error, rule, passed)."""
    size = max(abs(auto), abs(num))
    if size < TINY:                                   # both practically zero
        err = abs(auto - num)
        return err, "abs", err < PASS_ABS
    err = abs(auto - num) / size                      # relative error
    return err, "rel", err < PASS_REL


def check(name, f, input_names, xs, rows):
    """Check every input of one expression; add one table row per input."""
    _, auto = autograd_grads(f, xs)
    for i, input_name in enumerate(input_names):
        num = numerical_grad(f, xs, i)
        err, rule, passed = compare(auto[i], num)
        rows.append({
            "check": name,
            "input": f"{input_name} = {xs[i]:.4f}",
            "autograd": auto[i],
            "numerical": num,
            "error": err,
            "rule": rule,
            "pass": passed,
        })


# ---- What to check ----------------------------------------------------------------

def run_all_checks(seed=0):
    rng = random.Random(seed)                         # fixed seed: same numbers every run
    any_num = lambda: rng.uniform(-2, 2)              # any number
    positive = lambda: rng.uniform(0.5, 3)            # for log and fractional powers
    away_from_zero = lambda: rng.choice([-1, 1]) * rng.uniform(0.5, 2)   # safe to divide by

    rows = []

    # Group 1: the six core operations (each has its own _backward rule)
    check("a + b",    lambda v: v[0] + v[1],    ["a", "b"], [any_num(), any_num()], rows)
    check("a * b",    lambda v: v[0] * v[1],    ["a", "b"], [any_num(), any_num()], rows)
    check("a ** 3",   lambda v: v[0] ** 3,      ["a"],      [any_num()], rows)
    check("a ** -0.5", lambda v: v[0] ** -0.5,  ["a"],      [positive()], rows)
    check("exp(a)",   lambda v: v[0].exp(),     ["a"],      [any_num()], rows)
    check("log(a)",   lambda v: v[0].log(),     ["a"],      [positive()], rows)
    check("tanh(a)",  lambda v: v[0].tanh(),    ["a"],      [any_num()], rows)

    # Group 2: the shortcuts (built from the core six, no rules of their own)
    check("-a",       lambda v: -v[0],          ["a"],      [any_num()], rows)
    check("a - b",    lambda v: v[0] - v[1],    ["a", "b"], [any_num(), any_num()], rows)
    check("a / b",    lambda v: v[0] / v[1],    ["a", "b"], [any_num(), away_from_zero()], rows)
    check("2 + a",    lambda v: 2 + v[0],       ["a"],      [any_num()], rows)
    check("2 * a",    lambda v: 2 * v[0],       ["a"],      [any_num()], rows)
    check("2 - a",    lambda v: 2 - v[0],       ["a"],      [any_num()], rows)
    check("2 / a",    lambda v: 2 / v[0],       ["a"],      [away_from_zero()], rows)

    # Group 3: combinations (gradients flowing through several steps)
    check("a used 4 times: a*a*a + a",
          lambda v: v[0] * v[0] * v[0] + v[0],
          ["a"], [any_num()], rows)

    check("neuron: tanh(x1*w1 + x2*w2 + b)",
          lambda v: (v[0] * v[1] + v[2] * v[3] + v[4]).tanh(),
          ["x1", "w1", "x2", "w2", "b"], [any_num() for _ in range(5)], rows)

    check("log of a sum of exps (5 numbers)",
          lambda v: sum(x.exp() for x in v).log(),
          ["z1", "z2", "z3", "z4", "z5"], [any_num() for _ in range(5)], rows)

    check("everything: log(tanh(a*b + c) + 2) * exp(a / (b**2 + 1))",
          lambda v: ((v[0] * v[1] + v[2]).tanh() + 2).log() * (v[0] / (v[1] ** 2 + 1)).exp(),
          ["a", "b", "c"], [any_num(), any_num(), any_num()], rows)

    # Later steps add their own rows here:
    #   Step 4: cross-entropy loss (log-sum-exp minus the true score)
    #   Step 5: the whole model's loss, for a sample of its 4,009 weights
    #   Step 9: LayerNorm and RMSNorm
    return rows


# ---- Show and save the results -----------------------------------------------------

def print_table(rows):
    print(f"{'check':<58} {'input':<13} {'autograd':>14} {'numerical':>14} {'error':>9}  result")
    print("-" * 120)
    for r in rows:
        result = "PASS" if r["pass"] else "FAIL  <---"
        print(f"{r['check']:<58} {r['input']:<13} {r['autograd']:>14.9f} {r['numerical']:>14.9f} "
              f"{r['error']:>9.1e}  {result} ({r['rule']})")


def save_csv(rows, path="results/gradcheck.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


# ---- Optional: break the engine on purpose to see the check catch it ----------------

def plant_bug():
    """Swap in a broken multiply that uses '=' instead of '+='. For demos only."""
    def buggy_mul(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))

        def _backward():
            self.grad = other.data * out.grad      # BUG: should be +=
            other.grad = self.data * out.grad      # BUG: should be +=
        out._backward = _backward
        return out
    Value.__mul__ = buggy_mul
    print("!! Demo mode: multiplication now uses '=' instead of '+=' !!\n")


if __name__ == "__main__":
    if "--demo-bug" in sys.argv:
        plant_bug()

    rows = run_all_checks()
    print_table(rows)

    failed = [r for r in rows if not r["pass"]]
    worst = max(r["error"] for r in rows if r["rule"] == "rel")
    print("-" * 120)
    print(f"{len(rows)} gradients checked | {len(rows) - len(failed)} passed | {len(failed)} failed "
          f"| worst relative error {worst:.1e} (pass rule: below {PASS_REL:.0e})")

    if "--demo-bug" not in sys.argv:
        print("Saved:", save_csv(rows))

    if failed:
        print("\nSome gradients are WRONG. Look at the FAIL rows: they point at the broken operation.")
        sys.exit(1)
    print("\nAll gradients match. Your engine is proven correct.")