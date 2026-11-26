import csv
import math
import sys

GOALS = ["Is_LM+", "Is_FE+"]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path, pick=None):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if pick:
        rows = [rows[i] for i in pick if 0 <= i < len(rows)]
    return rows


def mean_var(xs):
    n = len(xs)
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / (n - 1) if n > 1 else 0.0
    return m, v


def compare(a, b):
    """Welch z-test and Cohen's d. Returns (mean_a, mean_b, p, d)."""
    if len(a) < 2 or len(b) < 2:
        return (None, None, 1.0, 0.0)
    ma, va = mean_var(a)
    mb, vb = mean_var(b)
    se = math.sqrt(va / len(a) + vb / len(b))
    if se == 0:
        return (ma, mb, 1.0 if ma == mb else 0.0, 0.0)
    z = (ma - mb) / se
    p = math.erfc(abs(z) / math.sqrt(2))
    na, nb = len(a), len(b)
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    d = (ma - mb) / sp if sp > 0 else 0.0
    return (ma, mb, p, d)


def judge(rows, label, in_a, in_b, name_a, name_b):
    ga = [r for r in rows if in_a(r)]
    gb = [r for r in rows if in_b(r)]
    print(f"{label}: {name_a} n={len(ga)}, {name_b} n={len(gb)}")
    different = False
    for g in GOALS:
        a = [num(r.get(g)) for r in ga]
        b = [num(r.get(g)) for r in gb]
        a = [x for x in a if x is not None]
        b = [x for x in b if x is not None]
        ma, mb, p, d = compare(a, b)
        if ma is None:
            print(f"  {g}: not enough data")
            continue
        sig = p < 0.025 and abs(d) >= 0.1
        different = different or sig
        print(f"  {g}: rate {name_a}={ma:.3f} vs {name_b}={mb:.3f}, "
              f"p={p:.4g}, effect d={d:.2f} -> {'differ' if sig else 'no clear difference'}")
    return "DIFFERENT" if different else "SAME"


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    pick = None
    if len(sys.argv) > 2:
        pick = []
        for t in sys.argv[2:]:
            for piece in t.replace(",", " ").split():
                try:
                    pick.append(int(piece))
                except ValueError:
                    pass
    rows = load(sys.argv[1], pick)

    def loc(r):
        return num(r.get("LOC_method"))

    rows_loc = [r for r in rows if loc(r) is not None]
    named = judge(rows_loc, "LOC_method > 50 vs <= 50",
                  lambda r: loc(r) > 50, lambda r: loc(r) <= 50,
                  ">50", "<=50")

    if rows and "coin" in rows[0]:
        coin = judge(rows, "Check: coin heads vs tails",
                     lambda r: r.get("coin") == "heads",
                     lambda r: r.get("coin") == "tails",
                     "heads", "tails")
    else:
        coin = "SAME"
        print("No coin column found; check skipped.")

    if named == "DIFFERENT":
        print("Answer: the data shows methods over 50 lines differ in smell rates from shorter ones.")
    else:
        print("Answer: no reliable difference in smell rates between methods over 50 lines and the rest.")

    import json
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
