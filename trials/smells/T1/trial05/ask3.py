import csv
import json
import random
import sys


def load(path, keep=None):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
    if keep is not None:
        rows = [rows[i] for i in keep if 0 <= i < len(rows)]
    return rows


def num(v):
    try:
        if v is None or v.strip() == "?" or v.strip() == "":
            return None
        return float(v)
    except ValueError:
        return None


def perm_test(a, b, n_perm=2000, seed=1):
    if len(a) < 2 or len(b) < 2:
        return 0.0, 1.0
    ma = sum(a) / len(a)
    mb = sum(b) / len(b)
    obs = abs(ma - mb)
    allv = a + b
    na = len(a)
    tot = sum(allv)
    n = len(allv)
    rng = random.Random(seed)
    cnt = 0
    for _ in range(n_perm):
        rng.shuffle(allv)
        s = sum(allv[:na])
        d = abs(s / na - (tot - s) / (n - na))
        if d >= obs - 1e-12:
            cnt += 1
    return ma - mb, (cnt + 1) / (n_perm + 1)


def compare(rows, grouper, goals):
    g1, g2 = {}, {}
    out = {}
    verdict = "SAME"
    for goal in goals:
        a, b = [], []
        for r in rows:
            y = num(r.get(goal))
            g = grouper(r)
            if y is None or g is None:
                continue
            (a if g else b).append(y)
        diff, p = perm_test(a, b)
        out[goal] = (len(a), len(b),
                     sum(a) / len(a) if a else float("nan"),
                     sum(b) / len(b) if b else float("nan"), diff, p)
        if p < 0.025 and abs(diff) >= 0.08:
            verdict = "DIFFERENT"
    return verdict, out


def report(title, labels, verdict, out):
    print(title)
    for goal, (n1, n2, m1, m2, d, p) in out.items():
        print("  %s: %s n=%d rate=%.3f | %s n=%d rate=%.3f | diff=%.3f p=%.4f"
              % (goal, labels[0], n1, m1, labels[1], n2, m2, d, p))
    print("  verdict:", verdict)


def main():
    path = sys.argv[1]
    keep = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    rows = load(path, keep)
    goals = ["Is_LM+", "Is_FE+"]

    def loc(r):
        v = num(r.get("LOC_method"))
        return None if v is None else v > 50

    v1, o1 = compare(rows, loc, goals)
    report("LOC_method > 50 vs <= 50 (smell rates):", ("LOC>50", "LOC<=50"), v1, o1)
    if v1 == "DIFFERENT":
        print("Answer: the data supports the senior dev: long methods differ in smell rate.")
    else:
        print("Answer: the data does not show a reliable difference for methods over 50 lines.")

    v2 = "SAME"
    if rows and "coin" in rows[0]:
        def coin(r):
            c = (r.get("coin") or "").strip().lower()
            if c == "heads":
                return True
            if c == "tails":
                return False
            return None
        v2, o2 = compare(rows, coin, goals)
        report("Check: coin heads vs tails:", ("heads", "tails"), v2, o2)
    print("RESULT " + json.dumps({"named": v1, "coin": v2}))


if __name__ == "__main__":
    main()
