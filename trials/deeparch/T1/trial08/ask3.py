import csv
import sys
import json
import random
import math


def load(path, rows=None):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        data = list(r)
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return data


def num(s):
    try:
        v = float(s)
        if math.isnan(v):
            return None
        return v
    except (TypeError, ValueError):
        return None


def is_one(s):
    v = num(s)
    return v is not None and v == 1.0


def mean(x):
    return sum(x) / len(x)


def var(x):
    m = mean(x)
    return sum((a - m) ** 2 for a in x) / (len(x) - 1)


def perm_test(a, b, n=10000, seed=12345):
    rng = random.Random(seed)
    obs = abs(mean(a) - mean(b))
    pool = a + b
    na = len(a)
    cnt = 0
    for _ in range(n):
        rng.shuffle(pool)
        d = abs(mean(pool[:na]) - mean(pool[na:]))
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n + 1)


def compare(a, b, label_a, label_b):
    if len(a) < 2 or len(b) < 2:
        print(f"{label_a} (n={len(a)}) vs {label_b} (n={len(b)}): too few rows to judge")
        return "SAME"
    ma, mb = mean(a), mean(b)
    se = math.sqrt(var(a) / len(a) + var(b) / len(b))
    t = (ma - mb) / se if se > 0 else 0.0
    p = perm_test(list(a), list(b))
    pooled = math.sqrt((var(a) + var(b)) / 2)
    d = (ma - mb) / pooled if pooled > 0 else 0.0
    print(f"{label_a}: n={len(a)}, mean bill={ma:.4f}")
    print(f"{label_b}: n={len(b)}, mean bill={mb:.4f}")
    print(f"difference={ma - mb:.4f}, Welch t={t:.2f}, Cohen d={d:.2f}, permutation p={p:.4f}")
    verdict = "DIFFERENT" if (p < 0.01 and abs(d) >= 0.2) else "SAME"
    return verdict


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    data = load(path, rows)
    target = "Aws-theano-"

    a, b = [], []
    for r in data:
        y = num(r.get(target))
        bs = r.get("batch_size")
        if y is None or bs is None or bs.strip() == "?":
            continue
        (a if is_one(bs) else b).append(y)
    print("Question: does batch_size = 1 change the training bill (lower is better)?")
    named = compare(a, b, "batch_size=1", "other batch sizes")
    if named == "DIFFERENT":
        better = "lower" if mean(a) < mean(b) else "higher"
        print(f"Answer: yes, batch_size=1 rows have a {better} bill, beyond noise.")
    else:
        print("Answer: no clear difference; any gap is consistent with noise.")

    coin = "SAME"
    if data and "coin" in data[0]:
        h, t = [], []
        for r in data:
            y = num(r.get(target))
            c = (r.get("coin") or "").strip().lower()
            if y is None:
                continue
            if c == "heads":
                h.append(y)
            elif c == "tails":
                t.append(y)
        print("Check: coin heads vs tails")
        coin = compare(h, t, "heads", "tails")

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
