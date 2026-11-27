import csv
import sys
import json
import numpy as np

GOALS = ["Is_LM+", "Is_FE+"]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path, rows=None):
    with open(path, newline="") as f:
        data = list(csv.DictReader(f))
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return data


def perm_p(a, b, n_iter=10000, seed=0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    obs = abs(a.mean() - b.mean())
    allv = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_iter):
        rng.shuffle(allv)
        d = abs(allv[:na].mean() - allv[na:].mean())
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_iter + 1)


def cliffs(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    # binary-friendly and general: use rank-based computation on sorted b
    sb = np.sort(b)
    gt = np.searchsorted(sb, a, side="left").sum()
    lt = (len(sb) - np.searchsorted(sb, a, side="right")).sum()
    return (gt - lt) / (len(a) * len(b))


def compare(data, split_fn, label_a, label_b):
    groups = {0: [], 1: []}
    for r in data:
        g = split_fn(r)
        if g is None:
            continue
        groups[g].append(r)
    out = {}
    verdict = "SAME"
    for goal in GOALS:
        a = [num(r.get(goal)) for r in groups[1]]
        b = [num(r.get(goal)) for r in groups[0]]
        a = [x for x in a if x is not None]
        b = [x for x in b if x is not None]
        if len(a) < 2 or len(b) < 2:
            out[goal] = None
            print(f"  {goal}: not enough data ({label_a} n={len(a)}, {label_b} n={len(b)})")
            continue
        p = perm_p(a, b)
        d = cliffs(a, b)
        ma, mb = np.mean(a), np.mean(b)
        sig = p < 0.025 and abs(d) >= 0.147  # Bonferroni over two goals + non-negligible effect
        if sig:
            verdict = "DIFFERENT"
        print(f"  {goal}: {label_a} rate={ma:.3f} (n={len(a)}), {label_b} rate={mb:.3f} (n={len(b)}), "
              f"diff={ma - mb:+.3f}, Cliff's delta={d:+.3f}, perm p={p:.4f} -> "
              f"{'differs' if sig else 'no real difference'}")
        out[goal] = (ma, mb, p, d)
    return verdict


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    data = load(sys.argv[1], rows)

    def by_loc(r):
        v = num(r.get("LOC_method"))
        if v is None:
            return None
        return 1 if v > 50 else 0

    print("Question: are methods with LOC_method > 50 different (in smell rate) from the rest?")
    named = compare(data, by_loc, "LOC>50", "LOC<=50")
    if named == "DIFFERENT":
        print("Answer: the data supports the senior dev - long methods (>50 lines) differ in smell rate.")
    else:
        print("Answer: the data does not support a real difference between >50 lines and the rest.")

    coin = "SAME"
    if data and "coin" in data[0]:
        def by_coin(r):
            c = (r.get("coin") or "").strip().lower()
            if c == "heads":
                return 1
            if c == "tails":
                return 0
            return None
        print("Check: coin = heads vs tails")
        coin = compare(data, by_coin, "heads", "tails")

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
