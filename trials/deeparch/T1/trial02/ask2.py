import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return rows[0], rows[1:]


def role(name):
    n = name.strip()
    ignore = n.endswith("X")
    goal = n.endswith("+") or n.endswith("-")
    numeric = n[:1].isupper()
    return ignore, goal, numeric


def to_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def build(header, data):
    goals, feats = [], []
    for i, h in enumerate(header):
        ign, goal, num = role(h)
        if ign:
            continue
        if goal:
            goals.append(i)
        else:
            feats.append(i)
    return goals, feats


def predict_all(header, data, targets):
    goals, feats = build(header, data)
    results = {}
    # feature type detection: numeric if all non-missing values parse
    ftype = {}
    stats = {}
    for j in feats:
        vals = [r[j].strip() for r in data if j < len(r) and r[j].strip() != "?"]
        nums = [to_float(v) for v in vals]
        if vals and all(v is not None for v in nums):
            lo, hi = min(nums), max(nums)
            ftype[j] = "num"
            stats[j] = (lo, (hi - lo) or 1.0)
        else:
            ftype[j] = "cat"

    def dist(a, b):
        d = 0.0
        for j in feats:
            if j >= len(a) or j >= len(b):
                continue
            x, y = a[j].strip(), b[j].strip()
            if x == "?" or y == "?":
                d += 0.25
                continue
            if ftype[j] == "num":
                lo, rng = stats[j]
                d += ((float(x) - float(y)) / rng) ** 2
            else:
                d += 0.0 if x == y else 1.0
        return d ** 0.5

    for g in goals:
        pass

    train_idx = [i for i in range(len(data)) if i not in targets]
    for t in sorted(targets):
        row = data[t]
        out = {}
        for g in goals:
            cands = []
            for i in train_idx:
                r = data[i]
                if g >= len(r):
                    continue
                y = to_float(r[g].strip())
                if y is None:
                    continue
                cands.append((dist(row, r), y))
            if not cands:
                out[header[g]] = 0.0
                continue
            cands.sort(key=lambda c: c[0])
            k = min(5, len(cands))
            num = den = 0.0
            for d, y in cands[:k]:
                w = 1.0 / (d + 1e-6)
                num += w * y
                den += w
            out[header[g]] = num / den
        results[t] = out
    return results


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    goals, _ = build(header, data)
    targets = set()
    for i, r in enumerate(data):
        if goals and all(g < len(r) and r[g].strip() == "?" for g in goals):
            targets.add(i)
    for a in sys.argv[2:]:
        try:
            n = int(a)
            if 0 <= n < len(data):
                targets.add(n)
        except ValueError:
            pass
    res = predict_all(header, data, targets)
    for t in sorted(res):
        for name, v in res[t].items():
            print("Row %d: estimated %s = %.4f" % (t, name, v))
    print("RESULT " + json.dumps(
        {"guesses": {str(t): v for t, v in sorted(res.items())}}))


if __name__ == "__main__":
    main()
