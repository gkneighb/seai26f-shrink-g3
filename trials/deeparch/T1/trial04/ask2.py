import sys
import json
import math


def is_missing(v):
    return v is None or v.strip() == "?" or v.strip() == ""


def load(path):
    import csv
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def roles(header):
    goals, feats = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            feats.append(i)
    return goals, feats


def to_float(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def build_features(rows, feats):
    """Return per-feature spec: (idx, kind, mean, std or None)."""
    specs = []
    for i in feats:
        vals = [r[i].strip() for r in rows if i < len(r) and not is_missing(r[i])]
        nums = [to_float(v) for v in vals]
        if vals and all(n is not None for n in nums):
            m = sum(nums) / len(nums)
            sd = math.sqrt(sum((x - m) ** 2 for x in nums) / len(nums)) or 1.0
            s = sorted(nums)
            med = s[len(s) // 2]
            specs.append((i, "num", med, m, sd))
        else:
            from collections import Counter
            mode = Counter(vals).most_common(1)[0][0] if vals else ""
            specs.append((i, "cat", mode, 0, 1))
    return specs


def vectorize(row, specs):
    out = []
    for (i, kind, fill, m, sd) in specs:
        v = row[i].strip() if i < len(row) else "?"
        if kind == "num":
            x = to_float(v) if not is_missing(v) else None
            if x is None:
                x = fill
            out.append((x - m) / sd)
        else:
            out.append(fill if is_missing(v) else v)
    return out


def dist(a, b, specs):
    d = 0.0
    for x, y, s in zip(a, b, specs):
        if s[1] == "num":
            d += (x - y) ** 2
        else:
            d += 0.0 if x == y else 1.0
    return math.sqrt(d)


def predict(vec, train, specs, k=5):
    ds = sorted(((dist(vec, tv, specs), ty) for tv, ty in train), key=lambda t: t[0])[:k]
    num = den = 0.0
    for d, y in ds:
        w = 1.0 / (d + 1e-6)
        num += w * y
        den += w
    return num / den if den else 0.0


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals, feats = roles(header)
    extra = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]

    targets = []
    for n, r in enumerate(rows):
        if goals and all(g >= len(r) or is_missing(r[g]) for g in goals):
            targets.append(n)
    for n in extra:
        if 0 <= n < len(rows) and n not in targets:
            targets.append(n)
    tset = set(targets)

    specs = build_features(rows, feats)
    guesses = {}
    for g in goals:
        train = []
        for n, r in enumerate(rows):
            if n in tset or g >= len(r) or is_missing(r[g]):
                continue
            y = to_float(r[g].strip())
            if y is None:
                continue
            train.append((vectorize(r, specs), y))
        mean = sum(y for _, y in train) / len(train) if train else 0.0
        for n in targets:
            if train:
                p = predict(vectorize(rows[n], specs), train, specs)
            else:
                p = mean
            guesses.setdefault(str(n), {})[header[g]] = round(p, 6)

    for n in targets:
        for name, val in guesses[str(n)].items():
            print(f"Row {n}: estimated {name} = {val}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
