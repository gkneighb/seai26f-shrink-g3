import csv
import json
import math
import sys


def to_num(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        low = v.lower()
        if low in ("true", "yes"):
            return 1.0
        if low in ("false", "no"):
            return 0.0
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def main():
    path = sys.argv[1]
    extra = set()
    for a in sys.argv[2:]:
        try:
            extra.add(int(a))
        except ValueError:
            pass
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    gnames = [header[i] for i in goals]

    data = [[to_num(r[i]) if i < len(r) else None for i in feats] for r in rows]
    gvals = [[to_num(r[i]) if i < len(r) else None for i in goals] for r in rows]

    targets = []
    train = []
    for idx, g in enumerate(gvals):
        if all(x is None for x in g) or idx in extra:
            targets.append(idx)
        else:
            train.append(idx)

    nf = len(feats)
    lo = [math.inf] * nf
    hi = [-math.inf] * nf
    sums = [0.0] * nf
    cnt = [0] * nf
    for d in data:
        for j, v in enumerate(d):
            if v is not None:
                lo[j] = min(lo[j], v)
                hi[j] = max(hi[j], v)
                sums[j] += v
                cnt[j] += 1
    norm = []
    for d in data:
        row = []
        for j, v in enumerate(d):
            if v is None:
                v = sums[j] / cnt[j] if cnt[j] else 0.0
            span = hi[j] - lo[j]
            row.append((v - lo[j]) / span if span > 0 else 0.0)
        norm.append(row)

    k = 7
    guesses = {}
    for t in targets:
        dists = []
        x = norm[t]
        for i in train:
            y = norm[i]
            dists.append((sum((a - b) ** 2 for a, b in zip(x, y)), i))
        dists.sort(key=lambda z: z[0])
        nb = dists[:k]
        out = {}
        for gi, name in enumerate(gnames):
            num = den = 0.0
            for d2, i in nb:
                v = gvals[i][gi]
                if v is None:
                    continue
                w = 1.0 / (math.sqrt(d2) + 1e-6)
                num += w * v
                den += w
            p = num / den if den else 0.0
            out[name] = 1 if p >= 0.5 else 0
        guesses[str(t)] = out

    print("Guesses (1 = smell predicted) from k-nearest-neighbour on %d labelled methods:" % len(train))
    for t, g in guesses.items():
        lm = g.get("Is_LM+")
        fe = g.get("Is_FE+")
        if lm and fe:
            verdict = "both long method and feature envy"
        elif lm:
            verdict = "long method"
        elif fe:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print("row %s: %s" % (t, verdict))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
