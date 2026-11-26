import sys
import json

from ask1 import load, num


def fnum(v):
    x = num(v)
    if x is not None:
        return x
    s = (v or "").strip().lower()
    if s in ("true", "yes"):
        return 1.0
    if s in ("false", "no"):
        return 0.0
    return None


def setup(header):
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if h[:1].isupper() and not h.endswith("X") and i not in goals]
    return goals, feats


def is_missing(r, goals):
    return all(i >= len(r) or r[i].strip() == "?" or r[i].strip() == "" for i in goals)


def is_labeled(r, goals):
    return all(i < len(r) and num(r[i]) is not None for i in goals)


def guess(path, subset=None):
    header, rows = load(path)
    goals, feats = setup(header)
    targets = [n for n, r in enumerate(rows) if is_missing(r, goals)]
    if not targets and subset:
        targets = [s for s in subset if 0 <= s < len(rows)]
    tset = set(targets)
    train = [n for n, r in enumerate(rows) if n not in tset and is_labeled(r, goals)]

    lo, hi, mean = {}, {}, {}
    for i in feats:
        vals = [fnum(rows[n][i]) for n in train if i < len(rows[n])]
        vals = [v for v in vals if v is not None]
        if vals:
            lo[i], hi[i] = min(vals), max(vals)
            mean[i] = sum(vals) / len(vals)
        else:
            lo[i], hi[i], mean[i] = 0.0, 1.0, 0.0

    def vec(r):
        out = []
        for i in feats:
            v = fnum(r[i]) if i < len(r) else None
            if v is None:
                v = mean[i]
            span = hi[i] - lo[i]
            out.append((v - lo[i]) / span if span > 0 else 0.0)
        return out

    tv = [(n, vec(rows[n])) for n in train]
    k = 7
    guesses = {}
    for t in targets:
        v = vec(rows[t])
        res = {}
        if tv:
            dists = sorted(
                (sum((a - b) ** 2 for a, b in zip(v, w)), n) for n, w in tv)[:k]
            for g in goals:
                wsum = tot = 0.0
                for d, n in dists:
                    wt = 1.0 / (1e-6 + d ** 0.5)
                    tot += wt
                    wsum += wt * (num(rows[n][g]) or 0.0)
                res[header[g]] = 1 if tot and wsum / tot >= 0.5 else 0
        else:
            for g in goals:
                res[header[g]] = 0
        guesses[str(t)] = res
    return guesses


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = []
        for a in sys.argv[2:]:
            for part in a.replace(",", " ").split():
                try:
                    subset.append(int(part))
                except ValueError:
                    pass
    guesses = guess(sys.argv[1], subset)
    print("Guesses per new method (1 = has the smell): Is_LM+ = long method, "
          "Is_FE+ = feature envy; both 1 means both.")
    for n, res in guesses.items():
        lm = res.get("Is_LM+", 0)
        fe = res.get("Is_FE+", 0)
        if lm and fe:
            verdict = "both"
        elif lm:
            verdict = "long method"
        elif fe:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print(f"row {n}: {verdict}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
