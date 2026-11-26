import sys
import json
import math
import statistics

from ask1 import load, to_num

GOAL = "Aws-theano-"


def run(path, subset=None, k=5, warmup=12):
    header, rows = load(path)
    gi = header.index(GOAL) if GOAL in header else len(header) - 1
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    fi = [i for i in range(len(header)) if i != gi and i not in ignore]
    feats = [[to_num(r[i]) if i < len(r) else None for i in fi] for r in rows]
    goals = [to_num(r[gi]) if gi < len(r) else None for r in rows]
    flagged = []
    known = []
    for n in range(len(rows)):
        if subset is not None and n not in subset:
            continue
        if len(known) >= warmup:
            # scale from rows seen so far (including this one's features)
            sds = []
            for j in range(len(fi)):
                col = [feats[m][j] for m in range(n + 1) if feats[m][j] is not None]
                sd = statistics.pstdev(col) if len(col) > 1 else 0.0
                sds.append(sd if sd > 0 else 1.0)
            ds = []
            x = feats[n]
            for m in known:
                y = feats[m]
                s = 0.0
                c = 0
                for j in range(len(fi)):
                    if x[j] is None or y[j] is None:
                        continue
                    d = (x[j] - y[j]) / sds[j]
                    s += d * d
                    c += 1
                if c:
                    ds.append((math.sqrt(s / c), m))
            if ds:
                ds.sort()
                ds = ds[:k]
                ws = [1.0 / (d + 1e-6) for d, _ in ds]
                pred = sum(w * goals[m] for w, (_, m) in zip(ws, ds)) / sum(ws)
                thr = statistics.quantiles([goals[m] for m in known], n=4)[0]
                if pred <= thr:
                    flagged.append(n)
        if goals[n] is not None:
            known.append(n)
    return flagged


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    flagged = run(sys.argv[1], subset)
    print("Configs flagged as likely cheap (predicted to land in the cheapest quarter, "
          "using only earlier rows' bills):")
    print("  " + (", ".join(str(n) for n in flagged) if flagged else "none"))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
