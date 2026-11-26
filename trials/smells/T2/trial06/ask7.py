import sys
import json

from ask1 import load, to_num


def pct_ranks(vals):
    idx = sorted((v, k) for k, v in enumerate(vals) if v is not None)
    out = [0.0] * len(vals)
    n = max(1, len(idx) - 1)
    for pos, (v, k) in enumerate(idx):
        out[k] = pos / n
    return out


def heuristic(header, rows):
    def col(name):
        if name not in header:
            return None
        i = header.index(name)
        return pct_ranks([to_num(r[i]) if i < len(r) else None for r in rows])

    def avg(names, invert=()):
        parts = []
        for nm in names:
            c = col(nm)
            if c is None:
                continue
            if nm in invert:
                c = [1 - x for x in c]
            parts.append(c)
        if not parts:
            return [0.0] * len(rows)
        return [sum(p[k] for p in parts) / len(parts) for k in range(len(rows))]

    lm = avg(["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method"])
    fe = avg(["ATFD_method", "FDP_method", "LAA_method", "CFNAMM_method"],
             invert=("LAA_method",))
    return [max(a, b) + 0.1 * (a + b) for a, b in zip(lm, fe)]


def main():
    header, rows = load(sys.argv[1])
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    sc = heuristic(header, rows)
    order = sorted(range(len(rows)), key=lambda k: (-sc[k], k))
    labelled = order[:6]
    flags = {}
    for k in labelled:
        s = 0.0
        for g in goals:
            v = to_num(rows[k][g]) if g < len(rows[k]) else None
            if v:
                s += v
        flags[k] = s
    pos = sorted([k for k in labelled if flags[k] > 0],
                 key=lambda k: (-flags[k], -sc[k]))
    neg = [k for k in labelled if flags[k] <= 0]
    rest = [k for k in order if k not in flags][:12]
    picks = (pos + rest + neg)[:12]
    print("Twelve methods to deep-review (best first):")
    for k in picks:
        tag = f"smell flags={flags[k]:.0f}" if k in flags else "heuristic only"
        print(f"row {k}: score={sc[k]:.3f} ({tag})")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
