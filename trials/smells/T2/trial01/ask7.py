import sys
import json

from ask1 import load, to_num


def col(header, rows, name):
    if name not in header:
        return None
    i = header.index(name)
    return [to_num(r[i]) if i < len(r) else None for r in rows]


def zs(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return [0.0] * len(vals)
    m = sum(v) / len(v)
    s = (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5
    if s == 0:
        return [0.0] * len(vals)
    return [0.0 if x is None else max(-3.0, min(6.0, (x - m) / s)) for x in vals]


def combine(header, rows, terms):
    n = len(rows)
    tot = [0.0] * n
    for name, sign in terms:
        c = col(header, rows, name)
        if c is None:
            continue
        z = zs(c)
        for k in range(n):
            tot[k] += sign * z[k]
    return tot


def rank_rows(header, rows):
    # Goals are never read: ranking uses only code metrics.
    lm = combine(header, rows, [("LOC_method", 1.5), ("CYCLO_method", 1),
                                ("MAXNESTING_method", 1), ("NOLV_method", 0.5),
                                ("CM_method", 0.3)])
    fe = combine(header, rows, [("ATFD_method", 2), ("LAA_method", -1),
                                ("FDP_method", 0.5), ("CFNAMM_method", 0.5),
                                ("FANOUT_method", 0.3)])
    scores = [max(a / 4.0, b / 3.5) for a, b in zip(lm, fe)]
    order = sorted(range(len(rows)), key=lambda k: -scores[k])
    return order, scores


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    order, scores = rank_rows(header, rows)
    picks = order[:12]
    print("Twelve methods to deep-review (best first), ranked from code metrics only")
    print("(long-method signals: size, complexity, nesting; feature-envy signals: foreign data access):")
    for k in picks:
        print("row %d: score=%.2f" % (k, scores[k]))
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
