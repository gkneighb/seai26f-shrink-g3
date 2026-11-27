import sys, json
from ezr import Tbl, csv


def load(path):
    t = Tbl(csv(path))
    return t


def num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else (1 if v is True else 0)


def rank(t, candidates):
    names = t.cols.names
    idx = {n: i for i, n in enumerate(names)}
    tie = [idx[n] for n in ("LOC_method", "CYCLO_method", "ATFD_method") if n in idx]

    def key(i):
        r = t.rows[i]
        d = t.disty(r)  # 0 = both smells present
        extra = sum(num(r[j]) for j in tie)
        return (d, -extra, i)

    return sorted(candidates, key=key)


def main():
    path = sys.argv[1]
    t = load(path)
    if len(sys.argv) > 2:
        cands = [int(a) for a in sys.argv[2:] if a.strip().lstrip("-").isdigit()]
        cands = [c for c in cands if 0 <= c < len(t.rows)]
    else:
        cands = list(range(len(t.rows)))
    top = rank(t, cands)[:5]
    print("Smelliest methods (row numbers, best first):")
    for i in top:
        r = t.rows[i]
        print(" row %d: %s" % (i, {c.name: r[c.at] for c in t.cols.y}))
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
