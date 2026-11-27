import sys, json
from ezr import csv


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def main(path, picks):
    src = list(csv(path))
    names, rows = src[0], src[1:]
    gi = names.index("Aws-theano-")
    xs = [i for i, n in enumerate(names)
          if i != gi and not n.endswith(("+", "-", "X"))]
    lo = {}
    hi = {}
    known = []   # (row, y) of prior labelled rows
    ys = []
    flagged = []
    warm = 8
    k = 5

    def dist(a, b):
        d = 0.0
        for c in xs:
            u, v = a[c], b[c]
            if u == "?" or v == "?":
                d += 1
            elif is_num(u) and is_num(v):
                r = hi[c] - lo[c]
                d += (abs(u - v) / r) ** 2 if r > 0 else 0
            else:
                d += 0 if u == v else 1
        return d ** 0.5

    for idx, row in enumerate(rows):
        if len(known) >= warm:
            near = sorted(known, key=lambda t: dist(row, t[0]))[:k]
            ws = [(1.0 / (dist(row, r) + 1e-3), y) for r, y in near]
            tot = sum(w for w, _ in ws)
            pred = sum(w * y for w, y in ws) / tot
            s = sorted(ys)
            thr = s[max(0, int(len(s) * 0.25) - 1)] if len(s) >= 4 else s[0]
            thr = s[int(len(s) * 0.25)] if len(s) >= 4 else s[0]
            if pred <= thr:
                flagged.append(idx)
        # now the row's goals are seen
        for c in xs:
            v = row[c]
            if is_num(v):
                lo[c] = min(lo.get(c, v), v)
                hi[c] = max(hi.get(c, v), v)
        y = row[gi]
        if is_num(y):
            known.append((row, y))
            ys.append(y)
    print("Flagged %d of %d queued configs as likely cheap (predicted bill in "
          "lowest quarter of bills seen so far):" % (len(flagged), len(rows)))
    print("rows: " + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
