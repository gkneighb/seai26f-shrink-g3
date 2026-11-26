import sys, json
from ezr import Tbl, csv, show

K = 5


def labelled(t, r):
    return all(r[y.at] != "?" for y in t.cols.y)


def strangeness(t):
    """For each costed plan, compare its goals with those of the K plans
    most similar in the independent columns (excluding itself). A big
    normalised gap means the numbers don't fit the plan."""
    ys = t.cols.y
    ids = [i for i, r in enumerate(t.rows) if labelled(t, r)]
    out = []
    for i in ids:
        row = t.rows[i]
        near = sorted((t.distx(row, t.rows[j]), j) for j in ids if j != i)[:K]
        if not near:
            continue
        ws = [1.0 / (d + 1e-6) for d, _ in near]
        tot = sum(ws)
        s = 0.0
        for y in ys:
            pred = sum(w * t.rows[j][y.at] for w, (_, j) in zip(ws, near)) / tot
            s += (y.norm(row[y.at]) - y.norm(pred)) ** 2
        out.append(((s / len(ys)) ** 0.5, i))
    return out


def main(path):
    t = Tbl(csv(path))
    scored = strangeness(t)
    ranked = sorted(scored, key=lambda a: (-a[0], a[1]))[:5]
    print("Plans whose goals (%s) least fit their inputs "
          "(gap to the %d most similar costed plans, higher = stranger):"
          % (", ".join(y.name for y in t.cols.y), K))
    for s, i in ranked:
        r = t.rows[i]
        print("row %d  strangeness=%s  %s" % (
            i, show(s),
            " ".join("%s=%s" % (y.name, show(r[y.at])) for y in t.cols.y)))
    print("RESULT " + json.dumps({"strange": [i for _, i in ranked]}))


if __name__ == "__main__":
    main(sys.argv[1])
