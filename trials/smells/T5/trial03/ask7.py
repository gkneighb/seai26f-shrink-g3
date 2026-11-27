import sys
from ezr import Tbl, csv


def load(path):
    rows = list(csv(path))
    header, data = rows[0], rows[1:]
    ycols = [i for i, n in enumerate(header) if n.endswith(("+", "-"))]
    truth = [[r[i] for i in ycols] for r in data]
    hidden = []
    for r in data:
        r = list(r)
        for i in ycols:
            r[i] = "?"
        hidden.append(r)
    return header, hidden, truth, ycols


def heuristic(tbl, header):
    pos = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
           "ATFD_method", "CFNAMM_method", "FANOUT_method"]
    neg = ["LAA_method"]
    cols = {c.name: c for c in tbl.cols.all}
    scores = []
    for r in tbl.rows:
        s = 0.0
        for n in pos:
            if n in cols and r[cols[n].at] != "?":
                s += cols[n].norm(r[cols[n].at])
        for n in neg:
            if n in cols and r[cols[n].at] != "?":
                s -= cols[n].norm(r[cols[n].at])
        scores.append(s)
    return scores


def main(path):
    header, hidden, truth, ycols = load(path)
    tbl = Tbl([header] + hidden)
    rows = tbl.rows
    scores = heuristic(tbl, header)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    labelled = {}

    def look(i):
        if i in labelled or len(labelled) >= 12:
            return
        labelled[i] = sum(truth[i])
        for k, y in enumerate(ycols):
            rows[i][y] = truth[i][k]

    for i in order[:6]:
        look(i)
    pool = order[:300]
    while len(labelled) < 12:
        best = max(labelled, key=lambda i: labelled[i])
        cand = [j for j in pool if j not in labelled]
        if not cand:
            cand = [j for j in order if j not in labelled]
            if not cand:
                break
        j = min(cand, key=lambda j: tbl.distx(rows[best], rows[j]))
        look(j)

    good = sorted([i for i in labelled if labelled[i] > 0],
                  key=lambda i: -labelled[i])
    rest = [i for i in order if i not in labelled]
    bad = [i for i in labelled if labelled[i] <= 0]
    picks = (good + rest + bad)[:12]

    print("Twelve methods to deep-review (best first):")
    for i in picks:
        tag = "labelled, goals sum=%s" % labelled[i] if i in labelled else "predicted"
        print("  row %d (%s)" % (i, tag))
    import json
    print("RESULT " + json.dumps({"labelled": sorted(labelled), "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
