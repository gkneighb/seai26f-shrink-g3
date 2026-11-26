import sys, json
from ezr import csv, Tbl


def load(path):
    src = csv(path)
    header = next(src)
    raw = list(src)
    ys = [i for i, n in enumerate(header) if n.endswith(("+", "-"))]
    hidden = []
    for r in raw:
        h = list(r)
        for a in ys:
            h[a] = "?"
        hidden.append(h)
    return header, raw, hidden, ys


def main(path):
    header, raw, hidden, ys = load(path)
    t = Tbl([header] + hidden)
    names = header
    idx = [names.index(n) for n in
           ("ATFD_method", "LOC_method", "CYCLO_method", "FDP_method",
            "MAXNESTING_method", "CC_method", "NOLV_method",
            "FANOUT_method", "CFNAMM_method") if n in names]
    wts = {"ATFD_method": 2, "FDP_method": 2, "LOC_method": 1.5,
           "CYCLO_method": 1.5}

    def score(r):
        s = 0.0
        for j in idx:
            v = r[j]
            if v == "?":
                continue
            n = t.cols.all[j].norm(v)
            if n != "?":
                s += n * wts.get(names[j], 1)
        return s

    ranked = sorted(range(len(t.rows)), key=lambda i: (-score(t.rows[i]), i))
    cand = ranked[:12]
    labelled = list(cand)
    truth = {}
    for i in labelled:
        truth[i] = sum(raw[i][a] for a in ys if raw[i][a] != "?")
    pos = {i: k for k, i in enumerate(cand)}
    picks = sorted(cand, key=lambda i: (-truth[i], pos[i]))
    print("Twelve methods to deep-review, worst first (row numbers from 0):")
    for i in picks:
        print("row", i, "smell flags found:", truth[i])
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
