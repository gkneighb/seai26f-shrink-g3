import sys, json
from ezr import csv

X_UP = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
        "ATFD_method", "FDP_method", "CFNAMM_method", "CINT_method",
        "FANOUT_method", "CDISP_method"]
X_DOWN = ["LAA_method"]


def pct(vals):
    """percentile rank of each value (ties share average rank)."""
    idx = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    n = max(1, len(vals) - 1)
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and vals[idx[j + 1]] == vals[idx[i]]:
            j += 1
        r = (i + j) / 2 / n
        for k in range(i, j + 1):
            out[idx[k]] = r
        i = j + 1
    return out


def num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0


def prior(rows, names):
    n = len(rows)
    score = [0.0] * n
    cols = [(names.index(c), 1) for c in X_UP if c in names] + \
           [(names.index(c), -1) for c in X_DOWN if c in names]
    for at, s in cols:
        p = pct([num(r[at]) for r in rows])
        for i in range(n):
            score[i] += p[i] if s > 0 else 1 - p[i]
    return [x / max(1, len(cols)) for x in score]


def main(file):
    data = list(csv(file))
    names, rows = data[0], data[1:]
    ys = [names.index("Is_LM+"), names.index("Is_FE+")]
    truth = {}          # goals, touched only via look()
    labelled = []

    def look(i):
        if i not in truth:
            truth[i] = sum(num(rows[i][a]) for a in ys)
            labelled.append(i)
        return truth[i]

    sc = prior(rows, names)
    order = sorted(range(len(rows)), key=lambda i: -sc[i])
    for i in order[:12]:
        look(i)
    pos = sorted([i for i in labelled if truth[i] > 0],
                 key=lambda i: (-truth[i], -sc[i]))
    rest = [i for i in order if i not in truth]
    zero = [i for i in labelled if truth[i] <= 0]
    picks = (pos + rest + zero)[:12]

    print("Twelve methods to deep-review (row numbers, worst first):")
    for i in picks:
        tag = "labelled, smell score %s" % truth[i] if i in truth else "predicted"
        print("  row %d  prior=%.3f  %s" % (i, sc[i], tag))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
