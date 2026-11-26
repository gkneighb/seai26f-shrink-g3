import sys, json
from ezr import csv, Tbl, shuffle, srand, the


def load(path, only=None):
    src = list(csv(path))
    header, data = src[0], src[1:]
    tbl = Tbl([header])
    ys = [c.at for c in tbl.cols.y]
    truth = {}
    rows = []
    for n, r in enumerate(data):
        if only is not None and n not in only:
            continue
        r = list(r)
        truth[n] = [r[a] for a in ys]
        for a in ys:
            r[a] = "?"          # goals are hidden until labelled
        tbl.add(r)
        rows.append((n, tbl.rows[-1]))
    return tbl, rows, truth, ys


def run(path, only=None, budget=12):
    srand(the.seed)
    tbl, rows, truth, ys = load(path, only)
    ycols = tbl.cols.y
    labelled = []   # (index, row)
    seen = set()

    def label(n, r):
        for y, v in zip(ycols, truth[n]):
            r[y.at] = y.add(v)
        labelled.append((n, r))
        seen.add(n)

    order = shuffle(list(range(len(rows))))
    budget = min(budget, len(rows))
    for k in order[:min(4, budget)]:
        label(*rows[k])

    def score(r, best, worst):
        b = min(tbl.distx(r, x) for _, x in best)
        w = min(tbl.distx(r, x) for _, x in worst)
        return b - w

    while len(labelled) < budget:
        srt = sorted(labelled, key=lambda p: tbl.disty(p[1]))
        best, worst = srt[:3], srt[-3:]
        cand = [(score(r, best, worst), n, r) for n, r in rows if n not in seen]
        if not cand:
            break
        cand.sort(key=lambda t: t[0])
        label(cand[0][1], cand[0][2])

    srt = sorted(labelled, key=lambda p: tbl.disty(p[1]))
    picks = [n for n, _ in srt]
    if len(picks) < 12:
        best, worst = srt[:3], srt[-3:]
        rest = sorted(((score(r, best, worst), n) for n, r in rows if n not in seen))
        picks += [n for _, n in rest[:12 - len(picks)]]
    return [n for n, _ in labelled], picks


def main():
    path = sys.argv[1]
    only = {int(a) for a in sys.argv[2:]} or None
    lab, picks = run(path, only)
    print("Send these %d plans for full cost review (best first): %s"
          % (len(picks), picks))
    print("RESULT " + json.dumps({"labelled": lab, "picks": picks}))


if __name__ == "__main__":
    main()
