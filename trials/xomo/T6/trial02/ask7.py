import sys, json
from ezr import Tbl, csv, srand, rand


def load(path):
    return Tbl(csv(path))


def pred(t, i, lab, k=3):
    near = sorted((t.distx(t.rows[i], t.rows[j]), j) for j in lab)[:k]
    ws = [1.0 / (d + 1e-3) for d, _ in near]
    return sum(w * lab[j] for w, (_, j) in zip(ws, near)) / sum(ws)


def choose(t, cand, budget=12, look=8, seed0=4):
    srand(1234567891)
    lab = {}                      # row index -> d2h (goals looked at)

    def look_at(i):
        lab[i] = t.disty(t.rows[i])

    first = cand[rand(len(cand)) - 1]
    look_at(first)
    while len(lab) < min(seed0, look, len(cand)):   # spread out
        best = max((i for i in cand if i not in lab),
                   key=lambda i: min(t.distx(t.rows[i], t.rows[j]) for j in lab))
        look_at(best)
    while len(lab) < min(look, budget, len(cand)):  # exploit
        rest = [i for i in cand if i not in lab]
        if not rest:
            break
        look_at(min(rest, key=lambda i: pred(t, i, lab)))
    score = {i: (lab[i] if i in lab else pred(t, i, lab)) for i in cand}
    picks = sorted(cand, key=lambda i: (score[i], i))[:12]
    return list(lab), picks, score


def main(argv):
    t = load(argv[1])
    cand = ([int(a) for a in argv[2:] if 0 <= int(a) < len(t.rows)]
            if len(argv) > 2 else list(range(len(t.rows))))
    labelled, picks, score = choose(t, cand)
    print("Send these %d plans for full cost review (best first):" % len(picks))
    for i in picks:
        tag = "costed" if i in labelled else "predicted"
        print("row %d  d2h~%.4f (%s)" % (i, score[i], tag))
    print("Goals were looked at for only %d rows: %s" % (len(labelled), labelled))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv)
