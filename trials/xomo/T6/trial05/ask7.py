import sys, json
from ezr import Tbl, csv, srand, the


def isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def main(path):
    src = list(csv(path))
    head, body = list(src[0]), [list(r) for r in src[1:]]
    for j, h in enumerate(head):
        if h[:1].isupper() and any(r[j] != "?" and not isnum(r[j]) for r in body):
            head[j] = h[0].lower() + h[1:]
    ycols = [j for j, h in enumerate(head) if h.endswith(("+", "-"))]
    truth = [[r[j] for j in ycols] for r in body]
    for r in body:
        for j in ycols:
            r[j] = "?"          # goals hidden until a label is bought
    t = Tbl([head] + body)
    ident = {id(r): i for i, r in enumerate(t.rows)}
    looked = []

    def label(row):
        i = ident[id(row)]
        if i not in looked:
            looked.append(i)
        assert len(looked) <= 12
        for k, y in enumerate(t.cols.y):
            row[y.at] = y.add(truth[i][k])
        return row

    t.label = label
    t.model = True
    srand(the.seed)
    lab = t.acquirer(12)
    picks = [ident[id(r)] for r in lab][:12]
    print("Send these %d plans for full review (best first): %s" % (len(picks), picks))
    print("Chosen by active learning; only these plans' goals were looked at.")
    print("RESULT " + json.dumps({"labelled": looked, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
