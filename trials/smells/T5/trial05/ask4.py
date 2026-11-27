import sys, json
from ezr import csv, Tbl, Tree

def score_loss(lm, fe):
    f = lambda v: v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0
    return 1 - (f(lm) + f(fe)) / 2

def run(path):
    src = csv(path)
    header = next(src)
    tbl = Tbl([header])
    lm_at = header.index("Is_LM+")
    fe_at = header.index("Is_FE+")
    Y = lambda r: score_loss(r[lm_at], r[fe_at])
    past, flagged = [], []
    tree, thresh, mean = None, None, None
    last_fit = 0
    for n, row in enumerate(src):
        # decide before seeing goals
        if tree is not None:
            p = tree.leaf(tbl, row)
            if p <= thresh and p < mean:
                flagged.append(n)
        past.append(row)
        k = len(past)
        gap = 25 if k < 400 else 100
        if k >= 20 and k - last_fit >= gap:
            last_fit = k
            try:
                t = Tree(tbl, past, Y)
                preds = sorted(t.leaf(tbl, r) for r in past)
                thresh = preds[max(0, len(preds) // 4 - 1)]
                mean = sum(preds) / len(preds)
                tree = t
            except Exception:
                pass
    print("rows seen:", len(past), "flagged:", len(flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))

if __name__ == "__main__":
    run(sys.argv[1])
