import sys
import json
from ask1 import load, goal_indices, to_num
from ask2 import input_columns, column_kinds, predict


def strangeness(header, data):
    gi = goal_indices(header)
    kinds = column_kinds(header, data, input_columns(header))
    complete = {}
    for r, row in enumerate(data):
        v = [to_num(row[i]) if i < len(row) else None for i in gi]
        if all(x is not None for x in v):
            complete[r] = v
    train = list(complete)
    if not train:
        return gi, {}, {}
    lo = [min(v[k] for v in complete.values()) for k in range(len(gi))]
    hi = [max(v[k] for v in complete.values()) for k in range(len(gi))]
    scores = {}
    detail = {}
    for r, v in complete.items():
        p = predict(header, data, r, train, kinds, gi)
        tot = 0.0
        det = {}
        for k, g in enumerate(gi):
            span = hi[k] - lo[k]
            e = abs(v[k] - p[header[g]]) / span if span else 0.0
            det[header[g]] = (v[k], p[header[g]])
            tot += e * e
        scores[r] = (tot / len(gi)) ** 0.5
        detail[r] = det
    return gi, scores, detail


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    gi, scores, detail = strangeness(header, data)
    order = sorted(scores, key=lambda r: (-scores[r], r))
    top = order[:5]
    print("Strangest plans: recorded goals differ most from what the "
          "most similar other plans suggest (normalised error)")
    for r in top:
        print("row %d strangeness=%.4f" % (r, scores[r]))
        for name, (a, p) in detail[r].items():
            print("   %s: recorded %s, expected about %s" % (name, a, p))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
