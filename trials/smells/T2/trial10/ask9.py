import sys
import json

from ask1 import load
from ask2 import to_num, GOALS


def feat_cols(rows):
    return [c for c in rows[0].keys()
            if c and c not in GOALS and c[-1] != "X" and c[-1] not in "+-"
            and c[0].isupper()]


def scale_info(vals):
    v = sorted(x for x in vals if x is not None)
    if len(v) < 2:
        return None
    med = v[len(v) // 2]
    dev = sorted(abs(x - med) for x in v)
    mad = dev[len(dev) // 2]
    if mad > 0:
        return med, 1.4826 * mad
    mean_dev = sum(dev) / len(dev)
    if mean_dev > 0:
        return med, 1.25 * mean_dev
    return None


def strangeness(rows):
    cols = feat_cols(rows)
    n = len(rows)
    total = [0.0] * n
    detail = [[] for _ in range(n)]
    for c in cols:
        vals = [to_num(r.get(c)) for r in rows]
        info = scale_info(vals)
        if info is None:
            # constant column: any deviation is strange
            present = [x for x in vals if x is not None]
            if not present:
                continue
            mode = max(set(present), key=present.count)
            for i, x in enumerate(vals):
                if x is not None and x != mode:
                    s = 3.0
                    total[i] += s
                    detail[i].append((s, c, x))
            continue
        med, sc = info
        for i, x in enumerate(vals):
            if x is None:
                continue
            z = abs(x - med) / sc
            s = min(z, 50.0)
            s = s ** 0.5 if s > 0 else 0.0
            total[i] += s
            if s > 0:
                detail[i].append((s, c, x))
    return total, detail


def main():
    rows = load(sys.argv[1])
    if not rows:
        print("No data.")
        print("RESULT " + json.dumps({"strange": []}))
        return
    total, detail = strangeness(rows)
    order = sorted(range(len(rows)), key=lambda i: -total[i])
    top = order[:5]
    print("Methods least like the rest of the codebase (robust deviation across all "
          "metric columns; goal labels ignored). Extreme profiles may be generated code:")
    for i in top:
        d = sorted(detail[i], key=lambda t: -t[0])[:4]
        txt = ", ".join(f"{c}={x:g}" for _, c, x in d)
        print(f"row {i}: strangeness={total[i]:.2f}; most unusual: {txt}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
