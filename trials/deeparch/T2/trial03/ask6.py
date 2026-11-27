import json
import sys

from ask1 import load
from ask2 import to_float, build_model, predict
from ask5 import analyse

GOAL = "Aws-theano-"


def in_factor(f, cell):
    s = cell.strip()
    if s in ("?", ""):
        return None
    x = to_float(s)
    if "value" in f:
        v = f["value"]
        if isinstance(v, str):
            return s == v
        return x is not None and x == v
    return x is not None and f["lo"] <= x <= f["hi"]


def bill_of(i, header, rows, gi):
    s = rows[i][gi].strip() if gi < len(rows[i]) else "?"
    v = to_float(s) if s not in ("?", "") else None
    if v is not None:
        return v, False
    feats, train, targets, ranges = build_model(header, rows, gi)
    train = [t for t in train if t[0] != i]
    return predict(rows[i], rows, train, feats, ranges), True


def fallback_columns(header, rows, gi, a, b, limit=3):
    out = []
    for j, h in enumerate(header):
        if j == gi or h.endswith("X"):
            continue
        x, y = rows[a][j].strip(), rows[b][j].strip()
        if x == y or x in ("?", "") or y in ("?", ""):
            continue
        fx, fy = to_float(x), to_float(y)
        if fx is not None and fy is not None:
            nums = [to_float(r[j]) for r in rows if j < len(r)]
            nums = [n for n in nums if n is not None]
            rg = (max(nums) - min(nums)) if nums else 0
            d = abs(fx - fy) / rg if rg else 1.0
        else:
            d = 1.0
        out.append((d, h))
    out.sort(key=lambda t: -t[0])
    return [h for _, h in out[:limit]]


def main(argv):
    path = argv[1]
    a, b = int(argv[2]), int(argv[3])
    header, rows = load(path)
    gi = header.index(GOAL)
    va, ea = bill_of(a, header, rows, gi)
    vb, eb = bill_of(b, header, rows, gi)
    better = "a" if va <= vb else "b"
    good, bad = (a, b) if better == "a" else (b, a)
    print(f"Row a: bill {va:.6g}{' (estimated)' if ea else ''}")
    print(f"Row b: bill {vb:.6g}{' (estimated)' if eb else ''}")
    print(f"Launch row {better}: its bill is lower "
          f"({min(va, vb):.6g} vs {max(va, vb):.6g}, "
          f"saving {abs(va - vb):.6g}).")

    results, n, _, _, _ = analyse(path, None)
    cols = []
    for z, f, mi, mo, cnt in results:
        if z < 2:
            continue
        ib = in_factor(f, rows[bad][header.index(f["column"])])
        ig = in_factor(f, rows[good][header.index(f["column"])])
        if ib is True and ig is False:
            cols.append(f["column"])
            if "value" in f:
                desc = f"{f['column']} = {f['value']}"
            else:
                desc = f"{f['column']} in [{f['lo']}, {f['hi']}]"
            print(f"Reason: the costlier row has {desc}, a setting linked to "
                  f"higher bills (mean {mi:.6g} vs {mo:.6g} elsewhere, "
                  f"{cnt} runs, t={z:.1f}); the chosen row does not.")
    if not cols:
        cols = fallback_columns(header, rows, gi, a, b)
        if cols:
            print("No data-backed cost driver separates them; the largest "
                  "differences in settings are: " + ", ".join(cols))
    reasons = []
    for h in cols:
        j = header.index(h)
        reasons.append({"column": h, "a": rows[a][j].strip(), "b": rows[b][j].strip()})
    for r in reasons:
        print(f"  {r['column']}: a={r['a']}, b={r['b']}")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv)
