import sys
import io
import json
import contextlib

from ask1 import to_num
from ask2 import build, column_info, predict
import ask5


def get_bill(rows, i, gi, feats, info, known):
    r = rows[i]
    v = to_num(r[gi]) if gi < len(r) else None
    if v is not None:
        return v, False
    train = [(rows[j], b) for j, b in known if j != i]
    fb = sorted(b for _, b in train)[len(train) // 2] if train else 0.0
    return predict(r, train, feats, info, fb), True


def in_factor(f, s):
    s = s.strip()
    if s in ("?", ""):
        return False
    v = to_num(s)
    if "value" in f:
        fv = f["value"]
        if isinstance(fv, (int, float)) and v is not None:
            return v == fv
        return s == str(fv)
    if v is None:
        return False
    return f["lo"] <= v <= f["hi"]


def get_factors(path):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ask5.run(path)
    out = []
    for line in buf.getvalue().splitlines():
        if line.startswith("RESULT "):
            try:
                out = json.loads(line[7:]).get("factors", [])
            except ValueError:
                pass
    return out


def run(path, a, b):
    header, rows, gi, feats = build(path)
    info = column_info(rows, feats)
    known = []
    for i, r in enumerate(rows):
        v = to_num(r[gi]) if gi < len(r) else None
        if v is not None:
            known.append((i, v))
    ba, est_a = get_bill(rows, a, gi, feats, info, known)
    bb, est_b = get_bill(rows, b, gi, feats, info, known)
    better, worse = (a, b) if ba <= bb else (b, a)
    label = {a: "a", b: "b"}
    print("Row a (%d): training bill %.6g%s" % (a, ba, " (estimated)" if est_a else ""))
    print("Row b (%d): training bill %.6g%s" % (b, bb, " (estimated)" if est_b else ""))
    print("Launch row %s: it is the cheaper config (%.6g vs %.6g, %.1f%% less)."
          % (label[better], min(ba, bb), max(ba, bb),
             100.0 * (max(ba, bb) - min(ba, bb)) / max(abs(max(ba, bb)), 1e-12)))

    reasons = []
    used = set()

    def val(i, k):
        return rows[i][k].strip() if k < len(rows[i]) else "?"

    factors = get_factors(path)
    for f in factors:
        name = f["column"]
        if name not in header:
            continue
        k = header.index(name)
        if k in used or k == gi:
            continue
        va, vb = val(a, k), val(b, k)
        if va == vb:
            continue
        if in_factor(f, val(worse, k)) and not in_factor(f, val(better, k)):
            used.add(k)
            reasons.append({"column": name, "a": va, "b": vb})
            print("  %s: worse row has %s, which is in the expensive zone of the data; "
                  "better row has %s." % (name, val(worse, k), val(better, k)))

    if not reasons:
        diffs = []
        for k in feats:
            if header[k].endswith("X"):
                continue
            va, vb = val(a, k), val(b, k)
            if va == vb or va in ("?", "") or vb in ("?", ""):
                continue
            kind, lo, rng = info[k]
            if kind == "num":
                fa, fb = to_num(va), to_num(vb)
                if fa is None or fb is None:
                    continue
                d = abs(fa - fb) / rng
            else:
                d = 1.0
            diffs.append((d, k))
        diffs.sort(reverse=True)
        for d, k in diffs[:3]:
            reasons.append({"column": header[k], "a": val(a, k), "b": val(b, k)})
            print("  %s differs: a=%s, b=%s" % (header[k], val(a, k), val(b, k)))

    print("RESULT " + json.dumps({"better": label[better], "reasons": reasons}))


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()
