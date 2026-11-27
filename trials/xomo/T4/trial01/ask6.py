import sys
import json
import numpy as np

from ask1 import load, goal_indices, to_num, rank


def decide(header, data, a, b):
    gi, scored = rank(header, data)
    sc = {n: d for d, n, _ in scored}
    if a in sc and b in sc:
        better = "a" if sc[a] <= sc[b] else "b"
    elif a in sc:
        better = "a"
    elif b in sc:
        better = "b"
    else:
        better = "a"
    return gi, sc, better


def reasons(header, data, gi, sc, a, b, better, top=5):
    w, l = (a, b) if better == "a" else (b, a)  # winner, loser
    ids = list(sc.keys())
    y = np.array([sc[n] for n in ids], float)
    out = []
    gset = set(gi)
    for i, h in enumerate(header):
        if i in gset or h.endswith("X") or h.endswith("-") or h.endswith("+") or h == "DATA":
            continue
        if any(i >= len(data[n]) for n in (a, b)):
            continue
        va, vb = data[a][i].strip(), data[b][i].strip()
        if va == vb or va == "?" or vb == "?" or va == "" or vb == "":
            continue
        vw, vl = (va, vb) if better == "a" else (vb, va)
        support = 0.0
        if h[:1].isupper():
            xs = [(to_num(data[n][i]) if i < len(data[n]) else None) for n in ids]
            m = np.array([x is not None for x in xs])
            if m.sum() < 5:
                continue
            x = np.array([x for x in xs if x is not None], float)
            yy = y[m]
            sd = x.std()
            if sd == 0 or yy.std() == 0:
                continue
            c = float(np.corrcoef(x, yy)[0, 1])
            fw, fl = to_num(vw), to_num(vl)
            if fw is None or fl is None:
                continue
            support = c * (fl - fw) / sd
        else:
            vals = [data[n][i].strip() if i < len(data[n]) else "?" for n in ids]
            def mean(v):
                s = [y[k] for k, q in enumerate(vals) if q == v]
                return float(np.mean(s)) if s else None
            mw, ml = mean(vw), mean(vl)
            if mw is None or ml is None or y.std() == 0:
                continue
            support = (ml - mw) / y.std()
        if support > 0:
            out.append((support, h, data[a][i], data[b][i]))
    out.sort(key=lambda t: -t[0])
    return out[:top]


def main():
    header, data = load(sys.argv[1])
    nums = []
    for arg in sys.argv[2:]:
        for p in arg.replace(",", " ").split():
            try:
                nums.append(int(p))
            except ValueError:
                pass
    a, b = nums[0], nums[1]
    gi, sc, better = decide(header, data, a, b)
    print("Comparing plan A (row %d) with plan B (row %d)." % (a, b))
    for n, name in ((a, "A"), (b, "B")):
        vals = ", ".join("%s=%s" % (header[i], data[n][i].strip()) for i in gi if i < len(data[n]))
        extra = " closeness-to-ideal score %.4f (lower is better)" % sc[n] if n in sc else ""
        print("  Plan %s: %s;%s" % (name, vals, extra))
    rs = reasons(header, data, gi, sc, a, b, better)
    win = "A" if better == "a" else "B"
    print("Plan %s is the better plan, being closer to the ideal on effort, months, defects and risk together." % win)
    print("Settings that differ and that, across all plans in the data, go with better results:")
    res = []
    for s, h, va, vb in rs:
        print("  %s: plan A has %s, plan B has %s" % (h, va.strip(), vb.strip()))
        res.append({"column": h, "a": va.strip(), "b": vb.strip()})
    print("RESULT " + json.dumps({"better": better, "reasons": res}))


if __name__ == "__main__":
    main()
