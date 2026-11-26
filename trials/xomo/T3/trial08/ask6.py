import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r and any(c.strip() for c in r)]
    return header, data


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def analyse(path, a, b):
    header, data = load(path)
    ignore = [h.endswith("X") for h in header]
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    inputs = [i for i, h in enumerate(header)
              if not ignore[i] and i not in goals and h[:1].isupper()]
    n = len(data)

    def val(r, i):
        if i >= len(data[r]):
            return None
        s = data[r][i].strip()
        return None if s == "?" else num(s)

    rng = {}
    for i in goals + inputs:
        vs = [val(r, i) for r in range(n)]
        vs = [v for v in vs if v is not None]
        rng[i] = (min(vs), max(vs)) if vs else (0, 1)

    def norm(v, i):
        lo, hi = rng[i]
        return 0.0 if hi == lo else (v - lo) / (hi - lo)

    def score(r):
        t = []
        for i in goals:
            v = val(r, i)
            if v is None:
                continue
            x = norm(v, i)
            t.append(x if header[i].endswith("-") else 1 - x)
        return sum(t) / len(t) if t else 0.5

    scores = [score(r) for r in range(n)]
    sa, sb = scores[a], scores[b]
    better = "a" if sa <= sb else "b"
    w, l = (a, b) if better == "a" else (b, a)

    reasons = []
    # goals where the winner is better
    for i in goals:
        vw, vl = val(w, i), val(l, i)
        if vw is None or vl is None:
            continue
        minimise = header[i].endswith("-")
        if (vw < vl) if minimise else (vw > vl):
            reasons.append((abs(norm(vw, i) - norm(vl, i)) + 1, i))
    # inputs that differ in the direction associated with a better score
    import numpy as np
    for i in inputs:
        vw, vl = val(w, i), val(l, i)
        if vw is None or vl is None or vw == vl:
            continue
        idx = [r for r in range(n) if val(r, i) is not None]
        if len(idx) < 3:
            continue
        x = np.array([norm(val(r, i), i) for r in idx])
        y = np.array([scores[r] for r in idx])
        if x.std() == 0 or y.std() == 0:
            continue
        c = float(np.corrcoef(x, y)[0, 1])
        d = norm(vw, i) - norm(vl, i)
        eff = -c * d  # positive if winner's value is associated with lower score
        if eff > 0:
            reasons.append((eff, i))
    goal_r = sorted([r for r in reasons if r[1] in goals], reverse=True)
    inp_r = sorted([r for r in reasons if r[1] not in goals], reverse=True)[:3]
    chosen = [i for _, i in goal_r] + [i for _, i in inp_r]

    names = {"a": a, "b": b}
    print(f"Plan {better.upper()} (row {names[better]}) is recommended over plan "
          f"{'B' if better == 'a' else 'A'}.")
    print(f"Overall normalised goal score (lower is better): "
          f"A={sa:.3f}, B={sb:.3f}")
    print("Reasons:")
    out = []
    for i in chosen:
        h = header[i]
        va, vb = data[a][i].strip(), data[b][i].strip()
        kind = "goal" if i in goals else "driver"
        print(f"- {h} ({kind}): plan A = {va}, plan B = {vb}")
        out.append({"column": h, "a": va, "b": vb})
    return better, out


def main():
    path = sys.argv[1]
    a = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    b = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    better, reasons = analyse(path, a, b)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
