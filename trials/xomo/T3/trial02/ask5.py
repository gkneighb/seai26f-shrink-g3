import sys, csv, json, math
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r]
    return header, data


def roles(header):
    info = []
    for i, h in enumerate(header):
        if h.endswith("X") and h[:-1] != "":
            continue
        isnum = h[0].isupper()
        goal = h[-1] in "+-"
        info.append((i, h, isnum, goal, h[-1] if goal else ""))
    return info


def tonum(v):
    try:
        return float(v)
    except Exception:
        return float("nan")


def bad_mask(header, data, info, frac=0.25):
    n = len(data)
    total = np.zeros(n)
    for i, h, isnum, goal, sign in info:
        if not goal:
            continue
        v = np.array([tonum(r[i]) if i < len(r) else np.nan for r in data])
        if sign == "+":
            v = -v
        ok = ~np.isnan(v)
        ranks = np.zeros(n)
        if ok.sum() > 1:
            order = v[ok].argsort().argsort()
            ranks[ok] = order / (ok.sum() - 1)
        total += ranks
    cut = np.quantile(total, 1 - frac)
    bad = total >= cut
    return bad, total


def best_range(vals, bad):
    n = len(bad)
    base = bad.mean()
    ok = ~np.isnan(vals)
    uniq = np.unique(vals[ok])
    if len(uniq) < 2:
        return None
    if len(uniq) > 12:
        cands = np.unique(np.quantile(vals[ok], np.linspace(0, 1, 11)))
    else:
        cands = uniq
    best = None
    for a in range(len(cands)):
        for b in range(a, len(cands)):
            lo, hi = cands[a], cands[b]
            if a == 0 and b == len(cands) - 1:
                continue
            m = ok & (vals >= lo) & (vals <= hi)
            k = m.sum()
            if k < max(5, 0.05 * n):
                continue
            p = bad[m].mean()
            score = (p - base) * math.sqrt(k / n)
            if best is None or score > best[0]:
                best = (score, lo, hi, p)
    return best


def analyse(path, rows_req):
    header, data = load(path)
    info = roles(header)
    bad, total = bad_mask(header, data, info)
    base = bad.mean()
    print(f"{len(data)} plans; {bad.sum()} labelled bad (worst 25% on combined rank of effort, months, defects, risk).")
    found = []
    for i, h, isnum, goal, sign in info:
        if goal:
            continue
        col = [r[i] if i < len(r) else "?" for r in data]
        if isnum:
            vals = np.array([tonum(x) for x in col])
            b = best_range(vals, bad)
            if b and b[0] > 0:
                found.append((b[0], {"column": h, "lo": float(b[1]), "hi": float(b[2])}, b[3]))
        else:
            arr = np.array(col)
            for u in set(col):
                if u == "?":
                    continue
                m = arr == u
                if m.sum() < max(5, 0.05 * len(data)):
                    continue
                p = bad[m].mean()
                s = (p - base) * math.sqrt(m.sum() / len(data))
                if s > 0:
                    found.append((s, {"column": h, "value": u}, p))
    found.sort(key=lambda x: -x[0])
    factors = []
    print("Bad plans have in common (share of bad among plans with this property vs base %.2f):" % base)
    for s, f, p in found[:6]:
        factors.append(f)
        if "lo" in f:
            desc = f"{f['column']} in [{f['lo']}, {f['hi']}]"
        else:
            desc = f"{f['column']} = {f['value']}"
        print(f"  {desc}: {p:.2f} bad")
    for r in rows_req:
        if 0 <= r < len(data):
            print(f"row {r}: {'bad' if bad[r] else 'ok'} (score {total[r]:.2f})")
    print("RESULT " + json.dumps({"factors": factors}))


def main():
    path = sys.argv[1]
    rows_req = []
    for a in sys.argv[2:]:
        try:
            rows_req.append(int(a))
        except ValueError:
            pass
    analyse(path, rows_req)


if __name__ == "__main__":
    main()
