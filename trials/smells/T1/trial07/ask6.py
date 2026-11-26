import csv
import sys


def is_num(s):
    try:
        float(s)
        return True
    except (ValueError, TypeError):
        return False


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def roles(header):
    goals, feats = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            feats.append(i)
    return goals, feats


def goal_score(row, header, goals):
    total = 0.0
    for i in goals:
        v = row[i].strip()
        if not is_num(v):
            continue
        x = float(v)
        total += x if header[i].endswith("+") else -x
    return total


def analyse(header, rows, a, b):
    goals, feats = roles(header)
    ra, rb = rows[a], rows[b]
    sa, sb = goal_score(ra, header, goals), goal_score(rb, header, goals)
    better = "a" if sa >= sb else "b"

    diffs = []
    for i in feats:
        va, vb = ra[i].strip(), rb[i].strip()
        if not (is_num(va) and is_num(vb)):
            continue
        col = [float(r[i]) for r in rows if i < len(r) and is_num(r[i].strip())]
        rng = (max(col) - min(col)) if col else 0
        d = abs(float(va) - float(vb))
        if d == 0:
            continue
        diffs.append((d / rng if rng else d, i))
    diffs.sort(key=lambda t: -t[0])
    top = diffs[:5]

    print(f"Row a={a}: " + ", ".join(f"{header[i]}={ra[i]}" for i in goals))
    print(f"Row b={b}: " + ", ".join(f"{header[i]}={rb[i]}" for i in goals))
    print(f"Row {better} is better: it shows more of the smells (Is_LM+, Is_FE+) the client wants to find.")
    print("Main measurements that differ between the two methods (what the author can act on):")
    reasons = []
    for _, i in top:
        print(f"  {header[i]}: a={ra[i]}, b={rb[i]}")
        reasons.append({"column": header[i], "a": ra[i], "b": rb[i]})
    return better, reasons


def main():
    import json
    path = sys.argv[1]
    header, rows = load(path)
    if len(sys.argv) < 4:
        print(f"{len(rows)} rows loaded; give two row numbers to compare.")
        return
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, reasons = analyse(header, rows, a, b)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
