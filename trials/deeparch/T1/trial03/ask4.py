import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def roles(header):
    goal = None
    feats = []
    for i, name in enumerate(header):
        if name.endswith("X"):
            continue
        if name.endswith("-") or name.endswith("+"):
            if goal is None and name[:1].isupper():
                goal = i
            continue
        feats.append(i)
    return feats, goal


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def run(path):
    header, rows = load(path)
    feats, goal = roles(header)
    flagged = []
    seen = []  # goals seen
    stats = {i: {} for i in feats}  # feature -> value -> [sum, count]
    warmup = 12
    k = 3.0  # shrinkage
    for n, row in enumerate(rows):
        row = row + ["?"] * (len(header) - len(row))
        if len(seen) >= warmup:
            g = sum(seen) / len(seen)
            devs = []
            for i in feats:
                v = row[i]
                if v == "?":
                    continue
                s = stats[i].get(v)
                if s and s[1] > 0:
                    m = s[0] / s[1]
                    devs.append((m - g) * s[1] / (s[1] + k))
            pred = g + (sum(devs) / len(devs) * 1.5 if devs else 0.0)
            srt = sorted(seen)
            thr = srt[int(0.25 * (len(srt) - 1))]
            if devs and pred <= thr:
                flagged.append(n)
        y = to_num(row[goal]) if goal is not None else None
        if y is not None:
            seen.append(y)
            for i in feats:
                v = row[i]
                if v == "?":
                    continue
                s = stats[i].setdefault(v, [0.0, 0])
                s[0] += y
                s[1] += 1
    return flagged, len(rows)


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    flagged, total = run(sys.argv[1])
    print("Flagged %d of %d configs as likely cheap (best quarter by bill)." % (len(flagged), total))
    print("Flagged rows: %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
