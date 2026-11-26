import json
import sys

from ask1 import load, goal_cols, score_rows, to_float
from ask2 import feature_cols


def pick(header, data, a, b):
    scored, _ = score_rows(header, data, list(range(len(data))))
    sc = {i: s for s, i in scored}
    if a in sc and b in sc:
        return sc[a], sc[b]
    scored, _ = score_rows(header, data, [a, b])
    sc = {i: s for s, i in scored}
    if a in sc and b in sc:
        return sc[a], sc[b]
    return None, None


def get(r, c):
    if c >= len(r) or r[c] == "?":
        return None
    return r[c]


def analyse(path, a, b):
    header, data = load(path)
    sa, sb = pick(header, data, a, b)
    gcols = goal_cols(header)
    if sa is None:
        # fallback: count goals won
        wa = wb = 0
        for c in gcols:
            x, y = to_float(get(data[a], c) or ""), to_float(get(data[b], c) or "")
            if x is None or y is None or x == y:
                continue
            better_a = x > y if header[c].endswith("+") else x < y
            if better_a:
                wa += 1
            else:
                wb += 1
        better = "a" if wa >= wb else "b"
    else:
        better = "a" if sa <= sb else "b"
    w, l = (a, b) if better == "a" else (b, a)

    reasons = []
    lines = []
    for c in gcols:
        x = get(data[w], c)
        y = get(data[l], c)
        fx, fy = to_float(x or ""), to_float(y or "")
        if fx is None or fy is None or fx == fy:
            continue
        win = fx > fy if header[c].endswith("+") else fx < fy
        if win:
            reasons.append({"column": header[c], "a": get(data[a], c), "b": get(data[b], c)})
            lines.append(f"{header[c]}: row {w} has {x} against {y} for row {l} "
                         f"({'higher' if header[c].endswith('+') else 'lower'} is better).")

    diffs = []
    for c in feature_cols(header):
        x, y = get(data[a], c), get(data[b], c)
        if x is None or y is None or x == y:
            continue
        if header[c][0].isupper():
            vs = [to_float(r[c]) for r in data if c < len(r) and r[c] != "?"]
            vs = [v for v in vs if v is not None]
            fx, fy = to_float(x), to_float(y)
            if not vs or fx is None or fy is None:
                continue
            span = max(vs) - min(vs)
            d = abs(fx - fy) / span if span else 0.0
        else:
            d = 1.0
        diffs.append((d, c))
    diffs.sort(key=lambda t: -t[0])
    feats = []
    for d, c in diffs[:3]:
        reasons.append({"column": header[c], "a": get(data[a], c), "b": get(data[b], c)})
        feats.append(f"{header[c]}: row a has {get(data[a], c)}, row b has {get(data[b], c)}.")

    name = "a" if better == "a" else "b"
    print(f"Plan {name.upper()} (row {w}) is the better plan than row {l}.")
    if sa is not None:
        print(f"Overall normalized distance to ideal: a={sa:.4f}, b={sb:.4f} (lower is better).")
    print("Reasons from the predicted goals:")
    for ln in lines:
        print("  " + ln)
    if feats:
        print("Main differences in the plan settings:")
        for ln in feats:
            print("  " + ln)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    analyse(path, a, b)


if __name__ == "__main__":
    main()
