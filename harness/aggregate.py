#!/usr/bin/env python3
"""aggregate.py: the instrument's tables and charts. Reads one record per
step for T1-T6 (results/trials.jsonl), the hand-written ladder's line counts
from this repo's tags (T7), and its quality scores (results/t7.jsonl, from
harness/t7.py). Writes to results/:

  summary.md      per domain: mean new lines per step, % of the treatment's
                  total new code per step, failed and invalid steps, mean
                  quality per skill with the random baseline for choose and
                  race; `same` on every pair of treatments, for lines and
                  for quality; early (steps 2-5) vs late (6-10)
  summary.json    the same numbers, machine-readable
  <domain>.svg    the histogram: x = step, y = % of that treatment's total
                  new code, one line per treatment

    python3 harness/aggregate.py
    python3 harness/aggregate.py --rows shakedown/trials.jsonl --out shakedown/results

T7's lines come from tags step0..step10 on machine/; until all exist it is
shown as pending. It is one observation: one ladder, counted once. The
ladder is built on smells only, so its per-step lines appear in smells'
tables only. Its transfer to deeparch (step10..xfer2) and xomo
(xfer2..xfer3) is one count per domain, in the transfer table at the end of
summary.md, beside the smells build and as a ratio to it (PREREG section 9).
Under it, the ladder's mean quality in each domain at step10, xfer2 and
xfer3 (results/t7-<tag>.jsonl, from harness/t7.py --tag), so a transfer
that is cheap in lines but answers badly, or that harms an earlier domain,
shows.
`same` is
the course's own (harness/stats.py): Cohen's d, Cliff's delta and
Kolmogorov-Smirnov must all agree before two samples count as the same.

The verdicts: the reuse test on lines (PREREG section 7) and on quality
(section 8), each per domain and overall, and the one verdict that combines
them (section 8: lines decides, quality can veto either side's win). The
library test on lines (section 7, T6 against T2) is a second verdict, given
per domain and overall and kept apart from the first. Each is pending until
every pair, or every domain, it needs has data.
"""
import argparse, itertools, json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import score  # noqa: E402
from stats import cohen, ks, cliffs, same  # noqa: E402

SKILLS = score.SKILLS
NAMES = {"1": "python, no reuse", "2": "python, reuse", "3": "sklearn, no reuse",
         "4": "sklearn, reuse", "5": "ezr, no reuse", "6": "ezr, reuse", "7": "human, reuse"}


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


REUSE_ARMS = ("T2", "T4", "T6")                           # told to import from earlier steps' scripts
TWINS = (("T2", "T1"), ("T4", "T3"), ("T6", "T5"))        # reuse arm, its no-reuse twin (PREREG s.7, s.8)
LIBRARY = ("T6", "T2")                                    # most against least factored, both told to reuse (s.7)
AT_CHANCE = {"smells": ("choose", "race")}                # left out of the quality verdict (PREREG s.5 limit 1)
T7_HOME = "smells"                                       # the domain the ladder is built on (PREREG s.9)
DOMAINS = tuple(score.DATA)                              # the overall verdicts need all three
XFER = (("deeparch", "step10", "xfer2"), ("xomo", "xfer2", "xfer3"))  # transfer: domain, from tag, to tag
T7_TAGS = tuple((t, DOMAINS[:k]) for k, t in enumerate(("step10", "xfer2", "xfer3"), 1))  # tag, domains scored at it


def has_tag(t):
    return git("rev-parse", "-q", "--verify", f"refs/tags/{t}").returncode == 0


def added(a, b):
    """Raw added lines under machine/ between two tags (git diff --numstat; binary files count 0)."""
    num = git("diff", "--numstat", a, b, "--", "machine/").stdout
    return sum(int(l.split()[0]) for l in num.splitlines() if l.split() and l.split()[0].isdigit())


def t7_lines():
    """New lines under machine/ between consecutive step tags, or None while any tag is missing."""
    if not all(has_tag(f"step{i}") for i in range(11)):
        return None
    return [added(f"step{i-1}", f"step{i}") for i in range(1, 11)]


def t7_transfer():
    """{domain: new lines from its from-tag to its to-tag}, or None for a domain while either tag is missing."""
    return {dom: added(a, b) if has_tag(a) and has_tag(b) else None for dom, a, b in XFER}


def t7_quality_at_tags():
    """{tag: {domain: {mean, steps, invalid}}} from results/t7-<tag>.jsonl, or None for a tag not yet scored."""
    out = {}
    for tag, _ in T7_TAGS:
        path = os.path.join(ROOT, "results", f"t7-{tag}.jsonl")
        if not os.path.exists(path): out[tag] = None; continue
        rows = [json.loads(l) for l in open(path)]
        out[tag] = {}
        for d in DOMAINS:
            q = [r.get("quality") or 0.0 for r in rows if r["domain"] == d]
            if q: out[tag][d] = dict(mean=mean(q), steps=len(q),
                                     invalid=sum(not r.get("valid", True) for r in rows if r["domain"] == d))
    return out


def transfer_report(t7, xfer, quality=None):
    """The transfer table. t7: smells' ten per-step counts or None; xfer: t7_transfer()'s dict; quality:
    t7_quality_at_tags()'s dict. Described only, no verdict and no cutoff: one ladder, one observation per
    number (PREREG section 9)."""
    build = sum(t7) if t7 is not None else None
    L = ["\n## Transfer across domains (T7 only)\n",
         f"New lines under machine/ (raw added lines, git diff --numstat). Build: {T7_HOME}, step0 to step10. "
         "Each transfer: the lines added to extend the same code to one more domain. One hand-written ladder, "
         "so one observation per number: described, not tested.\n",
         "| domain | tags | new lines | ratio to build |", "|---|---|---|---|",
         f"| {T7_HOME} (build) | step0..step10 | " + ("pending | |" if build is None else f"{build} | 1.00 |")]
    ratios = {}
    for dom, a, b in XFER:
        n = xfer.get(dom)
        if n is None:
            L.append(f"| {dom} | {a}..{b} | pending | |"); ratios[dom] = None; continue
        ratios[dom] = n / build if build else None
        L.append(f"| {dom} | {a}..{b} | {n} | " + ("" if ratios[dom] is None else f"{ratios[dom]:.2f}") + " |")
    if all(xfer.get(d) is not None for d, _, _ in XFER):
        x2, x3 = (xfer[d] for d, _, _ in XFER)
        L.append(f"\nDid the later transfer cost no more than the earlier one (Timm's prediction)? "
                 f"{'yes' if x3 <= x2 else 'no'} ({x3} vs {x2}).")
    quality = quality or {t: None for t, _ in T7_TAGS}
    L += ["\nQuality of the ladder at each tag: mean quality (0..1) over the ten skills and the trials, from "
          "`harness/t7.py --tag`. A domain is scored from the tag at which the ladder first handles it, and "
          "again at each later tag, so a transfer that harms an earlier domain shows. The ladder tests only "
          "check that each skill runs and prints a valid RESULT; this is the check that it still answers well. "
          "Described, not tested, and no cutoff is set.\n",
          "| tag | " + " | ".join(DOMAINS) + " |", "|---|" + "---|" * len(DOMAINS)]
    for tag, doms in T7_TAGS:
        got = quality.get(tag)
        cells = []
        for d in DOMAINS:
            if d not in doms: cells.append("-")
            elif got is None or d not in got: cells.append("pending")
            else: cells.append(f"{got[d]['mean']:.2f}" + (f" ({got[d]['invalid']} of {got[d]['steps']} steps "
                                                           "without a valid RESULT)" if got[d]["invalid"] else ""))
        L.append(f"| {tag} | " + " | ".join(cells) + " |")
    return L, dict(build=build, lines=dict(xfer), ratio=ratios, quality=quality)


def slope(ys, xs=range(2, 11)):
    xs = list(xs); n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def verdict(a, b):
    """One call to the statistics, so the columns and the verdict agree."""
    a, b = sorted(a), sorted(b)
    return ("SAME" if same(a, b) else "DIFFERENT"), cohen(a, b), cliffs(a, b), ks(a, b)


def quality_skills(dom):
    """Step indices (0-based) that count toward the quality verdict: steps 2-10, less any skill at chance."""
    return [i for i in range(1, 10) if SKILLS[i] not in AT_CHANCE.get(dom, ())]


def quality_verdict(dom, qual):
    """PREREG section 8 in one domain. qual: treat -> trial -> [quality per step].
    Returns the report lines and {pairs: {"T2 vs T1": for/against/SAME}, verdict, library}."""
    keep = quality_skills(dom)
    pool = {t: [tr[i] for tr in qual.get(t, {}).values() for i in keep] for t in qual}
    def side(a, b):
        A, B = pool.get(a, []), pool.get(b, [])
        if len(A) < 2 or len(B) < 2: return None, A, B
        v = verdict(A, B)[0]
        return ("SAME" if v == "SAME" else "for Timm" if mean(A) > mean(B) else "against Timm"), A, B
    L = [f"\nQuality for the section 8 verdict: steps 2-10, "
         + (f"without {' and '.join(AT_CHANCE[dom])} (at chance here), " if dom in AT_CHANCE else "")
         + f"{len(keep)} skills; one value per trial per step.\n",
         "| pair | n | mean reuse arm | mean twin | `same` | counts |", "|---|---|---|---|---|---|"]
    pairs = {}
    for a, b in TWINS:
        s, A, B = side(a, b)
        if s is None: continue
        pairs[f"{a} vs {b}"] = s
        L.append(f"| {a} vs {b} | {len(A)},{len(B)} | {mean(A):.2f} | {mean(B):.2f} | "
                 f"{'SAME' if s == 'SAME' else 'DIFFERENT'} | {s if s != 'SAME' else '-'} |")
    up, down = sum(s == "for Timm" for s in pairs.values()), sum(s == "against Timm" for s in pairs.values())
    v = ("pending" if len(pairs) < len(TWINS) else "for Timm" if up >= 2 and not down
         else "against Timm" if down >= 2 and not up else "neither")
    L.append(f"\nReuse test on quality in {dom}: **{v}** ({up} for, {down} against, of {len(pairs)} pairs)."
             + (" Pending until all three pairs have data." if v == "pending" else ""))
    lib, A, B = side("T6", "T2")
    if lib is not None:
        L.append(f"Library test on quality, reported and not counted: T6 {mean(A):.2f} vs T2 {mean(B):.2f}, "
                 f"{'SAME' if lib == 'SAME' else 'DIFFERENT, ' + lib}.")
    return L, dict(pairs=pairs, verdict=v, library=lib)


def lines_verdict(dom, lines):
    """PREREG section 7's reuse test in one domain. lines: treat -> trial -> [new lines per step].
    Steps 2-10, every skill, failed steps included. A pair is for Timm if `same` says DIFFERENT and the
    reuse arm's mean is lower. Returns the report lines and {pairs, verdict}: Timm wins, rival wins, mixed
    or pending."""
    pool = {t: [x for tr in lines.get(t, {}).values() for x in tr[1:]] for pair in TWINS for t in pair}
    L = ["\nThe reuse test on new lines (PREREG section 7): each reuse arm against its twin, steps 2-10, "
         "one value per trial per step.\n",
         "| pair | n | mean reuse arm | mean twin | `same` | counts |", "|---|---|---|---|---|---|"]
    pairs = {}
    for a, b in TWINS:
        A, B = pool[a], pool[b]
        if len(A) < 2 or len(B) < 2: continue
        s = "SAME" if verdict(A, B)[0] == "SAME" else "for Timm" if mean(A) < mean(B) else "against Timm"
        pairs[f"{a} vs {b}"] = s
        L.append(f"| {a} vs {b} | {len(A)},{len(B)} | {mean(A):.1f} | {mean(B):.1f} | "
                 f"{'SAME' if s == 'SAME' else 'DIFFERENT'} | {s if s != 'SAME' else '-'} |")
    up, down = sum(s == "for Timm" for s in pairs.values()), sum(s == "against Timm" for s in pairs.values())
    v = ("pending" if len(pairs) < len(TWINS) else "Timm wins" if up >= 2 and not down
         else "rival wins" if not up else "mixed")
    L.append(f"\nReuse test on lines in {dom}: **{v}** ({up} for, {down} against, of {len(pairs)} pairs)."
             + (" Pending until all three pairs have data." if v == "pending" else ""))
    return L, dict(pairs=pairs, verdict=v)


def library_verdict(dom, lines):
    """PREREG section 7's library test in one domain, a second verdict beside the reuse test: T6 (ezr) against
    T2 (the standard library), both told to reuse, on new lines, steps 2-10. Timm wins if `same` says DIFFERENT
    and T6's mean is lower. The rival wins if it says SAME, or DIFFERENT with T6 higher: the better-factored
    library needed as much new code, or more. Returns the report lines and {verdict, same, direction, n}."""
    a, b = LIBRARY
    A, B = ([x for tr in lines.get(t, {}).values() for x in tr[1:]] for t in LIBRARY)
    if len(A) < 2 or len(B) < 2:
        return ([f"\nLibrary test on lines in {dom} (PREREG section 7): **pending** until {a} and {b} have data."],
                dict(verdict="pending", same=None, direction=None, n=[len(A), len(B)]))
    sv = verdict(A, B)[0]
    way = f"{a} lower" if mean(A) < mean(B) else f"{a} higher" if mean(A) > mean(B) else "equal means"
    v = "Timm wins" if sv == "DIFFERENT" and mean(A) < mean(B) else "rival wins"
    return ([f"\nLibrary test on lines in {dom} (PREREG section 7, a second verdict; steps 2-10): "
             f"{a} {mean(A):.1f} vs {b} {mean(B):.1f} (n = {len(A)}, {len(B)}), {sv}, {way}: **{v}**."],
            dict(verdict=v, same=sv, direction=way, n=[len(A), len(B)]))


def combined(lines_v, quality_v):
    """PREREG section 8, one verdict from lines and quality: lines decides and quality can veto either side's
    win, never hand one to anybody. Lines for the rival with quality for Timm is mixed, like the reverse."""
    if "pending" in (lines_v, quality_v): return "pending"
    if lines_v == "Timm wins" and quality_v != "against Timm": return "Timm wins"
    if lines_v == "rival wins" and quality_v != "for Timm": return "rival wins"
    return "mixed"


def overall(per_domain, sides, otherwise):
    """Across the three domains: a side holds overall if it holds in at least two of them (sections 7, 8).
    per_domain: {domain: verdict}. Pending while any domain is pending or has no data."""
    vs = [per_domain.get(d, "pending") for d in DOMAINS]
    if "pending" in vs: return "pending"
    return next((s for s in sides if vs.count(s) >= 2), otherwise)


def verdict_report(summary):
    """The verdict table at the end of summary.md, from each domain's summary. Returns (lines, dict)."""
    doms = {d: summary[d] for d in DOMAINS if d in summary}
    lv = {d: s["lines_verdict"]["verdict"] for d, s in doms.items()}
    qv = {d: s["quality_verdict"]["verdict"] for d, s in doms.items()}
    out = {d: dict(lines=lv[d], quality=qv[d], verdict=combined(lv[d], qv[d])) for d in doms}
    lo, qo = overall(lv, ("Timm wins", "rival wins"), "mixed"), overall(qv, ("for Timm", "against Timm"), "neither")
    out["overall"] = dict(lines=lo, quality=qo, verdict=combined(lo, qo))
    L = ["\n## Verdicts\n",
         "Lines decides and quality can veto either side's win (PREREG sections 7 and 8). Overall: a side "
         "holds if it holds in at least two of the three domains; pending while any domain is.\n",
         "| domain | reuse test on lines | reuse test on quality | verdict |", "|---|---|---|---|"]
    for d in DOMAINS:
        o = out.get(d, dict(lines="no data", quality="no data", verdict="pending"))
        L.append(f"| {d} | {o['lines']} | {o['quality']} | **{o['verdict']}** |")
    L.append(f"| overall | {lo} | {qo} | **{out['overall']['verdict']}** |")
    lib = {d: s["library_verdict"]["verdict"] for d, s in doms.items()}
    out["library"] = dict(lib, overall=overall(lib, ("Timm wins", "rival wins"), "mixed"))
    L += ["\nThe library test on lines, a second verdict (PREREG section 7): T6 against T2, steps 2-10. It does "
          "not change the verdict above.\n", "| domain | library test on lines |", "|---|---|"]
    L += [f"| {d} | {lib.get(d, 'no data')} |" for d in DOMAINS] + [f"| overall | **{out['library']['overall']}** |"]
    return L, out


def pct(m):
    tot = sum(m)
    return [100 * x / tot if tot else 0.0 for x in m]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def domain_report(dom, rows, t7):
    """rows: step records for T1-T6, plus any T7 quality records. t7: its ten line counts, or None."""
    order = [f"T{i}" for i in range(1, 7)]
    lines = {t: {} for t in order}        # treat -> trial -> [lines per step]
    qual = {t: {} for t in order + ["T7"]}  # treat -> trial -> [quality per step]
    failed = {t: 0 for t in order}; invalid = {t: 0 for t in order}
    reused = {t: [] for t in REUSE_ARMS}  # treat -> one bool per later step: did it import an earlier file?
    for r in rows:
        if r["domain"] != dom or r["treat"] not in qual: continue
        qual[r["treat"]].setdefault(r["trial"], [0.0] * 10)[r["step"] - 1] = r.get("quality", 0.0)
        if r["treat"] == "T7": continue
        lines[r["treat"]].setdefault(r["trial"], [0] * 10)[r["step"] - 1] = r["lines"]
        failed[r["treat"]] += not r["ran"]
        invalid[r["treat"]] += not r.get("valid", True)
        if r["treat"] in reused and r["step"] > 1: reused[r["treat"]].append(bool(r.get("imports_prior")))
    have = [t for t in order if lines[t]]
    if dom != T7_HOME: t7 = None          # the ladder's per-step lines are smells' only
    if t7 is not None:
        lines["T7"] = {1: t7}; have.append("T7")
    n = {t: len(lines[t]) for t in have}
    means = {t: [mean([tr[i] for tr in lines[t].values()]) for i in range(10)] for t in have}
    qmeans = {t: [mean([tr[i] for tr in qual[t].values()]) for i in range(10)] for t in order + ["T7"] if qual[t]}
    L = [f"\n## {dom}\n",
         "Mean new lines per step (N = trials per treatment; T7 is the hand-written ladder, one observation).\n",
         "| treatment | N | " + " | ".join(SKILLS) + " | total | mean 2-10 | slope 2-10 | failed | no valid RESULT |",
         "|---|---|" + "---|" * 10 + "---|---|---|---|---|"]
    for t in have:
        m = means[t]
        f, v = (failed[t], invalid[t]) if t != "T7" else ("-", "-")
        L.append(f"| {t} {NAMES[t[-1]]} | {n[t]} | " + " | ".join(f"{x:.0f}" for x in m)
                 + f" | {sum(m):.0f} | {mean(m[1:]):.1f} | {slope(m[1:]):+.1f} | {f} | {v} |")
    if dom != T7_HOME: L.append(f"| T7 human, reuse | - | built on {T7_HOME} only; see the transfer table |")
    elif t7 is None: L.append("| T7 human, reuse | pending | tags step1-step10 not yet on machine/ |")
    L += ["\n% of the treatment's total new code, per step (what the histogram plots).\n",
          "| treatment | " + " | ".join(SKILLS) + " |", "|---|" + "---|" * 10]
    for t in have:
        L.append(f"| {t} | " + " | ".join(f"{x:.1f}" for x in pct(means[t])) + " |")
    base = score.random_baseline(dom) if dom in score.DATA else float("nan")
    L += ["\nMean quality per skill (0..1, harness/score.py).\n",
          "| treatment | " + " | ".join(SKILLS) + " | mean |", "|---|" + "---|" * 11]
    for t in qmeans:
        L.append(f"| {t} | " + " | ".join(f"{x:.2f}" for x in qmeans[t]) + f" | {mean(qmeans[t]):.2f} |")
    L.append(f"\nRandom baseline for choose and race: the best of {score.BUDGET} rows drawn at random scores "
             f"{base:.2f} on average." + (" That is the ceiling: quality on these two skills cannot separate a "
                                          "picker from chance in this domain; only their line counts are compared."
                                          if base > 0.9 else ""))
    sv = {}
    for what, data, steps in (("new lines", lines, slice(1, 10)), ("quality", qual, slice(0, 10))):
        pooled = {t: [x for tr in data[t].values() for x in tr[steps]] for t in order + ["T7"] if data.get(t)}
        L += [f"\n`same` on every pair, {what} (the course's same: Cohen <= .35, Cliff's <= .195, KS <= 1.36, "
              f"all three; one value per trial per step, {'steps 2-10' if steps.start else 'steps 1-10'}).\n",
              "| pair | n | mean A | mean B | Cohen's d | Cliff's delta | KS | verdict |", "|---|---|---|---|---|---|---|---|"]
        for a, b in itertools.combinations(sorted(pooled), 2):
            A, B = pooled[a], pooled[b]
            if len(A) < 2 or len(B) < 2: continue
            v, d, c, k = verdict(A, B)
            sv[f"{what}: {a} vs {b}"] = v
            L.append(f"| {a} vs {b} | {len(A)},{len(B)} | {mean(A):.2f} | {mean(B):.2f} | {d:.2f} | {c:.2f} | {k:.2f} | **{v}** |")
    L += ["\nEarly (steps 2-5) vs late (steps 6-10) new lines within each treatment: does the line fall?\n",
          "| treatment | mean 2-5 | mean 6-10 | verdict | falling? |", "|---|---|---|---|---|"]
    for t in have:
        early = [x for tr in lines[t].values() for x in tr[1:5]]
        late = [x for tr in lines[t].values() for x in tr[5:]]
        v = verdict(early, late)[0]
        falls = v == "DIFFERENT" and mean(late) < mean(early)
        sv[f"{t} early vs late"] = "falls" if falls else v
        L.append(f"| {t} | {mean(early):.1f} | {mean(late):.1f} | {v} | {'yes' if falls else 'no'} |")
    share = {t: mean(v) for t, v in reused.items() if v}
    L += ["\nDid the reuse arms reuse? Share of steps 2-10 whose script imports an earlier step's file "
          "(PREREG section 5, known limit 8). A reuse arm that seldom reuses will look like its twin.\n",
          "| treatment | steps 2-10 | import an earlier file | share |", "|---|---|---|---|"]
    for t, v in reused.items():
        if v: L.append(f"| {t} {NAMES[t[-1]]} | {len(v)} | {sum(v)} | {share[t]:.2f} |")
    LL, l7 = lines_verdict(dom, lines)
    BL, lib = library_verdict(dom, lines)
    QL, q8 = quality_verdict(dom, qual)
    v = combined(l7["verdict"], q8["verdict"])
    L += LL + QL + [f"\nVerdict in {dom}, lines and quality together (PREREG section 8): **{v}**."] + BL
    summary = dict(n=n, means=means, pct={t: pct(means[t]) for t in have}, quality=qmeans,
                   random_baseline=base, failed=failed, invalid=invalid, same=sv, reuse_share=share,
                   lines_verdict=l7, quality_verdict=q8, verdict=v, library_verdict=lib,
                   t7=(f"{T7_HOME} only" if dom != T7_HOME else "pending" if t7 is None else t7),
                   slope={t: slope(means[t][1:]) for t in have})
    return L, summary, {t: pct(means[t]) for t in have}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", default="results/trials.jsonl"); ap.add_argument("--out", default="results")
    a = ap.parse_args()
    src, outdir = os.path.join(ROOT, a.rows), os.path.join(ROOT, a.out)
    rows = [json.loads(l) for l in open(src)]
    t7q = os.path.join(ROOT, "results", "t7.jsonl")
    if os.path.exists(t7q): rows += [json.loads(l) for l in open(t7q)]
    t7 = t7_lines()
    os.makedirs(outdir, exist_ok=True)
    report = [f"# Results (from {a.rows}; instrument: harness/aggregate.py)\n"]
    summary = {}
    for dom in sorted({r["domain"] for r in rows if r["treat"] != "T7"}):
        L, s, p = domain_report(dom, rows, t7)
        report += L + [f"\n![{dom}]({dom}.svg)\n"]
        summary[dom] = s
        svg(dom, p, os.path.join(outdir, f"{dom}.svg"))
    doms = len(summary)
    L, summary["verdicts"] = verdict_report(summary)
    report += L
    L, summary["transfer"] = transfer_report(t7, t7_transfer(), t7_quality_at_tags())
    report += L
    open(os.path.join(outdir, "summary.md"), "w").write("\n".join(report) + "\n")
    json.dump(summary, open(os.path.join(outdir, "summary.json"), "w"), indent=1)
    print(f"wrote {os.path.relpath(outdir, ROOT)}/summary.md, summary.json and {doms} histograms")


def svg(dom, pcts, path, w=720, h=360):
    """Hand-rolled SVG: one polyline per treatment, % of its total new code at each step."""
    top = max(max(m) for m in pcts.values()) * 1.1 or 1
    lx, rx, ty, by = 60, w - 150, 20, h - 50
    def X(i): return lx + (rx - lx) * i / 9
    def Y(v): return by - (by - ty) * v / top
    colors = {"1": "#c0392b", "2": "#e67e22", "3": "#8e44ad", "4": "#2980b9", "5": "#7f8c8d", "6": "#16a085", "7": "#000000"}
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif" font-size="11">',
           f'<rect width="{w}" height="{h}" fill="white"/>',
           f'<text x="{lx}" y="14" font-size="13">{dom}: % of each treatment\'s total new code, per step</text>']
    for i, s in enumerate(SKILLS):
        out.append(f'<text x="{X(i)}" y="{by + 16}" text-anchor="middle">{i + 1} {s}</text>')
    for v in range(0, int(top) + 1, max(1, int(top // 5) or 1)):
        out.append(f'<line x1="{lx}" x2="{rx}" y1="{Y(v)}" y2="{Y(v)}" stroke="#eee"/>'
                   f'<text x="{lx - 6}" y="{Y(v) + 4}" text-anchor="end">{v}%</text>')
    for k, t in enumerate(sorted(pcts)):
        pts = " ".join(f"{X(i)},{Y(v)}" for i, v in enumerate(pcts[t]))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{colors[t[-1]]}" '
                   f'stroke-width="{3 if t == "T7" else 1.5}" stroke-dasharray="{"" if t[-1] in "2467" else "4 3"}"/>')
        out.append(f'<text x="{rx + 10}" y="{ty + 14 * k + 10}" fill="{colors[t[-1]]}">{t} {NAMES[t[-1]]}</text>')
    out.append("</svg>")
    open(path, "w").write("\n".join(out))


if __name__ == "__main__":
    main()
