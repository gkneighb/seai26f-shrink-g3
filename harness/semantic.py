#!/usr/bin/env python3
"""semantic.py: the same answers, measured in the client's own units.

score.py gives every step a 0..1 quality so that unlike skills can be
compared. That rescaling hides what a client would ask: how far off was the
guess, in person-months? Was the config it picked cheaper than twelve picked
at random? This file re-reads each step's saved output and reports, per
domain and skill, a measure in the data's own units beside a baseline.

It makes no model calls and changes no score. For each record in
results/trials.jsonl it reads trials/<domain>/<arm>/trialNN/askN.py.out.txt,
rebuilds the step's key with score.prepare (seeded, so the same file and
rows), and measures the RESULT line. The 0..1 quality is recomputed only as
a check that the replay matches the recorded run. A saved output keeps its
last 20,000 characters only; where that cut the RESULT line, the saved
script is run again on the same prepared file.

    python3 harness/semantic.py                       # every trial in results/trials.jsonl
    python3 harness/semantic.py --trials 2 3 4
    python3 harness/semantic.py --ladder machine/main.py   # add T7: run now, it keeps no saved outputs

Writes results/semantic.jsonl (one record per step) and results/semantic.md
(the tables). What each measure means, by skill:

  remember  where the five named rows sit. smells: how many have both smells.
            deeparch: their mean bill. Baseline: five rows at random.
  guess     smells: % of yes/no calls right (cut at 0.5); baseline, the
            majority answer. Others: the median miss on unseen rows, in the
            goal's units and as a percent; baseline, guessing the mean, and
            (for the ranking and the competency test) guessing the median.
  certify   was the verdict on the client's claim right, and on the coin flip.
  flow      % of the best quarter caught, and % of flags that were false
            alarms; baseline, flagging every row.
  blame     among unseen rows where a named factor holds, the % in the group
            the client asked about; baseline, that % among all unseen rows.
  justify   was it right about which row is better; % of reasons true.
  choose    the place of the recommended row (1 = best), and in deeparch its
            bill; baseline, the best of twelve rows drawn at random. A step
            that ladder.py's label check flagged (its picks change when the
            goals it did not report are hidden) is a trial lost. Answers that
            looked at no goal at all are counted and listed apart.
  fix       the goal before the change, and after it on the nearest unseen
            rows that have the changed values (the scorer's own judgment);
            whether the ask's target was met.
  spot      planted rows found, of five; baseline, five rows at random.
  race      as choose, for the row the script races.

"Best" for remember, flow, blame, justify, choose and race is still the
scorer's: nearest the ideal on all of a domain's goals together.

Competency. results/semantic.md ends with one verdict per skill, arm and
domain. An arm wins a trial when its answer passes the skill's test (TESTS,
below: beat the know-nothing baseline, or meet the ask's target). pass: it
wins in at least eight trials of ten (PASS_SHARE). fail: it loses in most. mixed: anything
else. Guess has a number for every unseen row, so there `same` decides: an
arm wins a goal when its misses are not `same` as the baseline's and are
smaller. With three trials the other nine verdicts are counts, not tests.
"""
import argparse, json, os, random, statistics, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import score as S          # noqa: E402
from stats import same     # noqa: E402

ARMS = ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]
CUT = 20000                # ladder.py saves the last CUT characters of a step's output
med, mean = statistics.median, statistics.mean


def position(d, i):
    """1 = best; tied rows share the better place."""
    return S.better(d)[i] + 1


def random12(domain, trial, f, sims=3000):
    """Mean of f(the best of BUDGET training rows drawn at random): what choose and race must beat."""
    hs, rs = S.seen(domain, trial)
    d = S.d2h(hs, rs)
    r = random.Random(f"{S.SEED}/semantic/{domain}/{trial}")
    return mean(f(min(r.sample(range(len(rs)), S.BUDGET), key=lambda i: d[i])) for _ in range(sims))


def both_smells(hs):
    lm, fe = hs.index("Is_LM+"), hs.index("Is_FE+")
    return lambda r: S.num(r[lm]) == 1 and S.num(r[fe]) == 1


def m_remember(domain, res, key):
    hs, rs = S.seen(domain, key["trial"])
    d = S.d2h(hs, rs)
    five = list(dict.fromkeys(S.ints(res.get("best"), len(rs)) or []))[:S.N_BEST]
    if not five: return {}
    m = dict(avg_position=mean(position(d, i) for i in five), n_rows=len(rs))
    if domain == "smells":
        both = both_smells(hs)
        m.update(both_of5=sum(both(rs[i]) for i in five), base_both_of5=S.N_BEST * sum(map(both, rs)) / len(rs))
    if domain == "deeparch":
        c = hs.index("Aws-theano-")
        bills = sorted(S.num(r[c]) for r in rs)
        m.update(bill_named=mean(S.num(rs[i][c]) for i in five), bill_cheapest5=mean(bills[:S.N_BEST]),
                 bill_average=mean(bills))
    return m


def m_guess(domain, res, key):
    """A missing guess is measured as the mean of the known rows, as the scorer does."""
    header, rows = S._load(domain)
    g = res.get("guesses")
    if not isinstance(g, dict): return {}
    hidden = key["hidden"]; hid = set(hidden)
    known = [i for i in range(len(rows)) if i not in hid]
    gs = S.goal_ix(header)
    m, per_row, per_row_base = {}, [0.0] * len(hidden), [0.0] * len(hidden)
    for c in gs:
        name = header[c]
        avg = sum(S.num(rows[i][c]) for i in known) / len(known)
        mid = med([S.num(rows[i][c]) for i in known])
        got, base, miss, miss_base, miss_mid, actual = [], [], [], [], [], []
        for k, i in enumerate(hidden):
            truth = S.num(rows[i][c])
            p = g.get(str(i))
            p = S.num(p.get(name)) if isinstance(p, dict) else None
            if p is None: p = avg
            if domain == "smells":                    # yes/no labels: right or wrong, cut at 0.5
                e, b = float((p > 0.5) != (truth == 1)), float((avg > 0.5) != (truth == 1))
            else:                                     # the lecturer's measure, |guess - actual| / |actual|
                e, b = abs(p - truth) / abs(truth), abs(avg - truth) / abs(truth)
            got.append(e); base.append(b); miss.append(abs(p - truth)); miss_base.append(abs(avg - truth)); actual.append(truth)
            miss_mid.append(float((mid > 0.5) != (truth == 1)) if domain == "smells" else abs(mid - truth))
            per_row[k] += e / len(gs); per_row_base[k] += b / len(gs)
        if domain == "smells":
            m[f"right_{name}"], m[f"base_right_{name}"] = 100 * (1 - mean(got)), 100 * (1 - mean(base))
        else:
            m[f"off_{name}"], m[f"base_off_{name}"] = 100 * med(got), 100 * med(base)
            m[f"abs_{name}"], m[f"base_abs_{name}"], m[f"typical_{name}"] = med(miss), med(miss_base), med(actual)
            m[f"mid_abs_{name}"] = med(miss_mid)
        # one number per unseen row, for `same`. smells: 1 = call wrong. Others: the miss in the goal's units.
        wrong = domain == "smells"
        m[f"rows_{name}"] = [round(x, 6) for x in (got if wrong else miss)]
        m[f"rows_mean_{name}"] = [round(x, 6) for x in (base if wrong else miss_base)]
        m[f"rows_median_{name}"] = [round(x, 6) for x in miss_mid]
    m["per_row"], m["per_row_base"] = [round(x, 6) for x in per_row], [round(x, 6) for x in per_row_base]
    return m


def m_certify(domain, res, key, note):
    """The truth is the scorer's (the course's `same`), read from its note."""
    try: want_named, want_coin = note.split("truth named ")[1].split(", coin ")
    except (IndexError, ValueError): return {}
    return dict(named_right=float(res.get("named") == want_named), coin_right=float(res.get("coin") == want_coin),
                truth_named=want_named, said_named=res.get("named"))


def m_flow(domain, res, key):
    hs, rs = S.seen(domain, key["trial"])
    flagged = S.ints(res.get("flagged"), len(rs))
    if flagged is None: return {}
    good = S.best_quarter(S.d2h(hs, rs))
    got = {key["perm"][j] for j in flagged}
    tp = len(got & good)
    return dict(caught=100 * tp / len(good), false_alarms=100 * (1 - tp / len(got)) if got else None,
                flagged=len(got), targets=len(good), base_false_alarms=100 * (1 - len(good) / len(rs)))


def m_blame(domain, res, key):
    """A factor no unseen row matches, or one that names no real column, is left out and counted in `empty`."""
    header, rows = S._load(domain)
    fs = res.get("factors")
    if not isinstance(fs, list): return {}
    d = S.d2h(header, rows)
    test = S.split(domain, key["trial"])[1]
    group = (S.best_quarter(d) if S.BLAME_SIDE[domain] == "best" else S.worst_quarter(d)) & set(test)
    shares, empty = [], 0
    for f in fs[:S.N_FACTORS]:
        if not isinstance(f, dict) or f.get("column") not in header: empty += 1; continue
        c = header.index(f["column"])
        if "value" in f:
            hit = [i for i in test if S.close(f["value"], rows[i][c])]
        else:
            lo, hi = S.num(f.get("lo")), S.num(f.get("hi"))
            hit = [] if lo is None or hi is None else [i for i in test
                                                       if S.num(rows[i][c]) is not None and lo <= S.num(rows[i][c]) <= hi]
        if not hit: empty += 1; continue
        shares.append(100 * len(set(hit) & group) / len(hit))
    return dict(share_where_factor=mean(shares) if shares else None, top_factor=shares[0] if shares else None,
                base_share=100 * len(group) / len(test), factors=len(fs[:S.N_FACTORS]), empty=empty)


def m_justify(domain, res, key):
    hs, rs = S.seen(domain, key["trial"])
    reasons = res.get("reasons")
    if res.get("better") not in ("a", "b") or not isinstance(reasons, list): return {}
    a, b = key["a"], key["b"]
    d = S.d2h(hs, rs)
    ok = 0
    for x in reasons:
        if isinstance(x, dict) and x.get("column") in hs:
            c = hs.index(x["column"])
            ok += bool(S.close(x.get("a"), rs[a][c]) and S.close(x.get("b"), rs[b][c]))
    return dict(verdict_right=float(d[a] == d[b] or (res["better"] == "a") == (d[a] < d[b])),
                reasons=len(reasons), reasons_true=100 * ok / max(1, len(reasons)))


def pick_measures(domain, trial, pick):
    hs, rs = S.seen(domain, trial)
    d = S.d2h(hs, rs)
    m = dict(position=position(d, pick), n_rows=len(rs), base_position=random12(domain, trial, lambda i: position(d, i)))
    if domain == "deeparch":
        c = hs.index("Aws-theano-")
        bill = lambda i: S.num(rs[i][c])
        m.update(bill=bill(pick), base_bill=random12(domain, trial, bill), bill_cheapest=min(map(bill, range(len(rs)))),
                 bill_typical=med([bill(i) for i in range(len(rs))]))
    if domain == "smells":
        m["pick_has_both"] = float(both_smells(hs)(rs[pick]))
    return m


def m_choose(domain, res, key):
    hs, rs = S.seen(domain, key["trial"])
    lab, picks = S.ints(res.get("labelled"), len(rs)), S.ints(res.get("picks"), len(rs))
    if lab is None or not picks: return {}
    m = pick_measures(domain, key["trial"], picks[0])
    m.update(looks=len(set(lab)), over_budget=float(len(set(lab)) > S.BUDGET))
    if domain == "smells":
        lm, fe = hs.index("Is_LM+"), hs.index("Is_FE+")
        m["smelly_in_12"] = sum(S.num(rs[i][lm]) == 1 or S.num(rs[i][fe]) == 1
                                for i in list(dict.fromkeys(picks))[:S.BUDGET])
    return m


def m_race(domain, res, key):
    hs, rs = S.seen(domain, key["trial"])
    pick = S.ints([res.get("pick")], len(rs))
    if pick is None: return {}
    return pick_measures(domain, key["trial"], pick[0])


def m_fix(domain, res, key):
    """The scorer's own judgment (score.s_fix), kept in the goal's units: the row before the change, and the
    mean of the N_NEAR nearest unseen rows that have the changed values. No such row: `judged` is 0 and the
    target is counted as not met. (before - after) / (before - target), clipped to 0..1, is the 0..1 quality."""
    header, rows = S._load(domain)
    ch = res.get("changes")
    if not isinstance(ch, dict): return {}
    train, test = S.split(domain, key["trial"])
    row, xs = train[key["row"]], S.input_ix(header)
    ch = {header.index(k): v for k, v in ch.items() if k in header and header.index(k) in xs}
    bad, target = S.fix_measure(domain, key["trial"])
    m = dict(before=bad[row], target=target, changed=len(ch), after=None, met=0.0, judged=0.0)
    if not ch: return m
    span = {}
    for i in xs:
        vals = [S.num(r[i]) for r in rows]
        span[i] = (max(vals) - min(vals)) if S.is_num(header[i]) and None not in vals else None
    def matches(r):
        for i, v in ch.items():
            if span[i] is not None and S.num(v) is not None:
                if abs(S.num(r[i]) - S.num(v)) > S.FIX_TOL * span[i] + 1e-9: return False
            elif not S.close(v, r[i]): return False
        return True
    edited = list(rows[row])
    for i, v in ch.items(): edited[i] = v
    def far(r):
        s = 0
        for i in xs:
            if span[i] is not None:
                s += ((S.num(r[i]) - S.num(edited[i])) / (span[i] + 1e-32)) ** 2 if S.num(edited[i]) is not None else 1
            else:
                s += not S.close(edited[i], r[i])
        return s
    cands = [j for j in test if matches(rows[j])]
    if not cands: return m
    near = sorted(cands, key=lambda j: (far(rows[j]), j))[:S.N_NEAR]
    after = sum(bad[j] for j in near) / len(near)
    # smells: no flag left. deeparch: at or under the typical bill. xomo: below the floor of the riskiest quarter.
    m.update(after=after, met=float(after < target if domain == "xomo" else after <= target), judged=1.0)
    return m


def m_spot(domain, res, key):
    strange = S.ints(res.get("strange"), key["n"])
    if not strange: return {}
    return dict(found=len(set(strange[:S.N_PLANTED]) & set(key["planted"])),
                base_found=S.N_PLANTED * S.N_PLANTED / key["n"])


MEASURES = dict(remember=m_remember, guess=m_guess, flow=m_flow, blame=m_blame, justify=m_justify,
                choose=m_choose, fix=m_fix, spot=m_spot, race=m_race)


def measure(domain, treat, trial, step, skill, out, key, recorded=None):
    """One record: the step's client-facing measures in "m" ({} when the output is not valid)."""
    sc = S.score(domain, skill, out, key)
    rec = dict(domain=domain, treat=treat, trial=trial, step=step, skill=skill, valid=sc["valid"], quality=sc["quality"],
               replay_matches=None if recorded is None else abs(sc["quality"] - recorded) < 1e-3, m={})
    res = S.result(out)
    if not sc["valid"] or res is None:
        rec["note"] = sc["note"]
        return rec
    try:
        rec["m"] = m_certify(domain, res, key, sc["note"]) if skill == "certify" else MEASURES[skill](domain, res, key)
    except Exception as e:                       # a RESULT the scorer accepts but a measure cannot read
        rec["error"] = f"{type(e).__name__}: {e}"[:200]
    return rec


def collect(rows_file, trials_dir, trials=None, ladder_file=None):
    """(records, steps whose saved script was run again)."""
    tmp = tempfile.mkdtemp(prefix="shrink-semantic-")
    keys, recs, rerun = {}, [], []
    def key_for(domain, skill, trial, step):
        k = (domain, skill, trial)
        if k not in keys: keys[k] = S.prepare(domain, skill, trial, step, os.path.join(tmp, *map(str, k)))
        return keys[k]
    recorded = {(r["domain"], r["treat"], r["trial"], r["step"]): r for r in map(json.loads, open(rows_file))}
    for (domain, treat, trial, step), r in sorted(recorded.items()):
        if trials and trial not in trials: continue
        f = os.path.join(trials_dir, domain, treat, f"trial{trial:02d}", f"ask{step}.py.out.txt")
        out = open(f, encoding="utf-8").read() if os.path.exists(f) else ""
        if len(out) >= CUT and S.result(out) is None:
            import ladder
            _, out, _, _, run = ladder.run_script(os.path.dirname(f), f"ask{step}.py", domain, r["skill"], trial, step)
            ladder.rmtree(run, strict=False)
            rerun.append((domain, treat, trial, r["skill"]))
        rec = measure(domain, treat, trial, step, r["skill"], out, key_for(domain, r["skill"], trial, step), r["quality"])
        if r["skill"] == "choose" and rec["m"] and r.get("label_check"):     # ladder.py's check, made when the step ran
            rec["m"]["unreported_goals"] = float(str(r["label_check"]).startswith("FLAG"))
        recs.append(rec)
    if ladder_file:                              # T7 keeps no saved outputs: run it now on the same prepared files
        import t7
        f = t7.ladder_file(os.path.abspath(ladder_file))
        for domain in S.DATA:
            for step, skill in enumerate(S.SKILLS, 1):
                for trial in sorted(trials or {k[2] for k in recorded}):
                    try: _, out, _ = t7.run_ladder(domain, skill, trial, f)
                    except Exception: out = ""
                    recs.append(measure(domain, "T7", trial, step, skill, out or "", key_for(domain, skill, trial, step)))
    return recs, rerun


# ------------------------------------------------------------------ tables

def tables(recs):
    """Markdown: one table per domain (mean over the trials, per arm), then `same` on guess."""
    def vals(dom, skill, arm, k):
        return [r["m"][k] for r in recs if (r["domain"], r["skill"], r["treat"]) == (dom, skill, arm)
                and r["m"].get(k) is not None]
    arms = [a for a in ARMS if any(r["treat"] == a for r in recs)]
    n_trials = len({r["trial"] for r in recs})
    lines = []
    def row(dom, skill, label, k, fmt="{:.0f}", base=None, agg=mean):
        cells = [fmt.format(agg(v)) if (v := vals(dom, skill, a, k)) else "-" for a in arms]
        b = "-"
        if isinstance(base, str):
            bv = [x for a in arms if a != "T7" for x in vals(dom, skill, a, base)]
            b = fmt.format(mean(bv)) if bv else "-"
        elif base is not None:
            b = fmt.format(base)
        lines.append(f"| {skill} | {label} | {b} | " + " | ".join(cells) + " |")
    first = lambda dom, skill, k: next((v[0] for a in arms if (v := vals(dom, skill, a, k))), float("nan"))
    count = lambda v: sum(v)
    for dom in S.DATA:
        if not any(r["domain"] == dom for r in recs): continue
        n = first(dom, "remember", "n_rows")
        lines += [f"\n## {dom}\n", f"Mean of {n_trials} trials per arm unless a row says \"of {n_trials}\".\n",
                  "| Skill | Measure | Baseline | " + " | ".join(arms) + " |", "|---|---|---|" + "---|" * len(arms)]
        if dom == "smells":
            row(dom, "remember", "of 5 named, how many have both smells", "both_of5", "{:.1f}", "base_both_of5")
            row(dom, "guess", "% of long-method calls right, unseen methods", "right_Is_LM+", base="base_right_Is_LM+")
            row(dom, "guess", "% of feature-envy calls right, unseen methods", "right_Is_FE+", base="base_right_Is_FE+")
        elif dom == "deeparch":
            row(dom, "remember", "mean bill of the 5 named", "bill_named", "{:.1f}", "bill_average")
            row(dom, "remember", "mean bill of the true 5 cheapest", "bill_cheapest5", "{:.1f}")
        else:
            row(dom, "remember", f"average place of the 5 named, of {n} (1 = best)", "avg_position", base=n / 2)
        if dom != "smells":
            for c in S.goal_ix(S._load(dom)[0]):
                g = S._load(dom)[0][c]
                row(dom, "guess", f"typical miss on {g} (typical value {first(dom, 'guess', 'typical_' + g):.1f})",
                    f"abs_{g}", "{:.2f}", f"base_abs_{g}")
                row(dom, "guess", f"typical % miss on {g}", f"off_{g}", base=f"base_off_{g}")
        row(dom, "certify", f"client's claim judged right, of {n_trials}", "named_right", agg=count)
        row(dom, "certify", f"coin-flip split judged right, of {n_trials}", "coin_right", agg=count)
        row(dom, "flow", "% of the best quarter caught", "caught")
        row(dom, "flow", "% of flags that were false alarms", "false_alarms", base="base_false_alarms")
        row(dom, "blame", "% in the asked-about group where a named factor holds, unseen rows", "share_where_factor",
            base="base_share")
        row(dom, "blame", "the same, first factor only", "top_factor", base="base_share")
        row(dom, "justify", f"right about which is better, of {n_trials}", "verdict_right", agg=count)
        row(dom, "justify", "% of reasons quoting true values", "reasons_true")
        row(dom, "choose", f"place of the recommended row, of {n} (1 = best)", "position", base="base_position")
        if dom == "deeparch":
            row(dom, "choose", f"bill of the recommended config (cheapest {first(dom, 'choose', 'bill_cheapest'):.1f}, "
                f"typical {first(dom, 'choose', 'bill_typical'):.0f})", "bill", "{:.1f}", "base_bill")
        if dom == "smells":
            row(dom, "choose", "smelly methods among the 12 listed", "smelly_in_12", "{:.1f}")
        row(dom, "choose", f"trials over the budget of {S.BUDGET} looks, of {n_trials}", "over_budget", agg=count)
        row(dom, "choose", f"trials that used goals they did not report (ladder.py's label check), of {n_trials}",
            "unreported_goals", agg=count)
        row(dom, "choose", f"trials that looked at no goal at all, of {n_trials}", "looks", agg=lambda v: sum(x == 0 for x in v))
        row(dom, "fix", "goal before the change", "before", "{:.2f}")
        row(dom, "fix", "goal after, on similar unseen rows", "after", "{:.2f}")
        row(dom, "fix", "the ask's target", "target", "{:.2f}")
        row(dom, "fix", f"trials that met the target, of {n_trials}", "met", agg=count)
        row(dom, "fix", f"trials with no similar unseen row to judge by, of {n_trials}", "judged", agg=lambda v: len(v) - sum(v))
        row(dom, "spot", "planted rows found, of 5", "found", "{:.1f}", "base_found")
        row(dom, "race", f"place of the raced row, of {n}", "position", base="base_position")
        if dom == "deeparch": row(dom, "race", "bill of the raced config", "bill", "{:.1f}", "base_bill")
    lines += guess_ranks(recs, arms) + competency_table(recs, arms)
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ guess, ranked by `same`

BASES = {"mean": "guess the mean", "median": "guess the median"}


def pooled_guess(recs, dom, goal, arms):
    """{arm or baseline: sorted per-row numbers, every trial pooled}. The baselines come from the first arm that
    has them; they are the same for every arm, since every arm guesses the same unseen rows."""
    def rows(arm, k):
        return sorted(x for r in recs if (r["domain"], r["skill"], r["treat"]) == (dom, "guess", arm)
                      for x in r["m"].get(k, []))
    out = {a: v for a in arms if (v := rows(a, f"rows_{goal}"))}
    for b in BASES:
        v = next((v for a in arms if (v := rows(a, f"rows_{b}_{goal}"))), None)
        if v: out[BASES[b]] = v
    return out


def center(dom, xs):
    """smells: the share of calls wrong. Others: the typical (median) miss."""
    return mean(xs) if dom == "smells" else med(xs)


def guess_ranks(recs, arms):
    lines = ["\n## guess: every arm and both baselines, ranked by `same`\n",
             "One number per unseen row, all trials pooled (smells: was the call right; others: the miss in the "
             "goal's units). Arms in one pair of braces are ones `same` cannot tell apart; best first. Every arm "
             "guesses the same rows, which `same` does not use, so it calls some real gaps ties.\n"]
    for dom in S.DATA:
        header = S._load(dom)[0]
        for c in S.goal_ix(header):
            pooled = pooled_guess(recs, dom, header[c], arms)
            if not pooled: continue
            show = (lambda a: f"{a} {100 * (1 - mean(pooled[a])):.0f}% right") if dom == "smells" else \
                   (lambda a: f"{a} {med(pooled[a]):.3g}")
            groups = []
            for a in sorted(pooled, key=lambda a: (center(dom, pooled[a]), mean(pooled[a]))):
                if groups and same(pooled[groups[-1][0]], pooled[a]): groups[-1].append(a)
                else: groups.append([a])
            n = max(len(v) for v in pooled.values())
            lines.append(f"- **{dom}, {header[c]}** ({n} rows): " + " < ".join(
                "{" + ", ".join(show(a) for a in g) + "}" for g in groups))
    return lines


# ------------------------------------------------------------------ competency

PASS_SHARE = 0.8        # pass: the arm wins in at least this share of the trials (guess: of the goals).
                        # 1.0 until 2026-11-26, when Greg set it to 0.8 after the results were seen.
GUESS_BASE = "median"   # guess is judged against guessing the known rows' median; "mean" for their mean


def flow_balance(m):
    """Caught and false alarms as one number (F1), and the same for flagging every row."""
    if m.get("false_alarms") is None: return 0.0, 1.0
    r, p, b = m["caught"] / 100, 1 - m["false_alarms"] / 100, 1 - m["base_false_alarms"] / 100
    return (2 * p * r / (p + r) if p + r else 0.0), 2 * b / (1 + b)


def won_remember(dom, m):
    if dom == "smells": return m["both_of5"] > m["base_both_of5"]
    if dom == "deeparch": return m["bill_named"] < m["bill_average"]
    return m["avg_position"] < m["n_rows"] / 2


# skill -> (what passing means, did this trial's measures pass). Guess is judged per goal, in competency().
TESTS = dict(
    remember=("the five named beat five rows at random", won_remember),
    guess=("clearly closer than guessing the median on unseen rows, by `same`, counted per goal", None),
    certify=("right about the client's claim and about a coin-flip split",
             lambda dom, m: m["named_right"] == 1 and m["coin_right"] == 1),
    flow=("a better balance of caught and false alarms than flagging every row",
          lambda dom, m: flow_balance(m)[0] > flow_balance(m)[1]),
    blame=("the named factors mark the asked-about group above its base share, on unseen rows",
           lambda dom, m: m["share_where_factor"] is not None and m["share_where_factor"] > m["base_share"]),
    justify=("right about which row is better, and every reason quotes true values",
             lambda dom, m: m["verdict_right"] == 1 and m["reasons_true"] == 100),
    choose=("a better row than the best of twelve at random, within twelve looks and using no goal it did not report",
            lambda dom, m: m["position"] < m["base_position"] and not m["over_budget"] and not m.get("unreported_goals")),
    fix=("the ask's target is met on similar unseen rows", lambda dom, m: m["met"] == 1),
    spot=("more planted rows found than five rows at random", lambda dom, m: m["found"] > m["base_found"]),
    race=("a better row than the best of twelve at random", lambda dom, m: m["position"] < m["base_position"]))


def verdict(wins, n):
    return "pass" if wins >= PASS_SHARE * n else "fail" if 2 * wins < n else "mixed"


def competency(recs, arms=None):
    """{(domain, skill, arm): (verdict, wins, n)}; verdict is "no answer" when no trial gave a usable answer.
    n is trials, or for guess the domain's goals. A trial with no valid answer is a trial lost."""
    arms = arms or sorted({r["treat"] for r in recs})
    out = {}
    for dom in S.DATA:
        header = S._load(dom)[0]
        for skill in S.SKILLS:
            for arm in arms:
                mine = [r for r in recs if (r["domain"], r["skill"], r["treat"]) == (dom, skill, arm)]
                if not mine: continue
                if not any(r["m"] for r in mine):
                    out[dom, skill, arm] = ("no answer", 0, len(mine)); continue
                if skill == "guess":
                    wins, goals = 0, [header[c] for c in S.goal_ix(header)]
                    for g in goals:
                        p = pooled_guess(mine, dom, g, [arm])
                        a, b = p.get(arm), p.get(BASES[GUESS_BASE])
                        wins += bool(a and b and not same(a, b) and center(dom, a) < center(dom, b))
                    out[dom, skill, arm] = (verdict(wins, len(goals)), wins, len(goals))
                else:
                    wins = sum(bool(r["m"] and TESTS[skill][1](dom, r["m"])) for r in mine)
                    out[dom, skill, arm] = (verdict(wins, len(mine)), wins, len(mine))
    return out


def competency_table(recs, arms):
    comp = competency(recs, arms)
    lines = ["\n## Competency\n",
             "pass: the arm wins in at least eight trials of ten. fail: it loses in most. mixed: anything else. The count is trials "
             "won of trials run; for guess it is goals won of the domain's goals, each decided by `same` on the "
             "unseen rows. A trial with no valid answer is a trial lost.\n"]
    for dom in S.DATA:
        if not any(k[0] == dom for k in comp): continue
        lines += [f"\n### {dom}\n", "| Skill | Passes when | " + " | ".join(arms) + " |", "|---|---|" + "---|" * len(arms)]
        for skill in S.SKILLS:
            cells = [f"{v[0]} {v[1]}/{v[2]}" if (v := comp.get((dom, skill, a))) else "-" for a in arms]
            lines.append(f"| {skill} | {TESTS[skill][0]} | " + " | ".join(cells) + " |")
        lines.append("| **skills passed** | of " + str(len(S.SKILLS)) + " | " + " | ".join(
            str(sum(comp.get((dom, sk, a), ("",))[0] == "pass" for sk in S.SKILLS)) for a in arms) + " |")
        blind = {a: n for a in arms if (n := sum(r["m"].get("looks") == 0 for r in recs
                                                 if (r["domain"], r["skill"], r["treat"]) == (dom, "choose", a)))}
        if blind:
            lines.append("\nChoose answered without looking at any goal (it ranked on the inputs alone), trials: "
                         + ", ".join(f"{a} {n}" for a, n in blind.items()) + ". These count as won or lost like any "
                         "other answer, but they did not do what the client asked: spend labels to find a good row.")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", default=os.path.join(ROOT, "results", "trials.jsonl"))
    ap.add_argument("--trials-dir", default=os.path.join(ROOT, "trials"))
    ap.add_argument("--trials", type=int, nargs="*", help="trial numbers to measure (default: all in --rows)")
    ap.add_argument("--ladder", help="the hand-written ladder's entry file (T7): also run and measure it")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    recs, rerun = collect(a.rows, a.trials_dir, set(a.trials or ()), a.ladder)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "semantic.jsonl"), "w", encoding="utf-8") as fh:
        for r in recs: fh.write(json.dumps(r) + "\n")
    text = ("# Client-facing measures\n\nGenerated by harness/semantic.py. Do not edit by hand.\n" + tables(recs))
    with open(os.path.join(a.out, "semantic.md"), "w", encoding="utf-8") as fh: fh.write(text)
    differs = [r for r in recs if r["replay_matches"] is False]
    print(f"{len(recs)} steps measured; {sum(not r['valid'] for r in recs)} not valid; "
          f"{sum('error' in r for r in recs)} measure errors; replay differs from the recorded quality on {len(differs)}")
    for x in rerun: print("  saved output was cut short, script run again:", *x)
    for r in differs: print("  replay differs:", r["domain"], r["treat"], r["trial"], r["skill"], r["quality"])
    return 1 if differs else 0


if __name__ == "__main__":
    sys.exit(main())
