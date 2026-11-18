"""The scorer and the prompts: prompts carry no method and no row number, the
scorer rewards right answers and refuses malformed ones, ties are scored
evenly, and prepared files repeat.
Run: python3 -m pytest -q harness/tests   (or: python3 harness/tests/test_score.py)"""
import json, os, re, shutil, sys, tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "harness"))
import ladder, score  # noqa: E402

BANNED = re.compile(r"\b(neighbo\w*|ranges?|trees?|statistic\w*|distances?|clusters?)\b|Skill \d+ of 10", re.I)
DOMAINS = list(score.DATA)


def run(domain, skill, result, trial=1):
    d = tempfile.mkdtemp()
    key = score.prepare(domain, skill, trial, score.SKILLS.index(skill) + 1, d)
    s = score.score(domain, skill, "some output\nRESULT " + json.dumps(result), key)
    shutil.rmtree(d)
    return s, key


def truth(domain, trial=1):
    """What a script is shown for every skill but guess: the training rows, their distances, best first."""
    h, rows = score.seen(domain, trial)
    d = score.d2h(h, rows)
    return h, rows, d, sorted(range(len(d)), key=lambda i: d[i])


def full(domain):
    h, rows = score.load(domain)
    return h, rows, score.d2h(h, rows)


def test_asks_read_verbatim_from_requirements():
    for dom in DOMAINS:
        a = ladder.asks(dom)
        assert len(a) == 10 and all(x and not x.startswith('"') for x in a)
    text = open(os.path.join(ROOT, "docs", "requirements.md"), encoding="utf-8").read()
    for dom in DOMAINS:
        assert all(f'"{x}"' in text for x in ladder.asks(dom))


def test_prompts_carry_no_method_and_no_row_number():
    for dom in DOMAINS:
        for treat in ("T1", "T2", "T3", "T4"):
            d = tempfile.mkdtemp()
            prior = []
            for step in range(10):
                p = ladder.prompt_for(dom, treat, step, prior, d)
                own = p.replace(ladder.asks(dom)[step], "")      # the client's words are theirs
                assert not BANNED.search(own), (dom, treat, step, BANNED.search(own).group())
                for trial in (1, 2, 3):                          # no prepared row number leaks into a prompt
                    key = score.prepare(dom, score.SKILLS[step], trial, step + 1, d)
                    note = score.output_note(dom, score.SKILLS[step])
                    assert not any(re.search(rf"\b{n}\b", note) for n in key["args"] if n > 12), (dom, step)
                open(os.path.join(d, f"ask{step + 1}.py"), "w").write("x = 1\n")
                prior.append(f"ask{step + 1}.py")
            assert ("Reuse them" in p) == ladder.TREATMENTS[treat]["reuse"]
            assert ("ask9.py" in p) == ladder.TREATMENTS[treat]["reuse"]
            shutil.rmtree(d)
    assert not BANNED.search(ladder.SYSTEM + ladder.CONVENTION)


def test_ezr_prompt_carries_the_library_with_budget_12():
    p = ladder.prompt_for("smells", "T5", 0, [], tempfile.gettempdir())
    assert "--- ezr.py ---" in p and "class Tbl(" in p and "def acquirer(" in p and "budget=12 " in p
    assert "Use it: import from it rather than rewriting what it already does." in p   # an instruction, not an
    assert "You may import it" not in p                                               # offer: the pilot's T5 used none
    assert "Reuse them" not in ladder.prompt_for("smells", "T5", 3, ["ask1.py"], tempfile.gettempdir())


def test_ranks_are_tie_aware():
    d = [0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert score.better(d) == [0, 0, 2, 2, 4, 4, 4, 4, 4]
    assert score.pick_quality(d, 0) == score.pick_quality(d, 1) == 1.0
    assert score.pick_quality(d, 2) == score.pick_quality(d, 3) == 0.5
    assert score.best_quarter(d) == {0, 1} and score.worst_quarter(d) == {4, 5, 6, 7, 8}   # a tied group is in or out whole
    assert score.tied(d, "best") == [0, 1] and score.tied(d, "middle") == [4, 5, 6, 7, 8]


def test_smells_has_three_rank_levels_and_every_tied_best_row_scores_one():
    h, rows, d = full("smells")
    both = [i for i, r in enumerate(rows) if r[h.index("Is_LM+")] == "1" and r[h.index("Is_FE+")] == "1"]
    assert len(set(d)) == 3 and len(both) == 100 and sorted(score.tied(d, "best")) == both
    assert len(score.best_quarter(d)) == 202                                        # 100 with both flags + 102 with one
    h, rows, d, order = truth("smells")                                             # the same three levels in the training rows
    both = [i for i, r in enumerate(rows) if r[h.index("Is_LM+")] == "1" and r[h.index("Is_FE+")] == "1"]
    assert len(set(d)) == 3 and len(both) > 60 and sorted(score.tied(d, "best")) == both
    assert all(score.pick_quality(d, i) == 1.0 for i in both)
    assert run("smells", "remember", {"best": both[-5:]})[0]["quality"] == 1.0
    assert run("smells", "remember", {"best": both[:2]})[0]["quality"] == 0.4      # three missing rows score 0


def test_remember_best_and_worst():
    for dom in ("deeparch", "xomo"):
        _, _, _, order = truth(dom)
        assert run(dom, "remember", {"best": order[:5]})[0]["quality"] >= 0.99
        assert run(dom, "remember", {"best": order[-5:]})[0]["quality"] == 0.0


def test_guess_truth_scores_one_and_no_guess_scores_zero():
    for dom in DOMAINS:
        h, rows, _ = full(dom)
        d = tempfile.mkdtemp()
        key = score.prepare(dom, "guess", 1, 2, d)
        assert key["hidden"] == list(score.split(dom, 1)[1])          # the trial's one test set
        gs = score.goal_ix(h)
        g = {str(i): {h[c]: float(rows[i][c]) for c in gs} for i in key["hidden"]}
        assert score.score(dom, "guess", "RESULT " + json.dumps({"guesses": g}), key)["quality"] == 1.0
        assert score.score(dom, "guess", "RESULT " + json.dumps({"guesses": {}}), key)["quality"] == 0.0
        hidden = score.read(os.path.join(d, "data.csv"))[1]
        n = round(0.2 * len(rows))                                    # the test set: one row in five
        assert sum(all(r[c] == "?" for c in gs) for r in hidden) == len(key["hidden"]) == n
        assert key["hidden"] == score.prepare(dom, "guess", 1, 2, d)["hidden"]            # the same rows each time
        right = score.score(dom, "guess", "RESULT " + json.dumps({"guesses": g}), key)
        none = score.score(dom, "guess", "RESULT " + json.dumps({"guesses": {}}), key)
        assert right["row_errors"] == [0.0] * n and len(right["mean_errors"]) == n       # one number per hidden row
        assert none["row_errors"] == none["mean_errors"] and max(none["mean_errors"]) > 0  # no guess is the mean
        assert all(0 <= x <= 1 for x in none["mean_errors"])                              # a share of the spread
        one = dict(g); i = key["hidden"][3]; c = gs[0]
        lo, hi = min(float(r[c]) for r in rows), max(float(r[c]) for r in rows)
        one[str(i)] = dict(g[str(i)], **{h[c]: float(rows[i][c]) + (hi - lo) / 2})
        errs = score.score(dom, "guess", "RESULT " + json.dumps({"guesses": one}), key)["row_errors"]
        assert abs(errs[3] - 0.5 / len(gs)) < 1e-6 and sum(errs) == errs[3]             # off by half a spread, one goal
        assert "row_errors" not in score.score(dom, "remember", 'RESULT {"best": [0, 1, 2, 3, 4]}', key)
        if dom == "smells":                                           # goals are 0 or 1: |actual| is often 0
            assert right["row_mre"] is None and none["mean_mre"] is None
        else:                                                         # the lecturer's measure, per hidden row
            assert right["row_mre"] == [0.0] * n and none["row_mre"] == none["mean_mre"] and min(none["mean_mre"]) >= 0
            double = {str(j): {h[k]: 2 * float(rows[j][k]) for k in gs} for j in key["hidden"]}
            got = score.score(dom, "guess", "RESULT " + json.dumps({"guesses": double}), key)["row_mre"]
            assert all(abs(x - 1.0) < 1e-6 for x in got)              # twice the actual value is 100% off
        shutil.rmtree(d)


def test_certify_against_the_course_same():
    for dom in DOMAINS:
        d = tempfile.mkdtemp()
        key = score.prepare(dom, "certify", 1, 3, d)
        s = score.score(dom, "certify", 'RESULT {"named": "DIFFERENT", "coin": "SAME"}', key)
        flip = score.score(dom, "certify", 'RESULT {"named": "SAME", "coin": "DIFFERENT"}', key)
        assert s["valid"] and "truth" in s["note"] and s["quality"] + flip["quality"] == 1.0
        assert score.read(os.path.join(d, "data.csv"))[0][-1] == "coin"
        shutil.rmtree(d)
    assert sum(score.split_mask("xomo")) == 500                 # above the median: half the rows
    assert "RISKS- only" in score.output_note("xomo", "certify")


def test_flow_perfect_flags_score_one():
    for dom in DOMAINS:
        _, _, dist, _ = truth(dom)
        d = tempfile.mkdtemp()
        key = score.prepare(dom, "flow", 1, 4, d)
        good = score.best_quarter(dist)
        flagged = [j for j, i in enumerate(key["perm"]) if i in good]
        assert score.score(dom, "flow", "RESULT " + json.dumps({"flagged": flagged}), key)["quality"] == 1.0
        assert score.score(dom, "flow", 'RESULT {"flagged": []}', key)["quality"] == 0.0
        shutil.rmtree(d)


def test_blame_uses_the_end_the_client_asks_about():
    h, rows, d = full("deeparch")
    c = h.index("conv_2_num_filters")
    worst = score.worst_quarter(d) & set(score.split("deeparch", 1)[1])   # blame is scored on the test rows
    costly = max("01", key=lambda v: sum(rows[i][c] == v for i in worst))
    hi = run("deeparch", "blame", {"factors": [{"column": "conv_2_num_filters", "value": int(costly)}]})[0]
    lo = run("deeparch", "blame", {"factors": [{"column": "conv_2_num_filters", "value": 1 - int(costly)}]})[0]
    assert hi["valid"] and hi["quality"] > lo["quality"] == 0.0 and "worst" in hi["note"]
    s = run("smells", "blame", {"factors": [{"column": "LOC_method", "lo": 51, "hi": 100000}, {"column": "nonesuch", "value": 1}]})[0]
    assert s["valid"] and 0 < s["quality"] <= 0.5 and "best" in s["note"]


def test_justify_rows_come_from_the_harness():
    for dom in DOMAINS:
        h, rows, d, _ = truth(dom)
        c = score.input_ix(h)[0]
        d0 = tempfile.mkdtemp()
        key = score.prepare(dom, "justify", 1, 6, d0)
        a, b = key["args"]
        assert d[a] == min(d) and b in score.tied(d, "middle") and d[a] < d[b]
        res = {"better": "a", "reasons": [{"column": h[c], "a": rows[a][c], "b": rows[b][c]}]}
        assert score.score(dom, "justify", "RESULT " + json.dumps(res), key)["quality"] == 1.0
        res = {"better": "b", "reasons": [{"column": "nonesuch", "a": 1, "b": 2}]}
        assert score.score(dom, "justify", "RESULT " + json.dumps(res), key)["quality"] == 0.0
        shutil.rmtree(d0)
    h, rows, _, _ = truth("smells")                             # smells: both flags against neither
    key = run("smells", "justify", {})[1]
    flags = lambda i: (rows[i][h.index("Is_LM+")], rows[i][h.index("Is_FE+")])
    assert flags(key["a"]) == ("1", "1") and flags(key["b"]) == ("0", "0")


def test_choose_budget_and_pick():
    for dom in DOMAINS:
        _, _, _, order = truth(dom)
        ok = run(dom, "choose", {"labelled": order[:12], "picks": order[:6]})[0]
        assert ok["quality"] == 1.0
        over = run(dom, "choose", {"labelled": order[:13], "picks": order[:6]})[0]
        assert over["valid"] and over["quality"] == 0.0


def test_fix_closes_the_gap_to_the_asks_own_target():
    for dom in DOMAINS:
        h, rows, d, order = truth(dom)
        xs = score.input_ix(h)
        key = run(dom, "fix", {})[1]
        train, test = score.split(dom, 1)
        _, every, _ = full(dom)
        bad, target = score.fix_measure(dom, 1)
        assert bad[train[key["row"]]] > target                  # the row handed over needs fixing; it is a training row
        donor = min(test, key=lambda i: (bad[i], i))            # become a real row the script never saw
        s = run(dom, "fix", {"changes": {h[i]: every[donor][i] for i in xs}})[0]
        assert s["valid"] and s["quality"] > 0.5, (dom, s)
        seen_only = min(train, key=lambda i: (bad[i], i))       # copying a training row earns nothing by itself:
        if not any(all(score.close(every[seen_only][i], every[j][i]) for i in xs) for j in test):   # no test row is its twin
            assert run(dom, "fix", {"changes": {h[i]: every[seen_only][i] for i in xs}})[0]["note"] == "no test row has the changed values"
        assert run(dom, "fix", {"changes": {h[score.goal_ix(h)[0]]: 0}})[0]["quality"] == 0.0   # goals are not inputs
        assert run(dom, "fix", {"changes": {h[xs[0]]: "no-such-value"}})[0]["quality"] == 0.0
    h, rows, _, _ = truth("smells")
    assert (rows[run("smells", "fix", {})[1]["row"]][h.index("Is_LM+")]) == "1"
    assert score.fix_measure("smells", 1)[1] == 0.0
    bad, target = score.fix_measure("xomo", 1)
    bad = [bad[i] for i in score.split("xomo", 1)[0]]                            # the quarter is of the rows the script is shown
    assert sum(b > target for b in bad) < 200 <= sum(b >= target for b in bad)   # the riskiest quarter (RISKS- has ties)


def test_xomo_ignored_columns_cannot_be_fixed_or_planted():
    h, _ = score.load("xomo")
    names = [h[i] for i in score.input_ix(h)]
    assert not {"AAX", "BX", "PRX"} & set(names) and {"CPLx", "FLEx", "LTEx", "PLEx"} <= set(names)
    assert run("xomo", "fix", {"changes": {"AAX": 1}})[0]["quality"] == 0.0


def test_smells_planted_rows_are_found_by_plain_outlier_measures():
    """The first planting (each input from a different real row) hid the rows: no plain measure ranked one in the
    top 5, and every script in the shakedown scored 0. A planted row must now top two plain measures."""
    for trial in (1, 2, 3):
        d0 = tempfile.mkdtemp()
        key = score.prepare("smells", "spot", trial, 9, d0)
        h, got = score.read(os.path.join(d0, "data.csv"))
        shutil.rmtree(d0)
        xs = score.input_ix(h)
        X = [[float(r[c]) for c in xs] for r in got]
        mu = [sum(c) / len(c) for c in zip(*X)]
        sd = [(sum((v - m) ** 2 for v in c) / len(c)) ** .5 or 1 for c, m in zip(zip(*X), mu)]
        Z = [[(v - m) / s for v, m, s in zip(r, mu, sd)] for r in X]
        far = [sum(abs(v) for v in r) for r in Z]                                     # distance from the average row
        alone = [min(sum((a - b) ** 2 for a, b in zip(r, q)) for j, q in enumerate(Z) if j != i)
                 for i, r in enumerate(Z)]                                            # distance to the nearest row
        for measure in (far, alone):
            top = sorted(range(len(Z)), key=lambda i: -measure[i])[:5]
            assert sorted(top) == key["planted"], (trial, top, key["planted"])
        h0, rows = score.seen("smells", trial)                 # each planted row: a real row with N_ODD inputs out of range
        hi = [max(float(r[c]) for r in rows) for c in xs]
        for i in key["planted"]:
            assert sum(float(got[i][c]) > m for c, m in zip(xs, hi)) == score.N_ODD
            assert [got[i][c] for c in score.goal_ix(h)] in [[r[c] for c in score.goal_ix(h)] for r in rows]


def test_spot_finds_planted_rows():
    for dom, extra in (("smells", 5), ("deeparch", 0), ("xomo", 0)):
        h, rows, d, _ = truth(dom)
        d0 = tempfile.mkdtemp()
        key = score.prepare(dom, "spot", 1, 9, d0)
        got = score.read(os.path.join(d0, "data.csv"))[1]
        assert len(got) == len(rows) + extra == key["n"] and len(set(key["planted"])) == 5
        assert score.score(dom, "spot", "RESULT " + json.dumps({"strange": key["planted"]}), key)["quality"] == 1.0
        others = [i for i in range(len(got)) if i not in key["planted"]][:5]
        assert score.score(dom, "spot", "RESULT " + json.dumps({"strange": others}), key)["quality"] == 0.0
        if not extra:                                           # inputs untouched, goals changed, only in planted rows
            xs, gs = score.input_ix(h), score.goal_ix(h)
            changed = [i for i in range(len(rows)) if got[i] != rows[i]]
            assert changed == key["planted"]
            assert all([got[i][c] for c in xs] == [rows[i][c] for c in xs] for i in changed)
            assert all([got[i][c] for c in gs] != [rows[i][c] for c in gs] for i in changed)
        shutil.rmtree(d0)


def test_race_needs_the_true_best_first():
    _, _, _, order = truth("xomo")
    assert run("xomo", "race", {"ranks": {"picker": 1, "random": 1, "best": 0}, "pick": order[0]})[0]["quality"] == 1.0
    assert run("xomo", "race", {"ranks": {"picker": 0, "random": 1, "best": 1}, "pick": order[0]})[0]["quality"] == 0.0


def test_smells_choose_is_at_ceiling_and_the_others_are_not():
    assert score.random_baseline("smells") > 0.9
    assert score.random_baseline("deeparch") < 0.9 and score.random_baseline("xomo") < 0.9


def test_malformed_results_are_invalid_not_crashes():
    for skill in score.SCORERS:
        for out in ["no result line", "RESULT not json", 'RESULT ["a list"]', 'RESULT {"best": "x"}',
                    'RESULT {"strange": [99999]}', 'RESULT {"changes": 3, "better": 1}']:
            d = tempfile.mkdtemp()
            key = score.prepare("smells", skill, 1, 1, d)
            s = score.score("smells", skill, out, key)
            assert s["valid"] is False and s["quality"] == 0.0, (skill, out, s)
            shutil.rmtree(d)


def test_prepare_repeats_per_trial_and_differs_across_trials():
    for dom in DOMAINS:
        for step, skill in enumerate(score.SKILLS, 1):
            a, b, c = tempfile.mkdtemp(), tempfile.mkdtemp(), tempfile.mkdtemp()
            ka, kb, kc = (score.prepare(dom, skill, t, step, x) for t, x in ((3, a), (3, b), (4, c)))
            assert ka == kb and ka["sha256"] == kb["sha256"]
            assert ka["sha256"] != kc["sha256"]                 # every trial has its own test set, so its own files
            for x in (a, b, c): shutil.rmtree(x)
    assert score.load("smells")[1][0] == score.load("smells")[1][0]     # prepare never alters the loaded data
    assert all("?" not in r for r in score.load("xomo")[1])


def test_one_test_set_per_trial_and_no_script_sees_its_goals():
    """One row in five is held out per (domain, trial), the same rows for every step and treatment. Guess gets
    them with the goals hidden; no other file holds a test row at all."""
    for dom in DOMAINS:
        h, rows, _ = full(dom)
        gs = score.goal_ix(h)
        train, test = score.split(dom, 1)
        assert sorted(train + test) == list(range(len(rows))) and len(test) == round(score.TEST_SHARE * len(rows))
        assert score.split(dom, 1) == score.split(dom, 1) and score.split(dom, 2)[1] != test
        held = {tuple(rows[i]) for i in test} - {tuple(rows[i]) for i in train}      # test rows with no training twin
        assert len(held) > 0.9 * len(test)
        for step, skill in enumerate(score.SKILLS, 1):
            d = tempfile.mkdtemp()
            key = score.prepare(dom, skill, 1, step, d)
            got = score.read(os.path.join(d, "data.csv"))[1]
            shutil.rmtree(d)
            if skill == "guess":
                assert len(got) == len(rows) and [i for i, r in enumerate(got) if r[gs[0]] == "?"] == list(test)
                assert all(got[i] == rows[i] for i in train)
            else:
                assert len(got) == len(train) + (score.N_PLANTED if (dom, skill) == ("smells", "spot") else 0)
                assert not {tuple(r[:len(h)]) for r in got} & held, (dom, skill)


def test_blame_and_fix_are_scored_on_rows_the_script_never_saw():
    h, rows, d = full("deeparch")
    train, test = score.split("deeparch", 1)
    c = score.input_ix(h)[0]
    key = run("deeparch", "blame", {})[1]
    one = {"factors": [{"column": h[c], "value": rows[test[0]][c]}]}
    s = score.score("deeparch", "blame", "RESULT " + json.dumps(one), key)
    assert s["valid"] and f"on {len(test)} test rows" in s["note"]
    worst = score.worst_quarter(d)
    hit = [i for i in test if score.close(rows[test[0]][c], rows[i][c])]            # the lift, worked out by hand
    base = len(worst & set(test)) / len(test)
    lift = (len(set(hit) & worst) / len(hit)) / base
    assert abs(s["quality"] - max(0.0, min(1.0, (lift - 1) / (1 / base - 1)))) < 1e-4
    none = {"factors": [{"column": h[c], "value": "a-value-no-test-row-has"}]}
    assert score.score("deeparch", "blame", "RESULT " + json.dumps(none), key)["quality"] == 0.0


def test_certify_truth_is_taken_over_all_rows():
    for dom in DOMAINS:
        d = tempfile.mkdtemp()
        key = score.prepare(dom, "certify", 1, 3, d)
        h, got = score.read(os.path.join(d, "data.csv"))
        shutil.rmtree(d)
        train = score.split(dom, 1)[0]
        assert len(key["coin"]) == len(score.load(dom)[1]) and [r[-1] for r in got] == [key["coin"][i] for i in train]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
