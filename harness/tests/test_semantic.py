"""The client-facing measures: a perfect answer reads as perfect in the client's units, a know-nothing answer
reads as the baseline, and no measure disagrees with the 0..1 quality it sits beside.
Run: python3 -m pytest -q harness/tests   (or: python3 harness/tests/test_semantic.py)"""
import json, os, shutil, sys, tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "harness"))
import score, semantic  # noqa: E402

DOMAINS = list(score.DATA)
TRIAL = 1


def run(domain, skill, result, trial=TRIAL):
    """One step's record, as semantic.measure makes it, for a RESULT we write ourselves."""
    d = tempfile.mkdtemp()
    key = score.prepare(domain, skill, trial, score.SKILLS.index(skill) + 1, d)
    rec = semantic.measure(domain, "T0", trial, score.SKILLS.index(skill) + 1, skill,
                           "some output\nRESULT " + json.dumps(result), key)
    shutil.rmtree(d)
    return rec, key


def shown(domain, trial=TRIAL):
    """The training rows, their distances, and their order, best first."""
    h, rows = score.seen(domain, trial)
    d = score.d2h(h, rows)
    return h, rows, d, sorted(range(len(d)), key=lambda i: d[i])


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol


def test_remember_the_true_best_five():
    for dom in DOMAINS:
        h, rows, d, order = shown(dom)
        m = run(dom, "remember", {"best": order[:5]})[0]["m"]
        assert m["avg_position"] <= 5 and m["n_rows"] == len(rows)
    m = run("smells", "remember", {"best": shown("smells")[3][:5]})[0]["m"]
    assert m["both_of5"] == 5 and 0 < m["base_both_of5"] < 5
    m = run("deeparch", "remember", {"best": shown("deeparch")[3][:5]})[0]["m"]
    assert close(m["bill_named"], m["bill_cheapest5"]) and m["bill_named"] < m["bill_average"]


def test_remember_the_worst_five_reads_badly():
    h, rows, d, order = shown("deeparch")
    m = run("deeparch", "remember", {"best": order[-5:]})[0]["m"]
    assert m["bill_named"] > m["bill_average"] and m["avg_position"] > len(rows) / 2


def guesses(domain, how, trial=TRIAL):
    h, rows = score.load(domain)
    hidden = score.split(domain, trial)[1]
    known = [i for i in range(len(rows)) if i not in set(hidden)]
    gs = score.goal_ix(h)
    avg = {c: sum(score.num(rows[i][c]) for i in known) / len(known) for c in gs}
    return {str(i): {h[c]: (score.num(rows[i][c]) if how == "truth" else avg[c]) for c in gs} for i in hidden}, h, gs


def test_guess_the_truth_misses_by_nothing():
    for dom in DOMAINS:
        g, h, gs = guesses(dom, "truth")
        rec = run(dom, "guess", {"guesses": g})[0]
        m = rec["m"]
        assert rec["quality"] == 1.0 and max(m["per_row"]) == 0
        for c in gs:
            if dom == "smells": assert m[f"right_{h[c]}"] == 100
            else: assert m[f"abs_{h[c]}"] == 0 and m[f"off_{h[c]}"] == 0


def test_guess_the_average_reads_as_the_baseline():
    for dom in DOMAINS:
        g, h, gs = guesses(dom, "average")
        m = run(dom, "guess", {"guesses": g})[0]["m"]
        assert m["per_row"] == m["per_row_base"]
        for c in gs:
            if dom == "smells": assert close(m[f"right_{h[c]}"], m[f"base_right_{h[c]}"])
            else: assert close(m[f"abs_{h[c]}"], m[f"base_abs_{h[c]}"]) and m[f"base_abs_{h[c]}"] > 0
    m = run("xomo", "guess", {"guesses": {}})[0]["m"]          # a missing guess is measured as the average too
    assert m["per_row"] == m["per_row_base"]


def test_guess_smells_counts_calls_right():
    g, h, gs = guesses("smells", "truth")
    first = next(iter(g))
    for name in g[first]: g[first][name] = 1 - g[first][name]      # one method, both labels wrong
    m = run("smells", "guess", {"guesses": g})[0]["m"]
    n = len(g)
    assert all(close(m[f"right_{h[c]}"], 100 * (n - 1) / n) for c in gs)


def test_certify_the_scorers_truth_is_right_and_its_opposite_wrong():
    flip = {"SAME": "DIFFERENT", "DIFFERENT": "SAME"}
    for dom in DOMAINS:
        probe, _ = run(dom, "certify", {"named": "SAME", "coin": "SAME"})
        truth = probe["m"]["truth_named"]
        assert run(dom, "certify", {"named": truth, "coin": "SAME"})[0]["m"]["named_right"] == 1
        assert run(dom, "certify", {"named": flip[truth], "coin": "SAME"})[0]["m"]["named_right"] == 0


def test_flow_the_best_quarter_exactly_and_everything():
    for dom in DOMAINS:
        h, rows, d, order = shown(dom)
        good = score.best_quarter(d)
        d0 = tempfile.mkdtemp()
        perm = score.prepare(dom, "flow", TRIAL, 4, d0)["perm"]; shutil.rmtree(d0)
        m = run(dom, "flow", {"flagged": [j for j, i in enumerate(perm) if i in good]})[0]["m"]
        assert m["caught"] == 100 and m["false_alarms"] == 0 and m["targets"] == len(good)
        m = run(dom, "flow", {"flagged": list(range(len(rows)))})[0]["m"]
        assert m["caught"] == 100 and close(m["false_alarms"], m["base_false_alarms"])


def test_blame_a_factor_every_row_has_reads_as_the_base_rate():
    for dom in DOMAINS:
        h, rows = score.load(dom)
        c = score.input_ix(h)[0]                                 # every input in all three files holds numbers
        vals = [score.num(r[c]) for r in rows]
        m = run(dom, "blame", {"factors": [{"column": h[c], "lo": min(vals), "hi": max(vals)}]})[0]["m"]
        assert close(m["share_where_factor"], m["base_share"]) and m["empty"] == 0
        m = run(dom, "blame", {"factors": [{"column": "no such column", "value": 1}]})[0]["m"]
        assert m["share_where_factor"] is None and m["empty"] == 1


def test_justify_right_and_wrong():
    for dom in DOMAINS:
        h, rows, d, order = shown(dom)
        _, key = run(dom, "justify", {"better": "a", "reasons": []})
        a, b = key["a"], key["b"]                                # a is tied for best, b is from the middle
        true = [{"column": h[0], "a": rows[a][0], "b": rows[b][0]}]
        m = run(dom, "justify", {"better": "a", "reasons": true})[0]["m"]
        assert m["verdict_right"] == 1 and m["reasons_true"] == 100
        m = run(dom, "justify", {"better": "b", "reasons": [{"column": h[0], "a": "nonsense", "b": "nonsense"}]})[0]["m"]
        assert m["verdict_right"] == (1 if d[a] == d[b] else 0) and m["reasons_true"] == 0


def test_choose_and_race_the_best_row_is_place_one():
    for dom in DOMAINS:
        h, rows, d, order = shown(dom)
        m = run(dom, "choose", {"labelled": order[:12], "picks": order[:12]})[0]["m"]
        assert m["position"] == 1 and m["over_budget"] == 0 and 1 < m["base_position"] < len(rows) / 4
        assert run(dom, "choose", {"labelled": order[:13], "picks": order[:1]})[0]["m"]["over_budget"] == 1
        m = run(dom, "race", {"ranks": {"picker": 0, "random": 5, "best": 0}, "pick": order[-1]})[0]["m"]
        assert m["position"] == max(score.better(d)) + 1 > m["base_position"]   # the worst row; smells ties many
    m = run("deeparch", "choose", {"labelled": [], "picks": shown("deeparch")[3][:1]})[0]["m"]
    assert close(m["bill"], m["bill_cheapest"]) and m["bill_cheapest"] < m["base_bill"] < m["bill_typical"]
    m = run("smells", "choose", {"labelled": [], "picks": shown("smells")[3][:12]})[0]["m"]
    assert m["pick_has_both"] == 1 and m["smelly_in_12"] == 12


def test_the_random_twelve_is_about_one_place_in_thirteen():
    h, rows, d, order = shown("xomo")                            # xomo has almost no ties
    base = semantic.random12("xomo", TRIAL, lambda i: semantic.position(d, i))
    assert abs(base - len(rows) / 13) < 0.1 * len(rows) / 13


def test_fix_no_change_is_no_improvement():
    for dom in DOMAINS:
        m = run(dom, "fix", {"changes": {}})[0]["m"]
        assert m["after"] is None and m["met"] == 0 and m["judged"] == 0 and m["before"] > m["target"]


def test_fix_agrees_with_the_scorer():
    """Copy every input of an unseen row: that row then judges the change. The gap closed, worked from the
    before, after and target this file reports, must be the scorer's quality."""
    for dom in DOMAINS:
        h, rows = score.load(dom)
        xs = score.input_ix(h)
        bad, target = score.fix_measure(dom, TRIAL)
        for j in score.split(dom, TRIAL)[1][:25]:
            rec = run(dom, "fix", {"changes": {h[i]: rows[j][i] for i in xs}})[0]
            m = rec["m"]
            assert m["judged"] == 1
            want = max(0.0, min(1.0, (m["before"] - m["after"]) / (m["before"] - m["target"])))
            assert abs(rec["quality"] - want) < 1e-3
            assert m["met"] == (m["after"] < m["target"] if dom == "xomo" else m["after"] <= m["target"])


def test_spot_planted_rows_found():
    for dom in DOMAINS:
        _, key = run(dom, "spot", {"strange": [0]})
        planted = key["planted"]
        m = run(dom, "spot", {"strange": planted})[0]["m"]
        assert m["found"] == 5 and 0 < m["base_found"] < 0.2
        others = [i for i in range(key["n"]) if i not in planted][:5]
        assert run(dom, "spot", {"strange": others})[0]["m"]["found"] == 0


def test_certify_the_coin_flip_is_judged_too():
    flip = {"SAME": "DIFFERENT", "DIFFERENT": "SAME"}
    for dom in DOMAINS:
        probe = run(dom, "certify", {"named": "SAME", "coin": "SAME"})[0]
        coin = "SAME" if probe["m"]["coin_right"] == 1 else "DIFFERENT"
        named = probe["m"]["truth_named"]
        assert run(dom, "certify", {"named": named, "coin": coin})[0]["m"]["coin_right"] == 1
        m = run(dom, "certify", {"named": named, "coin": flip[coin]})[0]["m"]
        assert m["coin_right"] == 0 and m["named_right"] == 1          # the two verdicts are judged apart


def test_race_is_measured_like_choose():
    for dom in DOMAINS:
        h, rows, d, order = shown(dom)
        race = run(dom, "race", {"ranks": {"picker": 0, "random": 5, "best": 0}, "pick": order[0]})[0]["m"]
        choose = run(dom, "choose", {"labelled": order[:1], "picks": order[:1]})[0]["m"]
        assert race["position"] == choose["position"] == 1 and close(race["base_position"], choose["base_position"])
        assert run(dom, "race", {"ranks": {"picker": 0, "random": 5, "best": 0}, "pick": "no such row"})[0]["m"] == {}
    m = run("deeparch", "race", {"ranks": {"picker": 0, "random": 5, "best": 0}, "pick": shown("deeparch")[3][0]})[0]["m"]
    assert close(m["bill"], m["bill_cheapest"]) and m["bill"] < m["base_bill"]


def test_guess_keeps_a_number_per_unseen_row_and_both_baselines():
    for dom in DOMAINS:
        g, h, gs = guesses(dom, "truth")
        m = run(dom, "guess", {"guesses": g})[0]["m"]
        for c in gs:
            assert len(m[f"rows_{h[c]}"]) == len(g) and max(m[f"rows_{h[c]}"]) == 0
            assert len(m[f"rows_mean_{h[c]}"]) == len(m[f"rows_median_{h[c]}"]) == len(g)
        m = run(dom, "guess", {"guesses": guesses(dom, "average")[0]})[0]["m"]
        assert all(m[f"rows_{h[c]}"] == m[f"rows_mean_{h[c]}"] for c in gs)
    m = run("xomo", "guess", {"guesses": guesses("xomo", "truth")[0]})[0]["m"]     # effort is skewed: the median
    assert m["mid_abs_EFFORT-"] < m["base_abs_EFFORT-"]                            # is the harder one to beat


def answers(dom, how):
    """A record for each of the ten skills: the right answer ("good"), or one that knows nothing ("poor")."""
    h, rows, d, order = shown(dom)
    good = how == "good"
    recs = [run(dom, "remember", {"best": order[:5] if good else order[-5:]})[0],
            run(dom, "guess", {"guesses": guesses(dom, "truth" if good else "average")[0]})[0]]
    probe = run(dom, "certify", {"named": "SAME", "coin": "SAME"})[0]["m"]
    coin = "SAME" if probe["coin_right"] == 1 else "DIFFERENT"
    wrong = {"SAME": "DIFFERENT", "DIFFERENT": "SAME"}
    recs.append(run(dom, "certify", {"named": probe["truth_named"] if good else wrong[probe["truth_named"]], "coin": coin})[0])
    d0 = tempfile.mkdtemp(); perm = score.prepare(dom, "flow", TRIAL, 4, d0)["perm"]; shutil.rmtree(d0)
    best = score.best_quarter(d)
    recs.append(run(dom, "flow", {"flagged": [j for j, i in enumerate(perm) if i in best] if good
                                  else list(range(len(rows)))})[0])
    recs.append(run(dom, "blame", {"factors": []})[0])                      # no factor: nothing to judge, a trial lost
    _, key = run(dom, "justify", {"better": "a", "reasons": []})
    a, b = key["a"], key["b"]
    recs.append(run(dom, "justify", {"better": "a", "reasons": [{"column": h[0], "a": rows[a][0], "b": rows[b][0]}]} if good
                    else {"better": "b", "reasons": [{"column": h[0], "a": "nonsense", "b": "nonsense"}]})[0])
    pick = order[0] if good else order[-1]
    recs += [run(dom, "choose", {"labelled": [pick], "picks": [pick]})[0], run(dom, "fix", {"changes": {}})[0]]
    planted = run(dom, "spot", {"strange": [0]})[1]
    recs.append(run(dom, "spot", {"strange": planted["planted"] if good
                                  else [i for i in range(planted["n"]) if i not in planted["planted"]][:5]})[0])
    recs.append(run(dom, "race", {"ranks": {"picker": 0, "random": 5, "best": 0}, "pick": pick})[0])
    return recs


def test_competency_right_answers_pass_and_know_nothing_answers_do_not():
    for dom in DOMAINS:
        comp = semantic.competency(answers(dom, "good"))
        for skill in ("remember", "guess", "certify", "flow", "justify", "choose", "spot", "race"):
            assert comp[dom, skill, "T0"][0] == "pass", (dom, skill, comp[dom, skill, "T0"])
        assert comp[dom, "fix", "T0"][0] == "fail"                          # no change meets no target
        comp = semantic.competency(answers(dom, "poor"))
        for skill in score.SKILLS:
            if skill == "justify" and comp[dom, skill, "T0"][0] == "mixed": continue
            assert comp[dom, skill, "T0"][0] == "fail", (dom, skill, comp[dom, skill, "T0"])


def test_competency_counts_trials_and_a_missing_answer_is_a_trial_lost():
    good = lambda t: run("xomo", "remember", {"best": shown("xomo", t)[3][:5]}, t)[0]
    d0 = tempfile.mkdtemp(); key = score.prepare("xomo", "remember", 3, 1, d0); shutil.rmtree(d0)
    crashed = semantic.measure("xomo", "T0", 3, 1, "remember", "it crashed", key)
    assert semantic.competency([good(1), good(2)])["xomo", "remember", "T0"] == ("pass", 2, 2)
    assert semantic.competency([good(1), good(2), crashed])["xomo", "remember", "T0"] == ("mixed", 2, 3)
    assert semantic.competency([good(1), crashed, crashed])["xomo", "remember", "T0"] == ("fail", 1, 3)
    assert semantic.competency([crashed])["xomo", "remember", "T0"][0] == "no answer"
    assert semantic.verdict(3, 3) == "pass" and semantic.verdict(2, 4) == "mixed" and semantic.verdict(1, 3) == "fail"


def saved_run(tmp, scripts):
    """A results file and a trials folder, as ladder.py leaves them, for remember on smells, trial 1."""
    h, rows, d, order = shown("smells")
    answer = "RESULT " + json.dumps({"best": order[:5]})
    rows_file = os.path.join(tmp, "trials.jsonl")
    with open(rows_file, "w") as f:
        for arm, out in scripts.items():
            folder = os.path.join(tmp, "trials", "smells", arm, "trial01")
            os.makedirs(folder)
            open(os.path.join(folder, "ask1.py"), "w").write(f"print({answer!r})\n")
            open(os.path.join(folder, "ask1.py.out.txt"), "w").write(out.replace("ANSWER", answer))
            f.write(json.dumps(dict(domain="smells", treat=arm, trial=1, step=1, skill="remember", quality=1.0)) + "\n")
    return rows_file, os.path.join(tmp, "trials")


def test_collect_reads_saved_outputs_and_runs_a_cut_short_one_again():
    tmp = tempfile.mkdtemp()
    rows_file, trials_dir = saved_run(tmp, {"T1": "some text\nANSWER\n", "T2": "x" * semantic.CUT, "T3": "it crashed"})
    recs, rerun = semantic.collect(rows_file, trials_dir)
    shutil.rmtree(tmp)
    by = {r["treat"]: r for r in recs}
    assert by["T1"]["m"]["both_of5"] == 5 and by["T1"]["replay_matches"]
    assert rerun == [("smells", "T2", 1, "remember")] and by["T2"]["m"]["both_of5"] == 5 and by["T2"]["replay_matches"]
    assert by["T3"]["m"] == {} and by["T3"]["replay_matches"] is False       # recorded 1.0, replays as 0: reported


def test_collect_runs_the_ladder_on_the_same_prepared_files():
    tmp = tempfile.mkdtemp()
    rows_file, trials_dir = saved_run(tmp, {"T1": "ANSWER\n"})
    os.makedirs(os.path.join(tmp, "machine"))
    ladder = os.path.join(tmp, "machine", "main.py")                         # a ladder with one rung
    open(ladder, "w").write("import sys\nif sys.argv[1] != 'remember': sys.exit(1)\n"
                            "print('RESULT {\"best\": [0, 1, 2, 3, 4]}')\n")
    recs, _ = semantic.collect(rows_file, trials_dir, ladder_file=ladder)
    shutil.rmtree(tmp)
    t7 = [r for r in recs if r["treat"] == "T7"]
    assert len(t7) == len(DOMAINS) * len(score.SKILLS) and {r["trial"] for r in t7} == {1}
    for r in t7:
        assert bool(r["m"]) == (r["skill"] == "remember") and r["replay_matches"] is None
    comp = semantic.competency(recs)
    assert comp["smells", "race", "T7"][0] == "no answer" and ("smells", "remember", "T7") in comp


def test_choose_a_step_flagged_for_unreported_goals_is_a_trial_lost():
    tmp = tempfile.mkdtemp()
    h, rows, d, order = shown("xomo")
    answer = "RESULT " + json.dumps({"labelled": order[:12], "picks": order[:12]})
    rows_file = os.path.join(tmp, "trials.jsonl")
    checks = {"T1": "ok", "T2": "FLAG: picks change when unreported goals are hidden", "T3": None}
    with open(rows_file, "w") as f:
        for arm, check in checks.items():
            folder = os.path.join(tmp, "trials", "xomo", arm, "trial01")
            os.makedirs(folder)
            open(os.path.join(folder, "ask7.py.out.txt"), "w").write(answer)
            f.write(json.dumps(dict(domain="xomo", treat=arm, trial=1, step=7, skill="choose", quality=1.0,
                                    label_check=check)) + "\n")
    recs, _ = semantic.collect(rows_file, os.path.join(tmp, "trials"))
    shutil.rmtree(tmp)
    by = {r["treat"]: r["m"] for r in recs}
    assert by["T1"]["unreported_goals"] == 0 and by["T2"]["unreported_goals"] == 1 and "unreported_goals" not in by["T3"]
    comp = semantic.competency(recs)
    assert comp["xomo", "choose", "T1"][0] == comp["xomo", "choose", "T3"][0] == "pass"
    assert comp["xomo", "choose", "T2"] == ("fail", 0, 1)                    # the best row, but not within the rules


def test_choose_with_no_labels_is_listed_apart():
    h, rows, d, order = shown("smells")
    recs = [run("smells", "choose", {"labelled": [], "picks": order[:12]})[0]]
    assert recs[0]["m"]["looks"] == 0
    text = "\n".join(semantic.competency_table(recs, ["T0"]))
    assert "without looking at any goal" in text and "T0 1" in text
    recs = [run("smells", "choose", {"labelled": order[:12], "picks": order[:12]})[0]]
    assert "without looking at any goal" not in "\n".join(semantic.competency_table(recs, ["T0"]))


def test_an_output_with_no_result_has_no_measures():
    d = tempfile.mkdtemp()
    key = score.prepare("smells", "remember", TRIAL, 1, d); shutil.rmtree(d)
    rec = semantic.measure("smells", "T0", TRIAL, 1, "remember", "it crashed", key, recorded=0.0)
    assert rec["m"] == {} and not rec["valid"] and rec["replay_matches"]


def test_tables_have_a_row_for_every_skill_in_every_domain():
    recs = []
    for dom in DOMAINS:
        h, rows, d, order = shown(dom)
        recs += [run(dom, "remember", {"best": order[:5]})[0], run(dom, "guess", {"guesses": guesses(dom, "truth")[0]})[0],
                 run(dom, "certify", {"named": "SAME", "coin": "SAME"})[0], run(dom, "flow", {"flagged": [0, 1, 2]})[0],
                 run(dom, "blame", {"factors": []})[0], run(dom, "justify", {"better": "a", "reasons": []})[0],
                 run(dom, "choose", {"labelled": [], "picks": order[:1]})[0], run(dom, "fix", {"changes": {}})[0],
                 run(dom, "spot", {"strange": [0]})[0],
                 run(dom, "race", {"ranks": {"picker": 0, "random": 1, "best": 0}, "pick": order[0]})[0]]
    text = semantic.tables(recs)
    for dom in DOMAINS:
        part = text.split(f"## {dom}")[1].split("\n## ")[0]
        assert all(f"| {skill} |" in part for skill in score.SKILLS)
    assert "T0" not in text.split("## guess")[0].split("| Skill")[0]
    assert "## Competency" in text and "## guess: every arm and both baselines" in text


if __name__ == "__main__":
    for name, f in sorted(globals().items()):
        if name.startswith("test_") and callable(f): f(); print("ok", name)
