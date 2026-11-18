"""aggregate.py on made-up rows: % per step sums to 100, every pair gets a
`same` verdict for lines and for quality, T7 shows as pending without tags,
T7's per-step lines are smells' only, the transfer table reads the tags, and
the reuse share counts steps 2-10 of the reuse arms, the section 8
quality verdict uses steps 2-10 without smells' choose and race, and the
section 7 lines verdict, the combined verdict and the overall verdict
follow PREREG's tables row by row, as does section 7's library test (T6
against T2), a second verdict kept apart from the first.
Run: python3 -m pytest -q harness/tests"""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import aggregate  # noqa: E402


def fake(treats=("T1", "T2", "T3", "T4", "T5", "T6"), trials=3, domain="smells"):
    r = random.Random(1)
    return [dict(domain=domain, treat=t, trial=n, step=s, lines=r.randint(20, 120), ran=r.random() > .1,
                 valid=r.random() > .2, quality=r.random())
            for t in treats for n in range(1, trials + 1) for s in range(1, 11)]


def t7_quality(trials=10):
    r = random.Random(2)
    return [dict(domain="smells", treat="T7", trial=n, step=s, ran=True, valid=True, quality=r.random())
            for n in range(1, trials + 1) for s in range(1, 11)]


def test_report_shape():
    L, s, p = aggregate.domain_report("smells", fake(), None)
    text = "\n".join(L)
    assert all(abs(sum(v) - 100) < 1e-6 for v in p.values())
    assert sum(k.startswith("new lines:") for k in s["same"]) == 15
    assert sum(k.startswith("quality:") for k in s["same"]) == 15
    assert "pending" in text and s["t7"] == "pending"
    assert set(s["quality"]) == {"T1", "T2", "T3", "T4", "T5", "T6"}
    assert "Random baseline" in text and "ceiling" in text and s["random_baseline"] > 0.9


def test_two_arms_only():
    L, s, p = aggregate.domain_report("smells", fake(("T1", "T2")), None)
    assert set(p) == {"T1", "T2"} and len([k for k in s["same"] if k.startswith("new lines:")]) == 1


def test_t7_lines_are_one_observation_and_its_quality_is_ten():
    L, s, p = aggregate.domain_report("smells", fake(("T1",)) + t7_quality(), [5] * 10)
    assert "T7" in p and s["n"]["T7"] == 1 and "new lines: T1 vs T7" in s["same"]
    assert "T7" in s["quality"] and "quality: T1 vs T7" in s["same"]


def test_t7_quality_without_tags_still_shows():
    L, s, p = aggregate.domain_report("smells", fake(("T1",)) + t7_quality(), None)
    assert "T7" not in p and "T7" in s["quality"] and s["t7"] == "pending"


def test_t7_lines_are_smells_only():
    L, s, p = aggregate.domain_report("deeparch", fake(("T1",), domain="deeparch"), [5] * 10)
    assert "T7" not in p and "T7" not in s["n"] and s["t7"] == "smells only"
    assert not any("T7" in k for k in s["same"]) and "see the transfer table" in "\n".join(L)


def test_transfer_table():
    L, s = aggregate.transfer_report([10] * 10, {"deeparch": 40, "xomo": 20})
    text = "\n".join(L)
    unscored = {"step10": None, "xfer2": None, "xfer3": None}
    assert s == dict(build=100, lines={"deeparch": 40, "xomo": 20}, ratio={"deeparch": 0.4, "xomo": 0.2},
                     quality=unscored)
    assert "| deeparch | step10..xfer2 | 40 | 0.40 |" in text and "yes (20 vs 40)" in text
    L, s = aggregate.transfer_report([10] * 10, {"deeparch": 40, "xomo": None})
    assert s["ratio"] == {"deeparch": 0.4, "xomo": None} and "| xomo | xfer2..xfer3 | pending |" in "\n".join(L)
    L, s = aggregate.transfer_report(None, {"deeparch": None, "xomo": None})
    assert s["build"] is None and "| smells (build) | step0..step10 | pending |" in "\n".join(L)


def test_quality_at_each_tag(tmp_path, monkeypatch):
    """PREREG section 9: the ladder is scored at step10, xfer2 and xfer3, earlier domains again each time.
    A domain shows '-' before the ladder handles it, 'pending' until that tag is scored, then its mean."""
    import json
    L, s = aggregate.transfer_report(None, {"deeparch": None, "xomo": None})
    text = "\n".join(L)
    assert "| step10 | pending | - | - |" in text and "| xfer3 | pending | pending | pending |" in text
    monkeypatch.setattr(aggregate, "ROOT", str(tmp_path)); (tmp_path / "results").mkdir()
    def scored(tag, levels, invalid=()):
        rows = [dict(domain=d, treat="T7", trial=n, step=i, quality=q, valid=(d, i) not in invalid, tag=tag)
                for d, q in levels.items() for n in (1, 2) for i in range(1, 11)]
        (tmp_path / "results" / f"t7-{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    scored("step10", dict(smells=.8))
    scored("xfer2", dict(smells=.6, deeparch=.5), invalid={("deeparch", 4)})     # smells fell after the transfer
    q = aggregate.t7_quality_at_tags()
    assert q["xfer3"] is None and round(q["step10"]["smells"]["mean"], 2) == .8 and q["step10"]["smells"]["steps"] == 20
    assert q["xfer2"]["deeparch"]["invalid"] == 2 and "xomo" not in q["xfer2"]
    text = "\n".join(aggregate.transfer_report(None, {"deeparch": None, "xomo": None}, q)[0])
    assert "| step10 | 0.80 | - | - |" in text
    assert "| xfer2 | 0.60 | 0.50 (2 of 20 steps without a valid RESULT) | - |" in text
    assert "| xfer3 | pending | pending | pending |" in text


def test_transfer_counts_come_from_the_tags(tmp_path, monkeypatch):
    """A made-up repo: one line per step, then 3 lines for xfer2 and 2 for xfer3; lines outside machine/ don't count."""
    import subprocess
    def g(*a): subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com",   # a global
                               "-c", "tag.gpgsign=false", "-c", "commit.gpgsign=false", *a],  # signing config
                              cwd=tmp_path, check=True, capture_output=True)                   # would fail `git tag`
    def grow(path, n, tag):
        f = tmp_path / path; f.parent.mkdir(exist_ok=True)
        with open(f, "a") as h: h.write("x\n" * n)
        g("add", "-A"); g("commit", "-qm", tag); g("tag", tag)
    g("init", "-q"); g("commit", "-q", "--allow-empty", "-m", "step0"); g("tag", "step0")
    for i in range(1, 11): grow("machine/m.py", 1, f"step{i}")
    monkeypatch.setattr(aggregate, "ROOT", str(tmp_path))
    assert aggregate.t7_lines() == [1] * 10
    assert aggregate.t7_transfer() == {"deeparch": None, "xomo": None}
    (tmp_path / "notes.txt").write_text("not counted\n" * 7)
    grow("machine/deeparch.py", 3, "xfer2")
    assert aggregate.t7_transfer() == {"deeparch": 3, "xomo": None}
    grow("machine/xomo.py", 2, "xfer3")
    assert aggregate.t7_transfer() == {"deeparch": 3, "xomo": 2}


def test_reuse_share_counts_later_steps_of_reuse_arms_only():
    rows = fake(("T1", "T2"))
    for r in rows:   # trial 1 of T2 imports in steps 2-4; step 1 and T1 are set too, and must be ignored
        r["imports_prior"] = (r["trial"] == 1 and r["step"] <= 4) or r["treat"] == "T1"
    L, s, p = aggregate.domain_report("smells", rows, None)
    assert s["reuse_share"] == {"T2": 3 / 27} and "| T2 python, reuse | 27 | 3 | 0.11 |" in "\n".join(L)


def qual_of(level, trials=5, seed=3):
    """treat -> trial -> ten quality values; level(treat, step_index, rng) gives each value."""
    r = random.Random(seed)
    return {t: {n: [level(t, i, r) for i in range(10)] for n in range(1, trials + 1)}
            for t in ("T1", "T2", "T3", "T4", "T5", "T6")}


def test_quality_verdict_skills():
    assert [aggregate.SKILLS[i] for i in aggregate.quality_skills("smells")] == \
        ["guess", "certify", "flow", "blame", "justify", "fix", "spot"]
    assert len(aggregate.quality_skills("deeparch")) == 9 == len(aggregate.quality_skills("xomo"))


def test_quality_verdict_directions():
    hi = lambda t, i, r: r.uniform(.7, .9) if t in ("T2", "T4", "T6") else r.uniform(.1, .3)
    L, s = aggregate.quality_verdict("deeparch", qual_of(hi))
    assert s["verdict"] == "for Timm" and set(s["pairs"].values()) == {"for Timm"}
    lo = lambda t, i, r: 1 - hi(t, i, r)
    L, s = aggregate.quality_verdict("deeparch", qual_of(lo))
    assert s["verdict"] == "against Timm" and s["library"] == "SAME"
    same = lambda t, i, r: (i * 7 % 10) / 10            # every arm identical
    L, s = aggregate.quality_verdict("deeparch", qual_of(same))
    assert s["verdict"] == "neither" and set(s["pairs"].values()) == {"SAME"}


def test_quality_verdict_ignores_smells_choose_and_race_and_step_1():
    # the reuse arms are better only on step 1, choose and race; everything else is identical
    better = lambda t, i, r: 1.0 if t in ("T2", "T4", "T6") and i in (0, 6, 9) else (i * 7 % 10) / 10
    L, s = aggregate.quality_verdict("smells", qual_of(better))
    assert s["verdict"] == "neither" and "without choose and race" in "\n".join(L)
    L, s = aggregate.quality_verdict("deeparch", qual_of(better))   # choose and race count here
    assert s["pairs"]["T2 vs T1"] != "SAME"


def test_quality_verdict_pending_without_all_pairs():
    L, s, p = aggregate.domain_report("smells", fake(("T1", "T2")), None)
    assert s["quality_verdict"]["verdict"] == "pending" and list(s["quality_verdict"]["pairs"]) == ["T2 vs T1"]
    assert s["lines_verdict"]["verdict"] == "pending" and s["verdict"] == "pending"


def test_lines_verdict_directions():
    fewer = lambda t, i, r: r.randint(10, 30) if t in ("T2", "T4", "T6") else r.randint(80, 100)
    L, s = aggregate.lines_verdict("smells", qual_of(fewer))
    assert s["verdict"] == "Timm wins" and set(s["pairs"].values()) == {"for Timm"}
    more = lambda t, i, r: 110 - fewer(t, i, r)
    assert aggregate.lines_verdict("smells", qual_of(more))[1]["verdict"] == "rival wins"
    same = lambda t, i, r: 20 + i * 7 % 10                  # every arm identical: factoring bought nothing
    L, s = aggregate.lines_verdict("smells", qual_of(same))
    assert s["verdict"] == "rival wins" and set(s["pairs"].values()) == {"SAME"}
    one = lambda t, i, r: fewer(t, i, r) if t in ("T2", "T1") else same(t, i, r)   # one pair for, two SAME
    assert aggregate.lines_verdict("smells", qual_of(one))[1]["verdict"] == "mixed"
    split = lambda t, i, r: (fewer if t in ("T2", "T1", "T4", "T3") else more)(t, i, r)  # two for, one against
    assert aggregate.lines_verdict("smells", qual_of(split))[1]["verdict"] == "mixed"


def test_lines_verdict_uses_steps_2_to_10():
    # the reuse arms write less only at step 1, which has nothing to reuse
    first = lambda t, i, r: 1 if t in ("T2", "T4", "T6") and i == 0 else 20 + i * 7 % 10
    assert aggregate.lines_verdict("smells", qual_of(first))[1]["verdict"] == "rival wins"


def test_combined_verdict_is_symmetric():
    """PREREG section 8's table, every row: quality can turn either side's win into mixed, never make one."""
    c = aggregate.combined
    assert c("Timm wins", "for Timm") == c("Timm wins", "neither") == "Timm wins"
    assert c("Timm wins", "against Timm") == "mixed"
    assert c("rival wins", "against Timm") == c("rival wins", "neither") == "rival wins"
    assert c("rival wins", "for Timm") == "mixed"
    assert c("mixed", "for Timm") == c("mixed", "against Timm") == c("mixed", "neither") == "mixed"
    assert c("pending", "for Timm") == c("Timm wins", "pending") == "pending"


def test_overall_needs_two_of_three_domains():
    o = aggregate.overall
    sides = ("Timm wins", "rival wins")
    assert o(dict(smells="Timm wins", deeparch="Timm wins", xomo="rival wins"), sides, "mixed") == "Timm wins"
    assert o(dict(smells="Timm wins", deeparch="mixed", xomo="rival wins"), sides, "mixed") == "mixed"
    assert o(dict(smells="Timm wins", deeparch="Timm wins"), sides, "mixed") == "pending"
    assert o(dict(smells="for Timm", deeparch="neither", xomo="for Timm"), ("for Timm", "against Timm"),
             "neither") == "for Timm"


def test_library_verdict_directions():
    """PREREG section 7's library test: T6 against T2 on new lines. Only DIFFERENT with T6 lower is for Timm;
    SAME, and DIFFERENT with T6 higher (the wrong way), both count for the rival."""
    lib = lambda f: aggregate.library_verdict("deeparch", qual_of(f))[1]
    less = lambda t, i, r: r.randint(10, 30) if t == "T6" else r.randint(80, 100)
    assert lib(less) == dict(verdict="Timm wins", same="DIFFERENT", direction="T6 lower", n=[45, 45])   # 5 trials x 9
    more = lambda t, i, r: r.randint(80, 100) if t == "T6" else r.randint(10, 30)
    assert lib(more) == dict(verdict="rival wins", same="DIFFERENT", direction="T6 higher", n=[45, 45])
    alike = lambda t, i, r: 20 + i * 7 % 10
    assert lib(alike)["verdict"] == "rival wins" and lib(alike)["same"] == "SAME"
    # the other arms do not enter it: T4 and T5 far below everything changes nothing
    others = lambda t, i, r: 1 if t in ("T4", "T5") else less(t, i, r)
    assert lib(others)["verdict"] == "Timm wins"
    # step 1 does not enter it: nine values per trial (n above), and the means are untouched by step 1
    first = lambda t, i, r: 9999 if t == "T6" and i == 0 else less(t, i, r)
    assert lib(first)["direction"] == "T6 lower" and lib(first)["verdict"] == "Timm wins"
    # pending without both arms, and it never changes the combined verdict
    q = qual_of(less); del q["T2"]
    L, s = aggregate.library_verdict("deeparch", q)
    assert s["verdict"] == "pending" and "pending" in L[0]


def test_library_verdict_is_reported_apart_from_the_combined_verdict():
    fewer = lambda t, i, r: r.randint(10, 30) if t in ("T2", "T4", "T6") else r.randint(80, 100)   # T6 like T2
    lib_for = lambda t, i, r: 5 if t == "T6" else fewer(t, i, r)                                    # T6 far below T2
    flat = lambda t, i, r: .5
    rows = (rows_of("smells", qual_of(lib_for), qual_of(flat)) + rows_of("deeparch", qual_of(lib_for), qual_of(flat))
            + rows_of("xomo", qual_of(fewer), qual_of(flat)))
    summary = {d: aggregate.domain_report(d, rows, None)[1] for d in aggregate.DOMAINS}
    assert [summary[d]["library_verdict"]["verdict"] for d in aggregate.DOMAINS] == ["Timm wins", "Timm wins", "rival wins"]
    L, v = aggregate.verdict_report(summary)
    assert v["library"] == dict(smells="Timm wins", deeparch="Timm wins", xomo="rival wins", overall="Timm wins")
    assert v["overall"]["verdict"] == "Timm wins"                      # from the reuse test, untouched by the above
    text = "\n".join(L)
    assert "| xomo | rival wins |" in text and "| overall | **Timm wins** |" in text
    L, v = aggregate.verdict_report({"smells": summary["smells"]})
    assert v["library"]["overall"] == "pending" and "| deeparch | no data |" in "\n".join(L)


def rows_of(dom, lines, qual):
    """Step records from treat -> trial -> ten values, one dict for lines and one for quality."""
    return [dict(domain=dom, treat=t, trial=n, step=i + 1, ran=True, valid=True,
                 lines=lines[t][n][i], quality=qual[t][n][i]) for t in lines for n in lines[t] for i in range(10)]


def test_verdict_table():
    fewer = lambda t, i, r: r.randint(10, 30) if t in ("T2", "T4", "T6") else r.randint(80, 100)
    better = lambda t, i, r: r.uniform(.7, .9) if t in ("T2", "T4", "T6") else r.uniform(.1, .3)
    worse = lambda t, i, r: 1 - better(t, i, r)
    rows = (rows_of("smells", qual_of(fewer), qual_of(better)) + rows_of("deeparch", qual_of(fewer), qual_of(better))
            + rows_of("xomo", qual_of(fewer), qual_of(worse)))           # xomo: less code, more errors
    summary = {d: aggregate.domain_report(d, rows, None)[1] for d in aggregate.DOMAINS}
    assert summary["xomo"]["verdict"] == "mixed" and summary["smells"]["verdict"] == "Timm wins"
    L, v = aggregate.verdict_report(summary)
    assert v["overall"] == dict(lines="Timm wins", quality="for Timm", verdict="Timm wins")
    assert "| xomo | Timm wins | against Timm | **mixed** |" in "\n".join(L)
    L, v = aggregate.verdict_report({"smells": summary["smells"]})
    assert v["overall"]["verdict"] == "pending" and "| deeparch | no data | no data | **pending** |" in "\n".join(L)
