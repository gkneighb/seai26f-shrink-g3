"""aggregate.py on made-up rows: % per step sums to 100, every pair gets a
`same` verdict for lines and for quality, T7 shows as pending without tags,
T7's per-step lines are smells' only, the transfer table reads the tags, and
the reuse share counts steps 2-10 of the reuse arms.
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
    assert s == dict(build=100, lines={"deeparch": 40, "xomo": 20}, ratio={"deeparch": 0.4, "xomo": 0.2})
    assert "| deeparch | step10..xfer2 | 40 | 0.40 |" in text and "yes (20 vs 40)" in text
    L, s = aggregate.transfer_report([10] * 10, {"deeparch": 40, "xomo": None})
    assert s["ratio"] == {"deeparch": 0.4, "xomo": None} and "| xomo | xfer2..xfer3 | pending |" in "\n".join(L)
    L, s = aggregate.transfer_report(None, {"deeparch": None, "xomo": None})
    assert s["build"] is None and "| smells (build) | step0..step10 | pending |" in "\n".join(L)


def test_transfer_counts_come_from_the_tags(tmp_path, monkeypatch):
    """A made-up repo: one line per step, then 3 lines for xfer2 and 2 for xfer3; lines outside machine/ don't count."""
    import subprocess
    def g(*a): subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                              cwd=tmp_path, check=True, capture_output=True)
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
