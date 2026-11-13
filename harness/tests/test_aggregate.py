"""aggregate.py on made-up rows: % per step sums to 100, every pair gets a
`same` verdict for lines and for quality, T7 shows as pending without tags.
Run: python3 -m pytest -q harness/tests"""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import aggregate  # noqa: E402


def fake(treats=("T1", "T2", "T3", "T4", "T5", "T6"), trials=3):
    r = random.Random(1)
    return [dict(domain="smells", treat=t, trial=n, step=s, lines=r.randint(20, 120), ran=r.random() > .1,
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
