from ttcdelay.cleaning.report import CleanReport


def test_clean_report_to_frame_and_example_cap():
    r = CleanReport()
    r.add("dups", 3, [f"ex{i}" for i in range(25)])
    r.add("plain", 1.5)
    df = r.to_frame()
    assert list(df.columns) == ["check_name", "value", "detail"]
    row = df[df.check_name == "dups"].iloc[0]
    assert row.value == 3
    assert row.detail == " | ".join(f"ex{i}" for i in range(20))
    assert df[df.check_name == "plain"].iloc[0].detail == ""


def test_clean_report_merge_sums_counts():
    a = CleanReport()
    a.add("x", 2, ["a"])
    b = CleanReport()
    b.add("x", 3, ["b"])
    b.add("y", 1)
    a.merge(b)
    assert a.counts == {"x": 5, "y": 1}
    assert a.examples["x"] == ["a", "b"]
