from whyflow.charts import estimate_histogram, interval_strip


def test_histogram_marks_the_truth_and_the_average():
    svg = estimate_histogram([1.0, 1.2, 1.3, 1.4], truth=1.3)
    assert svg.startswith("<svg")
    assert "true value 1.3" in svg
    assert "average estimate" in svg


def test_interval_strip_colors_hits_and_misses():
    svg = interval_strip(estimates=[1.0, 2.0], lows=[0.5, 1.8], highs=[1.5, 2.2], truth=1.2)
    assert "#16a34a" in svg  # the first range caught 1.2
    assert "#dc2626" in svg  # the second missed it


def test_interval_strip_shows_at_most_the_requested_rows():
    estimates = [float(i) for i in range(200)]
    svg = interval_strip(estimates, [e - 1 for e in estimates], [e + 1 for e in estimates], truth=100.0, rows=60)
    assert svg.count("<circle") == 60
