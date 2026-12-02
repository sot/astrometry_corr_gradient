"""Tests for astrometry_corr_gradient.calibration: from the astromon database to the gradient term's numbers.

The database, kadi and the telemetry archive are outside these tests; each step
takes their output as an argument, so small made-up tables stand in for them.
"""

import numpy as np
import pytest
from astropy.table import Table, vstack
from cxotime import CxoTime

from astrometry_corr_gradient.calibration import (
    cached_series,
    calibration_set,
    dwell_means,
    dwell_references,
    fit_coefficients,
    quarter_label,
    quarter_references,
    quarter_start,
    recent_sigma,
    solve,
)
from astrometry_corr_gradient.gradient_term import label_index, quarter_index


def made_up_matches() -> Table:
    """Five sources in four observations; obsid 3's two sources disagree by 2", obsid 4 has no dwell."""
    times = CxoTime(
        [
            "2008-05-01T00:00:00",
            "2008-02-01T00:00:00",
            "2008-02-01T00:00:00",
            "2008-08-01T00:00:00",
            "2008-08-01T00:00:00",
            "2008-09-01T00:00:00",
        ]
    )
    table = Table(
        {
            "obsid": [2, 1, 1, 3, 3, 4],
            "time": times,
            "detector": ["ACIS-S", "ACIS-I", "ACIS-I", "HRC-S", "HRC-S", "ACIS-S"],
            "target": [" B ", "A", "A", "C", "C", "D"],
            "catalog": ["Gaia", "Gaia", "Tycho", "Gaia", "Gaia", "Gaia"],
            "name": ["s2", "s1", "s9", "s3", "s4", "s5"],
            "dz_rebased": [0.1, 0.2, 0.25, 0.0, 2.0, 0.3],
            "dy_rebased": [-0.1, 0.0, 0.05, 0.0, 0.0, 0.1],
        }
    )
    table.meta["calalign_reference"] = {
        "ACIS-S": {"dz": 1.0, "dy": 2.0, "start": "2021-07-02"}
    }
    return table


def made_up_windows() -> dict[int, tuple[float, float]]:
    """Dwells of 1000 s for obsids 1 to 3 (none for 4)."""
    starts = {
        1: CxoTime("2008-02-01T00:00:00").secs,
        2: CxoTime("2008-05-01T00:00:00").secs,
        3: CxoTime("2008-08-01T00:00:00").secs,
    }
    return {obsid: (start, start + 1000.0) for obsid, start in starts.items()}


def made_up_series(level: float) -> tuple[np.ndarray, np.ndarray]:
    """A 5-minute series over each made-up dwell: the obsid's number times 0.1, plus level."""
    times, values = [], []
    for obsid, (start, stop) in made_up_windows().items():
        samples = np.arange(start, stop, 300.0)
        times.append(samples)
        values.append(np.full(samples.size, 0.1 * obsid + level))
    return np.concatenate(times), np.concatenate(values)


NO_BAD_INTERVALS = Table(
    {"start": np.array([], dtype=str), "stop": np.array([], dtype=str)}
)


def test_cached_series_reads_the_cache_file(tmp_path):
    np.savez(
        tmp_path / "OOBAGRD3_5min.npz",
        times=np.array([1.0, 2.0]),
        vals=np.array([0.3, 0.4]),
    )
    times, values = cached_series(tmp_path, "OOBAGRD3")
    assert times.tolist() == [1.0, 2.0]
    assert values.tolist() == [0.3, 0.4]


def test_dwell_means_average_each_dwell_and_mask_bad_telemetry():
    times, values = made_up_series(0.0)
    windows = made_up_windows()
    # obsid 2's whole dwell is inside a bad-telemetry interval
    start, stop = windows[2]
    bad = Table(
        {
            "start": [CxoTime(start - 1.0).isot],
            "stop": [CxoTime(stop + 1.0).isot],
        }
    )
    means = dwell_means(times, values, windows, np.array([1, 2, 3]), bad)
    assert means[0] == pytest.approx(0.1)
    assert np.isnan(means[1])
    assert means[2] == pytest.approx(0.3)


def test_calibration_set_keeps_one_dwell_drops_disagreeing_observations_and_sorts():
    series = {"OOBAGRD3": made_up_series(0.0), "OOBAGRD6": made_up_series(0.05)}
    table = calibration_set(
        made_up_matches(), made_up_windows(), series, NO_BAD_INTERVALS
    )
    # obsid 4 has no dwell; obsid 3's sources disagree by 2"; the rest in time order
    assert table["obsid"].tolist() == [1, 1, 2]
    assert table["date"].tolist() == [
        "2008-02-01 00:00:00",
        "2008-02-01 00:00:00",
        "2008-05-01 00:00:00",
    ]
    assert table["target"].tolist() == ["A", "A", "B"]
    assert table["OOBAGRD3"].tolist() == pytest.approx([0.1, 0.1, 0.2])
    assert table["OOBAGRD6"].tolist() == pytest.approx([0.15, 0.15, 0.25])
    assert table["year"][0] == pytest.approx(CxoTime("2008-02-01T00:00:00").decimalyear)
    assert table.meta["calalign_reference"]["ACIS-S"]["start"] == "2021-07-02"


def test_calibration_set_links_sources_of_one_observation():
    series = {"OOBAGRD3": made_up_series(0.0), "OOBAGRD6": made_up_series(0.05)}
    table = calibration_set(
        made_up_matches(), made_up_windows(), series, NO_BAD_INTERVALS
    )
    groups = table["linked_group"]
    assert groups[0] == groups[1]  # obsid 1's two sources
    assert groups[0] != groups[2]


def made_up_calibration() -> Table:
    """30 observations in each of 2008Q1 to 2008Q3, one source each."""
    rng = np.random.default_rng(3)
    months = np.repeat([2, 5, 8], 30)
    days = np.tile(np.arange(1, 31) % 28 + 1, 3)
    oobagrd3 = rng.normal(0.6, 0.1, 90)
    oobagrd6 = rng.normal(0.05, 0.007, 90)
    return Table(
        {
            "obsid": np.arange(90),
            "date": [
                f"2008-{month:02d}-{day:02d} 12:00:00"
                for month, day in zip(months, days, strict=True)
            ],
            "dz_rebased": 0.5 * oobagrd3 - 12.0 * oobagrd6 + rng.normal(0, 0.01, 90),
            "dy_rebased": 1.5 * oobagrd3 - 10.0 * oobagrd6 + rng.normal(0, 0.01, 90),
            "OOBAGRD3": oobagrd3,
            "OOBAGRD6": oobagrd6,
        }
    )


def test_solve_uses_the_gradient_term_functions():
    table = made_up_calibration()
    quarters = quarter_index(table["date"])
    gradients = {name: np.asarray(table[name]) for name in ("OOBAGRD3", "OOBAGRD6")}
    coefficients, sigmas, references = solve(
        table, last_complete_quarter=2008 * 4 + 2, lagging_from=2008 * 4 + 3
    )
    # the fit is in arcsec per K (the offsets are arcsec); solve gives deg per K
    fitted = fit_coefficients(quarters, np.asarray(table["dz_rebased"]), gradients)
    assert coefficients["dz"] == pytest.approx(
        {name: value / 3600 for name, value in fitted.items()}
    )
    assert sigmas["OOBAGRD6"] == pytest.approx(
        recent_sigma(
            quarters, gradients["OOBAGRD6"], last_complete_quarter=2008 * 4 + 2
        )
    )
    expected = quarter_references(
        quarters,
        gradients,
        last_complete_quarter=2008 * 4 + 2,
        lagging_from=2008 * 4 + 3,
    )
    assert list(references["quarter"]) == list(expected["quarter"])
    assert list(references["OOBAGRD3"]) == pytest.approx(list(expected["OOBAGRD3"]))


def test_solve_takes_one_value_per_observation_for_the_references():
    # a second source of observation 0 shares its gradients and must not count twice
    table = made_up_calibration()
    with_second_source = vstack([table, table[:1]])
    _, _, once = solve(table, last_complete_quarter=2008 * 4 + 2, lagging_from=None)
    _, _, twice = solve(
        with_second_source, last_complete_quarter=2008 * 4 + 2, lagging_from=None
    )
    assert list(once["observations"]) == list(twice["observations"])
    assert list(once["OOBAGRD3"]) == pytest.approx(list(twice["OOBAGRD3"]))


def test_calibration_set_carries_what_todays_caldb_adds():
    from astrometry_corr_gradient.calalign import (
        current_caldb_matrices,
        latest_matrices,
    )

    series = {"OOBAGRD3": made_up_series(0.0), "OOBAGRD6": made_up_series(0.05)}
    table = calibration_set(
        made_up_matches(), made_up_windows(), series, NO_BAD_INTERVALS
    )
    detectors = np.asarray(table["detector"])
    current_dy, current_dz = current_caldb_matrices(
        detectors, CxoTime(table["date"]).secs
    )
    reference = latest_matrices()
    expected_dz = current_dz - np.array([reference[d]["dz"] for d in detectors])
    expected_dy = current_dy - np.array([reference[d]["dy"] for d in detectors])
    assert np.allclose(table["dz_caldb_shift"], expected_dz, rtol=0, atol=1e-9)
    assert np.allclose(table["dy_caldb_shift"], expected_dy, rtol=0, atol=1e-9)
    # in 2008 today's CALDB still applies an N0009 matrix, not the 2021-07-02 one
    assert np.all(np.abs(table["dz_caldb_shift"]) > 0)


QUARTER_2024Q3 = 2024 * 4 + 2


def test_quarter_labels_round_trip():
    assert quarter_label(QUARTER_2024Q3) == "2024Q3"
    assert quarter_start(QUARTER_2024Q3) == "2024-07-01"
    assert label_index("2024Q3") == QUARTER_2024Q3
    assert quarter_start(QUARTER_2024Q3 + 1) == "2024-10-01"


def test_quarter_references_uses_the_previous_quarter_and_falls_back():
    # 12 observations in quarter 8000, 3 (too few) in 8001, 12 in 8002; 8002 is the last complete quarter
    quarters = np.array([8000] * 12 + [8001] * 3 + [8002] * 12)
    oobagrd3 = np.array([0.1] * 12 + [5.0] * 3 + [0.3] * 12)
    oobagrd6 = np.array([0.01] * 12 + [5.0] * 3 + [0.03] * 12)
    table = quarter_references(
        quarters,
        {"OOBAGRD3": oobagrd3, "OOBAGRD6": oobagrd6},
        last_complete_quarter=8002,
        lagging_from=8000,  # every quarter lagging
    )
    assert list(table["quarter"]) == [
        quarter_label(index) for index in (8001, 8002, 8003)
    ]
    # 8002 uses 8001's observations, too few, so the latest earlier quarter with enough: 8000
    assert list(table["from_quarter"]) == [
        quarter_label(index) for index in (8000, 8000, 8002)
    ]
    assert list(table["OOBAGRD3"]) == pytest.approx([0.1, 0.1, 0.3])
    assert list(table["observations"]) == [12, 12, 12]


def test_quarter_references_uses_its_own_quarter_before_the_lagging_start():
    # history (before 8003) uses each quarter's own median; from 8003 on, the previous quarter's
    quarters = np.array([8000] * 12 + [8001] * 3 + [8002] * 12)
    oobagrd3 = np.array([0.1] * 12 + [5.0] * 3 + [0.3] * 12)
    table = quarter_references(
        quarters,
        {"OOBAGRD3": oobagrd3, "OOBAGRD6": oobagrd3 / 10},
        last_complete_quarter=8002,
        lagging_from=8003,
    )
    assert list(table["quarter"]) == [
        quarter_label(index) for index in (8000, 8001, 8002, 8003)
    ]
    # 8001 has too few of its own, so the latest earlier quarter with enough: 8000
    assert list(table["from_quarter"]) == [
        quarter_label(index) for index in (8000, 8000, 8002, 8002)
    ]
    assert list(table["OOBAGRD3"]) == pytest.approx([0.1, 0.1, 0.3, 0.3])


def test_quarter_references_switches_to_lagging_at_the_given_quarter():
    quarters = np.array([8000] * 12 + [8001] * 12 + [8002] * 12)
    values = np.array([0.1] * 12 + [0.2] * 12 + [0.3] * 12)
    table = quarter_references(
        quarters,
        {"OOBAGRD3": values, "OOBAGRD6": values},
        last_complete_quarter=8002,
        lagging_from=8002,
    )
    assert list(table["from_quarter"]) == [
        quarter_label(index) for index in (8000, 8001, 8001, 8002)
    ]


def test_quarter_references_ignores_the_quarter_still_filling():
    # the quarter still filling has no median of its own yet, so it lags even without a lagging start
    quarters = np.array([8000] * 12 + [8001] * 12)
    values = np.array([0.1] * 12 + [0.9] * 12)
    table = quarter_references(
        quarters,
        {"OOBAGRD3": values, "OOBAGRD6": values},
        last_complete_quarter=8000,
        lagging_from=None,
    )
    assert list(table["quarter"]) == [quarter_label(8000), quarter_label(8001)]
    assert list(table["OOBAGRD3"]) == pytest.approx([0.1, 0.1])


def test_quarter_references_needs_a_quarter_with_enough_observations():
    with pytest.raises(ValueError, match="observations"):
        quarter_references(
            np.array([8000, 8000]),
            {"OOBAGRD3": np.array([0.1, 0.2]), "OOBAGRD6": np.array([0.1, 0.2])},
            last_complete_quarter=8001,
            lagging_from=None,
        )


def test_fit_coefficients_follows_the_change_inside_quarters_not_the_drift():
    rng = np.random.default_rng(1)
    quarters = np.repeat(np.arange(8000, 8006), 40)
    # the gradients drift a lot between quarters, but the offset only follows their change inside a quarter
    drift = (quarters - 8000).astype(float)
    swing3, swing6 = (
        rng.normal(0, 0.1, quarters.size),
        rng.normal(0, 0.007, quarters.size),
    )
    level = rng.normal(0, 1.0, 6)[quarters - 8000]
    offset = 0.5 * swing3 - 12.0 * swing6 + level
    fitted = fit_coefficients(
        quarters,
        offset,
        {"OOBAGRD3": swing3 + 3.0 * drift, "OOBAGRD6": swing6 - 0.2 * drift},
    )
    assert fitted["OOBAGRD3"] == pytest.approx(0.5)
    assert fitted["OOBAGRD6"] == pytest.approx(-12.0)


def test_recent_sigma_by_hand():
    # quarters 1 and 2 are the last two complete ones: values 1, 3, 5, mean 3; 8 / (3 - 1) = 4
    quarters = np.array([0, 1, 1, 2, 2])
    values = np.array([9.0, 1.0, 3.0, 5.0, np.nan])
    assert recent_sigma(
        quarters, values, last_complete_quarter=2, quarter_count=2
    ) == pytest.approx(2.0)


def test_recent_sigma_leaves_out_older_quarters_and_the_quarter_still_filling():
    quarters = np.array([0, 1, 1, 2, 3])
    values = np.array([100.0, 1.0, 3.0, 5.0, -100.0])
    assert recent_sigma(
        quarters, values, last_complete_quarter=2, quarter_count=2
    ) == pytest.approx(np.std([1.0, 3.0, 5.0], ddof=1))


def test_recent_sigma_is_the_plain_standard_deviation_over_the_last_5_years():
    # 20 complete quarters by default; drift inside them counts, as in any standard deviation
    quarters = np.repeat(np.arange(30), 2)
    values = np.tile([-0.1, 0.1], 30) + 0.01 * quarters
    window = quarters >= 10
    assert recent_sigma(quarters, values, last_complete_quarter=29) == pytest.approx(
        np.std(values[window], ddof=1)
    )


def test_recent_sigma_needs_two_values():
    with pytest.raises(ValueError, match="sigma"):
        recent_sigma(
            np.array([0, 1]),
            np.array([0.1, 0.2]),
            last_complete_quarter=1,
            quarter_count=1,
        )


def made_up_dwell_telemetry() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Twelve 1-hour dwells, four in each of 2001Q1 to 2001Q3, with 5-minute samples.

    Inside each dwell OOBAGRD3 is constant at a value that steps by quarter
    (0.9, 0.8, 0.7) plus 0.01 x the dwell's number in its quarter; OOBAGRD6 is
    0.03 throughout. Between dwells both read 99, which must not count.
    """
    starts, stops = [], []
    for month in (2, 5, 8):
        for day in (1, 2, 3, 4):
            start = CxoTime(f"2001-{month:02d}-{day:02d}T00:00:00").secs
            starts.append(start)
            stops.append(start + 3600.0)
    times = np.arange(starts[0] - 86400.0, stops[-1] + 86400.0, 300.0)
    oobagrd3 = np.full(len(times), 99.0)
    oobagrd6 = np.full(len(times), 99.0)
    for number, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        inside = (times >= start) & (times < stop)
        oobagrd3[inside] = 0.9 - 0.1 * (number // 4) + 0.01 * (number % 4)
        oobagrd6[inside] = 0.03
    return (
        np.array(starts),
        np.array(stops),
        times,
        {"OOBAGRD3": oobagrd3, "OOBAGRD6": oobagrd6},
    )


def test_dwell_references_take_each_quarters_median_of_dwell_means():
    starts, stops, times, gradients = made_up_dwell_telemetry()
    table = dwell_references(starts, stops, times, gradients, min_dwells=4)
    assert list(table["quarter"]) == ["2001Q1", "2001Q2", "2001Q3"]
    assert list(table["start"]) == ["2001-01-01", "2001-04-01", "2001-07-01"]
    assert list(table["from_quarter"]) == list(
        table["quarter"]
    )  # history: its own quarter
    assert list(table["observations"]) == [4, 4, 4]  # dwells behind each median
    # medians of 0.90, 0.91, 0.92, 0.93 and so on
    assert list(table["OOBAGRD3"]) == pytest.approx([0.915, 0.815, 0.715])
    assert list(table["OOBAGRD6"]) == pytest.approx([0.03, 0.03, 0.03])


def test_dwell_references_skip_a_quarter_with_too_few_dwells():
    starts, stops, times, gradients = made_up_dwell_telemetry()
    table = dwell_references(starts[:9], stops[:9], times, gradients, min_dwells=5)
    assert len(table) == 0
    table = dwell_references(starts[1:], stops[1:], times, gradients, min_dwells=4)
    assert list(table["quarter"]) == ["2001Q2", "2001Q3"]


def test_dwell_references_ignore_dwells_without_samples():
    starts, stops, times, gradients = made_up_dwell_telemetry()
    empty = CxoTime("2001-02-20T00:00:00").secs  # a dwell in a telemetry gap
    keep = (times < empty - 600) | (times > empty + 4000)
    table = dwell_references(
        np.append(starts, empty),
        np.append(stops, empty + 3600.0),
        times[keep],
        {name: values[keep] for name, values in gradients.items()},
        min_dwells=4,
    )
    assert list(table["observations"]) == [4, 4, 4]
