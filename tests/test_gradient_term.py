"""Tests for astrometry_corr_gradient.gradient_term, the gradient term's handoff code and data.

Quarters and the term itself, on small hand-checked examples; then the
embedded data (the coefficients, sigmas, reference table and test vectors) for
consistency. How the numbers are made is tested in test_calibration.py.
"""

import numpy as np
import pytest
from astropy.table import Table
from astropy.time import Time

from astrometry_corr_gradient.calibration import quarter_start
from astrometry_corr_gradient.gradient_term import (
    COEFFICIENTS,
    GRADIENT_MSIDS,
    SIGMAS,
    coefficients_per_sigma,
    fid_centroid_shift,
    gradient_term,
    label_index,
    quarter_index,
    reference_rows,
    reference_table,
    shift_fid_centroids,
    vector_table,
)

QUARTER_2024Q3 = 2024 * 4 + 2


def one_row_table() -> Table:
    """A reference table with one quarter, 2024Q3."""
    return Table(
        rows=[
            {
                "quarter": "2024Q3",
                "start": "2024-07-01T00:00:00",
                "stop": "2024-10-01T00:00:00",
                "from_quarter": "2024Q2",
                "observations": 50,
                "OOBAGRD3": 0.1,
                "OOBAGRD6": 0.05,
            }
        ]
    )


HAND_COEFFICIENTS = {  # deg per K
    "dz": {"OOBAGRD3": 4e-4, "OOBAGRD6": -2e-3},
    "dy": {"OOBAGRD3": 3e-4, "OOBAGRD6": 0.0},
}


def two_span_table() -> Table:
    """2024Q2 and 2024Q3, their boundary moved to 2024-07-02 12:00, as a July 2 CALALIGN start moves it."""
    return Table(
        rows=[
            {
                "quarter": "2024Q2",
                "start": "2024-04-01T00:00:00",
                "stop": "2024-07-02T12:00:00",
                "from_quarter": "2024Q2",
                "observations": 50,
                "OOBAGRD3": 0.2,
                "OOBAGRD6": 0.05,
            },
            {
                "quarter": "2024Q3",
                "start": "2024-07-02T12:00:00",
                "stop": "2024-10-01T00:00:00",
                "from_quarter": "2024Q3",
                "observations": 50,
                "OOBAGRD3": 0.1,
                "OOBAGRD6": 0.05,
            },
        ]
    )


# the current CALDB's N0009 and N0010 starts that fall inside a quarter, each now a row's start
EMBEDDED_MOVED_STARTS = {
    "2003Q3": "2003-06-09T00:00:00",
    "2007Q1": "2006-12-10T00:00:00",
    "2012Q4": "2012-09-13T00:00:00",
    "2013Q1": "2013-01-19T00:00:00",
    "2013Q3": "2013-07-02T12:00:00",
    "2014Q3": "2014-07-02T12:00:00",
    "2015Q3": "2015-07-02T11:59:59",
    "2016Q3": "2016-07-02T00:00:00",
    "2017Q3": "2017-07-02T12:00:00",
    "2018Q3": "2018-07-02T12:00:00",
    "2019Q3": "2019-07-02T12:00:00",
    "2020Q3": "2020-07-02T00:00:00",
    "2021Q3": "2021-07-02T12:00:00",
}


def test_quarter_index_reads_iso_year_day_and_time():
    assert quarter_index(["2024-07-01 00:00:00", "2024-09-30 23:59:59"]).tolist() == [
        QUARTER_2024Q3,
        QUARTER_2024Q3,
    ]
    assert quarter_index("2024:274:23:59:59").tolist() == [QUARTER_2024Q3]  # 2024-09-30
    assert quarter_index(Time("2024-10-01T00:00:00")).tolist() == [QUARTER_2024Q3 + 1]


def test_quarter_index_keeps_a_quarters_first_instant_after_a_seconds_round_trip():
    # 2002-07-01 00:00:00 comes back from CXC seconds as 2002-06-30 23:59:59.999999985
    indexes = list(range(1999 * 4 + 2, 2027 * 4))  # 1999Q3 to 2026Q4
    starts = Time(
        [f"{quarter_start(index)}T00:00:00" for index in indexes], scale="utc"
    )
    assert quarter_index(Time(starts.cxcsec, format="cxcsec")).tolist() == indexes


def test_quarter_index_still_puts_a_time_just_before_a_quarter_in_the_one_before():
    assert quarter_index(Time("2024-06-30T23:59:59.99")).tolist() == [
        QUARTER_2024Q3 - 1
    ]
    assert quarter_index("2005-12-31T23:59:60.5").tolist() == [
        2005 * 4 + 3
    ]  # leap second


def test_quarter_index_leaves_the_callers_time_alone():
    times = Time(["2024-07-01T00:00:00"], scale="utc", precision=6)
    quarter_index(times)
    assert times.precision == 6


def test_reference_rows_take_the_row_whose_span_holds_each_time():
    times = [
        "2024-03-31T23:59:59",
        "2024-04-01T00:00:00",
        "2024-07-01T06:00:00",  # calendar 2024Q3, but before the moved boundary
        "2024-07-02T12:00:00",
        "2024-09-30T23:59:59",
        "2024-10-01T00:00:00",
    ]
    assert reference_rows(times, two_span_table()).tolist() == [-1, 0, 0, 1, 1, -1]


def test_reference_rows_read_year_day_strings_and_times():
    table = two_span_table()
    assert reference_rows("2024:183:06:00:00", table).tolist() == [0]  # 2024-07-01
    boundary = Time(Time("2024-07-02T12:00:00").cxcsec, format="cxcsec")
    assert reference_rows(boundary, table).tolist() == [1]


def test_gradient_term_uses_the_row_whose_span_holds_the_time():
    term = gradient_term(
        ["2024-07-01T06:00:00", "2024-07-03T00:00:00"],
        {"OOBAGRD3": 0.3, "OOBAGRD6": 0.05},
        two_span_table(),
        HAND_COEFFICIENTS,
    )
    assert term["dz"] == pytest.approx([4e-4 * 0.1, 4e-4 * 0.2])


def test_gradient_term_by_hand():
    term = gradient_term(
        ["2024-08-01 00:00:00"],
        {"OOBAGRD3": [0.3], "OOBAGRD6": [0.04]},
        one_row_table(),
        HAND_COEFFICIENTS,
    )
    # deg: dz 4e-4 x (0.3 - 0.1) - 2e-3 x (0.04 - 0.05) = 1e-4; dy 3e-4 x (0.3 - 0.1) = 6e-5
    assert term["dz"] == pytest.approx([1e-4])
    assert term["dy"] == pytest.approx([6e-5])
    assert not term["no_telemetry"][0]
    assert not term["no_reference"][0]


def test_gradient_term_is_zero_and_flagged_without_telemetry_or_a_table_row():
    term = gradient_term(
        ["2024-08-01 00:00:00", "2024-08-02 00:00:00", "2024-12-01 00:00:00"],
        {"OOBAGRD3": [0.3, np.nan, 0.3], "OOBAGRD6": [0.04, 0.04, 0.04]},
        one_row_table(),
        HAND_COEFFICIENTS,
    )
    assert term["dz"] == pytest.approx([1e-4, 0.0, 0.0])
    assert term["no_telemetry"].tolist() == [False, True, False]
    assert term["no_reference"].tolist() == [False, False, True]


def test_gradient_term_takes_single_values():
    term = gradient_term(
        "2024:214:00:00:00",  # 2024-08-01
        {"OOBAGRD3": 0.3, "OOBAGRD6": 0.04},
        one_row_table(),
        HAND_COEFFICIENTS,
    )
    assert term["dz"] == pytest.approx([1e-4])


def test_gradient_term_needs_both_gradients():
    with pytest.raises(KeyError, match="OOBAGRD6"):
        gradient_term(
            ["2024-08-01 00:00:00"],
            {"OOBAGRD3": [0.3]},
            one_row_table(),
            HAND_COEFFICIENTS,
        )


def test_fid_centroid_shift_is_the_term_itself_dy_on_ang_y_and_dz_on_ang_z():
    shift = fid_centroid_shift(
        ["2024-08-01 00:00:00"],
        {"OOBAGRD3": [0.3], "OOBAGRD6": [0.04]},
        one_row_table(),
        HAND_COEFFICIENTS,
    )
    # the terms of test_gradient_term_by_hand, already in degrees: dy 6e-5, dz 1e-4
    assert shift["ang_y_sm"] == pytest.approx([6e-5])
    assert shift["ang_z_sm"] == pytest.approx([1e-4])
    assert not shift["no_telemetry"][0]
    assert not shift["no_reference"][0]


def test_fid_centroid_shift_is_zero_and_flagged_where_the_term_is():
    shift = fid_centroid_shift(
        ["2024-08-01 00:00:00", "2024-08-02 00:00:00", "2024-12-01 00:00:00"],
        {"OOBAGRD3": [0.3, np.nan, 0.3], "OOBAGRD6": [0.04, 0.04, 0.04]},
        one_row_table(),
        HAND_COEFFICIENTS,
    )
    assert shift["ang_z_sm"] == pytest.approx([1e-4, 0.0, 0.0])
    assert shift["no_telemetry"].tolist() == [False, True, False]
    assert shift["no_reference"].tolist() == [False, False, True]


def test_shift_fid_centroids_moves_every_row_of_the_good_fid_slots_only():
    slots = np.array([0, 1, 3, 0, 2, 1])  # slot 3 a star; slot 2 a fid that is not good
    ang_y_sm = np.float32([0.5, -0.6, 0.1, 0.5, 0.7, -0.6])
    ang_z_sm = np.float32([-0.5, 0.4, 0.2, -0.5, 0.3, 0.4])
    new_y, new_z = shift_fid_centroids(slots, ang_y_sm, ang_z_sm, [0, 1], 1e-4, -2e-4)
    good = np.array([True, True, False, True, False, True])
    assert new_y == pytest.approx(np.where(good, ang_y_sm - 1e-4, ang_y_sm), abs=1e-7)
    assert new_z == pytest.approx(np.where(good, ang_z_sm + 2e-4, ang_z_sm), abs=1e-7)
    assert new_y[~good].tolist() == ang_y_sm[~good].tolist()  # untouched exactly


def test_shift_fid_centroids_keeps_the_column_type_and_leaves_the_input_alone():
    ang_y_sm = np.float32([0.5, 0.5])
    new_y, _ = shift_fid_centroids(
        [0, 0], ang_y_sm, np.float32([0.1, 0.1]), [0], 1e-4, 0.0
    )
    assert new_y.dtype == np.float32
    assert ang_y_sm.tolist() == [np.float32(0.5), np.float32(0.5)]


def test_gradient_term_uses_the_embedded_data_by_default():
    vectors = vector_table()
    first = vectors[0]
    gradients = {name: first[name] for name in GRADIENT_MSIDS}
    default = gradient_term(first["date"], gradients)
    explicit = gradient_term(first["date"], gradients, reference_table(), COEFFICIENTS)
    assert default["dz"] == pytest.approx(explicit["dz"])
    assert default["dy"] == pytest.approx(explicit["dy"])


def test_embedded_reference_table_is_consecutive_quarters_in_kelvin():
    table = reference_table()
    indexes = [label_index(label) for label in table["quarter"]]
    assert indexes == list(range(indexes[0], indexes[0] + len(table)))
    # each row's span ends where the next one's starts; the last ends with its quarter
    assert list(table["stop"][:-1]) == list(table["start"][1:])
    assert table["stop"][-1] == f"{quarter_start(indexes[-1] + 1)}T00:00:00"
    sources = [label_index(source) for source in table["from_quarter"]]
    # history uses its own quarter (or an earlier one); the last row, the quarter still filling, lags
    assert all(source <= index for source, index in zip(sources, indexes, strict=True))
    assert sources[-1] < indexes[-1]
    for name in GRADIENT_MSIDS:
        assert str(table[name].unit) == "K"
        assert np.all(np.isfinite(table[name]))


def test_embedded_spans_are_calendar_quarters_but_at_the_n0009_and_n0010_starts():
    table = reference_table()
    moved = {
        str(row["quarter"]): str(row["start"])
        for row in table
        if row["start"] != f"{quarter_start(label_index(row['quarter']))}T00:00:00"
    }
    assert moved == EMBEDDED_MOVED_STARTS


def test_embedded_coefficients_cover_both_axes_and_gradients():
    assert set(COEFFICIENTS) == {"dz", "dy"}
    for by_gradient in COEFFICIENTS.values():
        assert set(by_gradient) == set(GRADIENT_MSIDS)


def test_embedded_coefficients_are_in_degrees_per_kelvin():
    # as PERIFIDCORR's: about 1e-4 to 4e-3 deg per K; arcsec per K would be 3600 times larger
    for by_gradient in COEFFICIENTS.values():
        assert all(1e-6 < abs(value) < 1e-2 for value in by_gradient.values())


def test_coefficients_per_sigma_is_each_coefficient_times_its_sigma():
    per_sigma = coefficients_per_sigma(
        HAND_COEFFICIENTS, {"OOBAGRD3": 0.1, "OOBAGRD6": 0.01}
    )
    assert per_sigma["dz"]["OOBAGRD3"] == pytest.approx(4e-5)
    assert per_sigma["dz"]["OOBAGRD6"] == pytest.approx(-2e-5)
    assert per_sigma["dy"]["OOBAGRD3"] == pytest.approx(3e-5)


def test_normalized_form_gives_the_same_term():
    # k x (gradient - reference) / sigma, with k in deg per sigma, is the same term
    first = vector_table()[0]
    references = reference_table()
    row = references[list(references["quarter"]).index(first["date"][:4] + "Q2")]
    assert first["date"].startswith("2008-04")  # the first vector is in 2008Q2
    per_sigma = coefficients_per_sigma()
    term = gradient_term(first["date"], {name: first[name] for name in GRADIENT_MSIDS})
    for axis_name in ("dz", "dy"):
        normalized = sum(
            per_sigma[axis_name][name] * (first[name] - row[name]) / SIGMAS[name]
            for name in GRADIENT_MSIDS
        )
        assert term[axis_name][0] == pytest.approx(normalized)


def test_embedded_sigmas_are_positive_for_both_gradients():
    assert set(SIGMAS) == set(GRADIENT_MSIDS)
    assert all(sigma > 0 for sigma in SIGMAS.values())


def test_embedded_test_vectors_reproduce():
    vectors = vector_table()
    term = gradient_term(
        vectors["date"], {name: vectors[name] for name in GRADIENT_MSIDS}
    )
    for axis_name in ("dz", "dy"):
        assert str(vectors[axis_name].unit) == "deg"
        assert np.allclose(term[axis_name], vectors[axis_name], rtol=0, atol=1e-9)
    reasons = np.where(
        term["no_telemetry"],
        "no telemetry",
        np.where(term["no_reference"], "no table row", "-"),
    )
    assert reasons.tolist() == [str(reason) for reason in vectors["no_term"]]
