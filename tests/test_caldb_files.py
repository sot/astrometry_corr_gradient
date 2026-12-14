"""Tests for astrometry_corr_gradient.caldb_files: the CALALIGN files with the gradient term in PERIFIDCORR.

Three small made-up shipped CALALIGN files (2020-01-01, 2020-07-02 12:00 and
2021-07-02 12:00) stand in for the CALDB, with a made-up quarterly matrix table
and reference table; the term itself is checked against the module's own
numbers.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from cxotime import CxoTime

from astrometry_corr_gradient import gradient_term
from astrometry_corr_gradient.caldb_files import (
    GRADIENT_COLUMNS,
    build_file,
    file_plan,
    header_seconds,
    misalign_matrix,
    misalign_offsets,
    perifidcorr_row,
    shipped_epochs,
    term_from_perifidcorr,
    write_file_set,
)
from astrometry_corr_gradient.calibration import reference_spans

DETECTORS = ("ACIS-S", "ACIS-I", "HRC-S", "HRC-I")
PERISCOPE = {
    "PERI_Y_OOBAGRD3": 6.981457e-04,
    "PERI_Y_OOBAGRD6": -1.670092e-03,
    "PERI_Z_OOBAGRD3": 9.515783e-05,
    "PERI_Z_OOBAGRD6": -2.790848e-03,
}
SHIPPED_STARTS = ("2020-01-01T00:00:00", "2020-07-02T12:00:00", "2021-07-02T12:00:00")
QUARTERLY_FROM = "2021-07-02T12:00:00"
COEFFICIENTS = {
    "dy": {"OOBAGRD3": 4.0e-4, "OOBAGRD6": -3.0e-3},
    "dz": {"OOBAGRD3": 1.0e-4, "OOBAGRD6": -4.0e-3},
}
SIGMAS = {"OOBAGRD3": 0.17, "OOBAGRD6": 0.014}


def shipped_offsets(number: int, detector: str) -> tuple[float, float, float]:
    """dy, dz (arcsec) and roll (deg) of shipped file ``number``'s matrix for a detector."""
    position = DETECTORS.index(detector)
    return (
        80.0 + number + position,
        50.0 - number + 0.5 * position,
        0.01 * (position + 1),
    )


def fid_alignment(detector: str) -> np.ndarray:
    """A detector's ACA_MISALIGN @ ACA_SC_ALIGN @ FTS_MISALIGN, the same in every shipped file, as in the real ones."""
    position = DETECTORS.index(detector)
    return misalign_matrix(30.0 + position, -20.0 + position, 0.002 * position)


def write_shipped(path, number: int, start: str) -> None:
    """A minimal shipped CALALIGN file: CALALIGN (lookup key ALIGN) and PERIFIDCORR.

    ACA_SC_ALIGN is the identity and FTS_MISALIGN makes each detector's
    ACA_MISALIGN @ ACA_SC_ALIGN @ FTS_MISALIGN the same in every file, as in
    every real shipped file.
    """
    matrices = np.array(
        [misalign_matrix(*shipped_offsets(number, detector)) for detector in DETECTORS]
    )
    nominal = np.array([np.eye(3) for _ in DETECTORS])
    fts = np.array(
        [
            matrix.T @ fid_alignment(detector)
            for matrix, detector in zip(matrices, DETECTORS, strict=True)
        ]
    )
    calalign = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="INSTR_ID", format="9A", array=np.array(DETECTORS)),
            fits.Column(name="ACA_SC_ALIGN", format="9D", dim="(3,3)", array=nominal),
            fits.Column(name="ACA_MISALIGN", format="9D", dim="(3,3)", array=matrices),
            fits.Column(name="FTS_MISALIGN", format="9D", dim="(3,3)", array=fts),
        ],
        name="CALALIGN",
    )
    calalign.header["CVSD0001"] = start
    calalign.header["CVST0001"] = start[11:]
    calalign.header["CCNM0001"] = "ALIGN"
    calalign.header["TSTART"] = CxoTime(start).secs
    calalign.header["TSTOP"] = CxoTime(start).secs + 1.0e7
    peri = fits.BinTableHDU.from_columns(
        [
            fits.Column(name=name, format="E", array=np.array([value], np.float32))
            for name, value in PERISCOPE.items()
        ],
        name="PERIFIDCORR",
    )
    peri.header["CVSD0001"] = start
    fits.HDUList([fits.PrimaryHDU(), calalign, peri]).writeto(path)


@pytest.fixture
def shipped_dir(tmp_path):
    folder = tmp_path / "shipped"
    folder.mkdir()
    for number, start in enumerate(SHIPPED_STARTS):
        write_shipped(folder / f"pcadD{start[:10]}alignN0010.fits", number, start)
    return folder


def quarterly_table() -> Table:
    """Quarterly matrices (dy, dz in arcsec) for 2021Q3 to 2022Q1, as data/calalign_candidate_n0011.ecsv holds them."""
    rows = []
    for number, (start, stop) in enumerate(
        [
            ("2021-07-02", "2021-10-01"),
            ("2021-10-01", "2022-01-01"),
            ("2022-01-01", "2050:001:00:00:00.00"),
        ]
    ):
        for position, detector in enumerate(DETECTORS):
            rows.append(
                {
                    "detector": detector,
                    "start": start,
                    "stop": stop,
                    "dy": 85.0 + 0.1 * number + position,
                    "dz": 51.0 - 0.2 * number + position,
                }
            )
    return Table(rows=rows)


def made_up_references() -> Table:
    """References for 2020Q1 to 2022Q1 over calendar quarters; 2022Q1 lags (from 2021Q4)."""
    spans = reference_spans(
        gradient_term.label_index("2020Q1"), gradient_term.label_index("2022Q1")
    )
    labels = list(spans["quarter"])
    return Table(
        {
            "quarter": labels,
            "start": spans["start"],
            "stop": spans["stop"],
            "from_quarter": labels[:-1] + ["2021Q4"],
            "observations": [50] * len(labels),
            "OOBAGRD3": -0.1 * np.arange(len(labels)),
            "OOBAGRD6": 0.10 + 0.001 * np.arange(len(labels)),
            "basis": ["matched"] * len(labels),
        }
    )


def test_misalign_matrix_and_offsets_round_trip():
    matrix = misalign_matrix(85.25, 50.5, 0.02)
    assert misalign_offsets(matrix) == pytest.approx((85.25, 50.5, 0.02), abs=1e-9)
    assert matrix @ matrix.T == pytest.approx(np.eye(3), abs=1e-12)  # a rotation


def test_shipped_epochs_read_each_files_start(shipped_dir):
    epochs = shipped_epochs(shipped_dir)
    assert list(epochs["start"]) == list(SHIPPED_STARTS)
    assert [path.name for path in epochs["path"]] == [
        "pcadD2020-01-01alignN0010.fits",
        "pcadD2020-07-02alignN0010.fits",
        "pcadD2021-07-02alignN0010.fits",
    ]


def moved_references() -> Table:
    """The same, with 2020Q3 and 2021Q3 starting at the July 2 12:00 CALALIGN starts."""
    table = made_up_references()
    for quarter, start in (
        ("2020Q3", "2020-07-02T12:00:00"),
        ("2021Q3", "2021-07-02T12:00:00"),
    ):
        position = list(table["quarter"]).index(quarter)
        table["start"][position] = start
        table["stop"][position - 1] = start
    return table


def test_file_plan_splits_every_shipped_epoch_at_the_quarters(shipped_dir):
    plan = file_plan(shipped_epochs(shipped_dir), made_up_references(), QUARTERLY_FROM)
    assert list(plan["start"]) == [
        "2020-01-01T00:00:00",
        "2020-04-01T00:00:00",
        "2020-07-01T00:00:00",
        "2020-07-02T12:00:00",  # a shipped epoch starts inside the quarter
        "2020-10-01T00:00:00",
        "2021-01-01T00:00:00",
        "2021-04-01T00:00:00",
        "2021-07-01T00:00:00",
        "2021-07-02T12:00:00",  # the quarterly matrices start
        "2021-10-01T00:00:00",
        "2022-01-01T00:00:00",
    ]
    assert list(plan["stop"][:-1]) == list(plan["start"][1:])
    assert plan["stop"][-1] == ""  # the last file stays in force
    assert list(plan["quarter"][:4]) == ["2020Q1", "2020Q2", "2020Q3", "2020Q3"]
    # the shipped file in force at each start
    assert [path.name[5:15] for path in plan["template"]] == ["2020-01-01"] * 3 + [
        "2020-07-02"
    ] * 5 + ["2021-07-02"] * 3
    assert list(plan["matrix"]) == ["shipped"] * 8 + ["quarterly"] * 3
    assert list(plan["file"][:2]) == [
        "pcadD2020-01-01alignN0011.fits",
        "pcadD2020-04-01alignN0011.fits",
    ]


def test_file_plan_gives_each_file_the_quarter_its_start_names():
    # quarter starts 2002-07 to 2006-07 used to come back from CXC seconds a few
    # nanoseconds early, in the quarter before
    epochs = Table(
        {
            "path": np.array([Path("pcadD2002-01-01alignN0008.fits")], dtype=object),
            "start": ["2002-01-01T00:00:00"],
        }
    )
    spans = reference_spans(
        gradient_term.label_index("2002Q1"), gradient_term.label_index("2008Q1")
    )
    plan = file_plan(epochs, spans, QUARTERLY_FROM)
    assert len(plan) == 25
    assert list(plan["quarter"]) == [
        f"{start[:4]}Q{(int(start[5:7]) - 1) // 3 + 1}" for start in plan["start"]
    ]


def test_file_plan_follows_the_reference_spans(shipped_dir):
    # no file from July 1 to the July 2 12:00 start: it is part of 2020Q2's span
    plan = file_plan(shipped_epochs(shipped_dir), moved_references(), QUARTERLY_FROM)
    assert list(plan["start"]) == [
        "2020-01-01T00:00:00",
        "2020-04-01T00:00:00",
        "2020-07-02T12:00:00",
        "2020-10-01T00:00:00",
        "2021-01-01T00:00:00",
        "2021-04-01T00:00:00",
        "2021-07-02T12:00:00",
        "2021-10-01T00:00:00",
        "2022-01-01T00:00:00",
    ]
    assert list(plan["quarter"]) == [
        "2020Q1",
        "2020Q2",
        "2020Q3",
        "2020Q4",
        "2021Q1",
        "2021Q2",
        "2021Q3",
        "2021Q4",
        "2022Q1",
    ]
    assert list(plan["matrix"]) == ["shipped"] * 6 + ["quarterly"] * 3


def test_file_plan_refuses_a_file_outside_the_spans(shipped_dir):
    with pytest.raises(ValueError, match="2020-01-01"):
        file_plan(shipped_epochs(shipped_dir), made_up_references()[1:], QUARTERLY_FROM)


def test_header_seconds_count_whole_utc_days_from_1998_as_the_shipped_files():
    # the shipped pcadD2020-07-02alignN0010.fits and pcadD2021-07-02alignN0010.fits TSTART
    assert header_seconds("2020-07-02T00:00:00") == 710035200.0
    assert header_seconds("2021-07-02T12:00:00") == 741614400.0


def test_perifidcorr_row_is_the_normalized_term_and_the_quarters_references():
    references = made_up_references()
    row = perifidcorr_row(PERISCOPE, COEFFICIENTS, SIGMAS, references[2])
    assert row["GRAD_Y_OOBAGRD3"] == pytest.approx(4.0e-4 * 0.17)  # k = c x s, deg
    assert row["GRAD_Z_OOBAGRD6"] == pytest.approx(-4.0e-3 * 0.014)
    assert row["SIG_OOBAGRD3"] == 0.17
    assert row["REF_OOBAGRD3"] == pytest.approx(-0.2)
    assert "REF_QTR" not in row and "REF_FROM" not in row  # the pipeline reads neither
    assert row["PERI_Y_OOBAGRD3"] == PERISCOPE["PERI_Y_OOBAGRD3"]


def test_term_from_perifidcorr_reproduces_the_modules_test_vectors():
    references = gradient_term.reference_table()
    for vector in gradient_term.vector_table():
        if vector["no_term"] != "-":
            continue
        row_number = int(gradient_term.reference_rows(vector["date"], references)[0])
        row = perifidcorr_row(
            PERISCOPE,
            gradient_term.COEFFICIENTS,
            gradient_term.SIGMAS,
            references[row_number],
        )
        gradients = {name: float(vector[name]) for name in gradient_term.GRADIENT_MSIDS}
        term_y, term_z = term_from_perifidcorr(row, gradients)
        assert term_y == pytest.approx(float(vector["dy"]), abs=1e-9)
        assert term_z == pytest.approx(float(vector["dz"]), abs=1e-9)


def test_built_file_keeps_the_shipped_matrix_and_carries_the_term(shipped_dir):
    plan = file_plan(shipped_epochs(shipped_dir), made_up_references(), QUARTERLY_FROM)
    hdus = build_file(
        plan[
            2
        ],  # 2020-07-01 to 2020-07-02 12:00: the 2020-01-01 matrix, 2020Q3's references
        COEFFICIENTS,
        SIGMAS,
        made_up_references(),
        quarterly_table(),
        made="2026-12-02T12:00:00",
    )
    with fits.open(shipped_dir / "pcadD2020-01-01alignN0010.fits") as shipped:
        assert np.array_equal(
            hdus["CALALIGN"].data["ACA_MISALIGN"],
            shipped["CALALIGN"].data["ACA_MISALIGN"],
        )
    peri = hdus["PERIFIDCORR"]
    assert len(peri.data) == 1
    assert "REF_QTR" not in peri.columns.names
    assert "REF_FROM" not in peri.columns.names
    assert peri.data["REF_OOBAGRD3"][0] == pytest.approx(-0.2)
    # 4-byte floats, as the shipped periscope columns and aca_corr_fid's floats
    assert set(peri.columns.formats) == {"E"}
    assert peri.data["PERI_Y_OOBAGRD3"][0] == pytest.approx(
        PERISCOPE["PERI_Y_OOBAGRD3"]
    )
    units = dict(zip(peri.columns.names, peri.columns.units, strict=True))
    assert units["PERI_Y_OOBAGRD3"] == "deg/K"
    assert units["GRAD_Y_OOBAGRD3"] == "deg"
    assert units["SIG_OOBAGRD3"] == units["REF_OOBAGRD3"] == "K"
    for hdu in (hdus["CALALIGN"], peri):
        assert hdu.header["CVSD0001"] == "2020-07-01T00:00:00"
    assert hdus["CALALIGN"].header["CVST0001"] == "00:00:00"
    # whole UTC days from 1998-01-01; TSTOP 1 s before the next file's start
    assert hdus["CALALIGN"].header["TSTART"] == 709948800.0
    assert hdus["CALALIGN"].header["TSTOP"] == 710078399.0
    assert hdus["CALALIGN"].header["CCNM0001"] == "ALIGN"
    assert any("2020Q3" in str(line) for line in hdus["CALALIGN"].header["HISTORY"])


def test_quarterly_file_has_the_quarters_offsets_and_the_shipped_roll(shipped_dir):
    plan = file_plan(shipped_epochs(shipped_dir), made_up_references(), QUARTERLY_FROM)
    hdus = build_file(
        plan[9],  # 2021Q4
        COEFFICIENTS,
        SIGMAS,
        made_up_references(),
        quarterly_table(),
        made="2026-12-02T12:00:00",
    )
    data = hdus["CALALIGN"].data
    for detector, matrix in zip(data["INSTR_ID"], data["ACA_MISALIGN"], strict=True):
        position = DETECTORS.index(detector.strip())
        dy, dz, roll = misalign_offsets(np.asarray(matrix))
        assert dy == pytest.approx(85.1 + position, abs=1e-9)
        assert dz == pytest.approx(50.8 + position, abs=1e-9)
        assert roll == pytest.approx(shipped_offsets(2, detector.strip())[2], abs=1e-9)


def test_quarterly_file_keeps_each_detectors_fid_alignment(shipped_dir):
    """FTS_MISALIGN takes the opposite turn, so ACA_MISALIGN @ ACA_SC_ALIGN @ FTS_MISALIGN stays the shipped one.

    asp_solve fits the fid lights with that product (fid frame to ACA frame)
    and the attitude with ACA_MISALIGN alone, so only the attitude moves; every
    shipped update has kept the product, as astromon's set_calalign_offsets.py
    does.
    """
    plan = file_plan(shipped_epochs(shipped_dir), made_up_references(), QUARTERLY_FROM)
    hdus = build_file(
        plan[9],  # 2021Q4
        COEFFICIENTS,
        SIGMAS,
        made_up_references(),
        quarterly_table(),
        made="2026-12-02T12:00:00",
    )
    data = hdus["CALALIGN"].data
    for row in data:
        detector = row["INSTR_ID"].strip()
        aca = np.asarray(row["ACA_MISALIGN"])
        fts = np.asarray(row["FTS_MISALIGN"])
        product = aca @ np.asarray(row["ACA_SC_ALIGN"]) @ fts
        assert np.allclose(product, fid_alignment(detector), rtol=0, atol=1e-13)
        assert np.allclose(fts @ fts.T, np.eye(3), rtol=0, atol=1e-13)
        # the quarterly ACA_MISALIGN differs from the template's, so FTS_MISALIGN must too
        template_fts = misalign_matrix(*shipped_offsets(2, detector)).T @ fid_alignment(
            detector
        )
        assert not np.allclose(fts, template_fts, rtol=0, atol=1e-9)


def test_write_file_set_writes_every_file_with_good_checksums(shipped_dir, tmp_path):
    out_dir = tmp_path / "out"
    manifest = write_file_set(
        shipped_dir,
        out_dir,
        COEFFICIENTS,
        SIGMAS,
        made_up_references(),
        quarterly_table(),
        QUARTERLY_FROM,
        made="2026-12-02T12:00:00",
    )
    assert len(manifest) == 11
    assert sorted(path.name for path in out_dir.glob("*.fits")) == sorted(
        manifest["file"]
    )
    assert (out_dir / "manifest.ecsv").exists()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a bad checksum warns
        with fits.open(out_dir / manifest["file"][-1], checksum=True) as hdus:
            # 2022Q1 lags: 2021Q4's medians, as its row holds them
            assert hdus["PERIFIDCORR"].data["REF_OOBAGRD3"][0] == pytest.approx(-0.8)
            assert hdus["CALALIGN"].header["CVSD0001"] == "2022-01-01T00:00:00"
            # the last file stops 1 s before its reference span ends (2022-04-01)
            assert hdus["CALALIGN"].header["TSTART"] == 757382400.0
            assert hdus["CALALIGN"].header["TSTOP"] == 765158399.0


def test_build_file_refuses_a_quarter_without_references(shipped_dir):
    plan = file_plan(shipped_epochs(shipped_dir), made_up_references(), QUARTERLY_FROM)
    with pytest.raises(ValueError, match="2020Q1"):
        build_file(
            plan[0],
            COEFFICIENTS,
            SIGMAS,
            made_up_references()[1:],
            quarterly_table(),
            made="2026-12-02T12:00:00",
        )


def test_gradient_columns_name_each_axis_and_gradient():
    assert GRADIENT_COLUMNS == {
        ("dy", "OOBAGRD3"): "GRAD_Y_OOBAGRD3",
        ("dy", "OOBAGRD6"): "GRAD_Y_OOBAGRD6",
        ("dz", "OOBAGRD3"): "GRAD_Z_OOBAGRD3",
        ("dz", "OOBAGRD6"): "GRAD_Z_OOBAGRD6",
    }


def extension_bytes(path, name: str) -> bytes:
    """An extension's data as stored in the file."""
    with fits.open(path) as hdus:
        offset, size = hdus[name]._data_offset, hdus[name]._data_size
    with open(path, "rb") as handle:
        handle.seek(offset)
        return handle.read(size)


def test_write_file_set_leaves_the_shipped_tables_byte_for_byte(shipped_dir, tmp_path):
    out_dir = tmp_path / "out"
    manifest = write_file_set(
        shipped_dir,
        out_dir,
        COEFFICIENTS,
        SIGMAS,
        made_up_references(),
        quarterly_table(),
        QUARTERLY_FROM,
        made="2026-12-02T12:00:00",
    )
    for row in manifest:
        if row["matrix"] == "shipped":
            assert extension_bytes(
                out_dir / row["file"], "CALALIGN"
            ) == extension_bytes(shipped_dir / row["template"], "CALALIGN")


def test_write_file_set_refuses_a_folder_with_other_calalign_files(
    shipped_dir, tmp_path
):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "pcadD2020-07-01alignN0011.fits").write_bytes(b"")  # from an older plan
    with pytest.raises(ValueError, match="pcadD2020-07-01alignN0011.fits"):
        write_file_set(
            shipped_dir,
            out_dir,
            COEFFICIENTS,
            SIGMAS,
            moved_references(),
            quarterly_table(),
            QUARTERLY_FROM,
            made="2026-12-02T12:00:00",
        )
