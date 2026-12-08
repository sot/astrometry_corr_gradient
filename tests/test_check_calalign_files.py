"""Tests for scripts/check_calalign_files.py, on a small file set built from made-up shipped files."""

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from cxotime import CxoTime

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_calalign_files
from test_caldb_files import (
    COEFFICIENTS,
    DETECTORS,
    QUARTERLY_FROM,
    SHIPPED_STARTS,
    SIGMAS,
    made_up_references,
    quarterly_table,
    shipped_offsets,
    write_shipped,
)

from astrometry_corr_gradient import gradient_term
from astrometry_corr_gradient.caldb_files import write_file_set

GRADIENTS = {"OOBAGRD3": 0.3, "OOBAGRD6": 0.12}
# a source in each kind of file: two shipped matrices, two quarterly ones
SOURCES = [
    ("2020-03-15T00:00:00", "ACIS-S", ("shipped", 0)),
    ("2021-02-01T00:00:00", "HRC-I", ("shipped", 1)),
    ("2021-08-01T00:00:00", "ACIS-I", ("quarterly", 0)),
    ("2021-11-15T00:00:00", "HRC-S", ("quarterly", 1)),
]


def expected_matrix(detector: str, kind: tuple[str, int]) -> tuple[float, float]:
    """dy, dz (arcsec) the test files hold for a detector: a shipped file's, or a quarter's."""
    source, number = kind
    if source == "shipped":
        return shipped_offsets(number, detector)[:2]
    position = DETECTORS.index(detector)
    return 85.0 + 0.1 * number + position, 51.0 - 0.2 * number + position


def expected_sources() -> check_calalign_files.Sources:
    """The sources with what the files should give them: matrix (arcsec) and term (deg)."""
    dates = [date for date, _, _ in SOURCES]
    references = made_up_references()
    rows = gradient_term.reference_rows(np.array(dates), references)
    matrices = np.array(
        [expected_matrix(detector, kind) for _, detector, kind in SOURCES]
    )
    term = {
        axis_name: np.array(
            [
                sum(
                    COEFFICIENTS[axis_name][name]
                    * (GRADIENTS[name] - float(references[name][row]))
                    for name in GRADIENTS
                )
                for row in rows
            ]
        )
        for axis_name in ("dy", "dz")
    }
    return check_calalign_files.Sources(
        times=CxoTime(dates).secs,
        detectors=np.array([detector for _, detector, _ in SOURCES]),
        gradients={
            name: np.full(len(SOURCES), value) for name, value in GRADIENTS.items()
        },
        matrix={"dy": matrices[:, 0], "dz": matrices[:, 1]},
        term=term,
    )


@pytest.fixture
def shipped_dir(tmp_path) -> Path:
    """The made-up shipped files of test_caldb_files."""
    folder = tmp_path / "shipped"
    folder.mkdir()
    for number, start in enumerate(SHIPPED_STARTS):
        write_shipped(folder / f"pcadD{start[:10]}alignN0010.fits", number, start)
    return folder


@pytest.fixture
def file_set(shipped_dir, tmp_path) -> Path:
    out_dir = tmp_path / "n0011"
    write_file_set(
        shipped_dir,
        out_dir,
        COEFFICIENTS,
        SIGMAS,
        made_up_references(),
        quarterly_table(),
        QUARTERLY_FROM,
        made="2026-12-08T12:00:00",
    )
    return out_dir


def test_pick_files_takes_the_latest_start_at_or_before_each_time():
    starts = np.array([0.0, 10.0, 20.0])
    picks = check_calalign_files.pick_files(starts, np.array([0.0, 5.0, 10.0, 25.0]))
    assert list(picks) == [0, 0, 1, 2]
    with pytest.raises(ValueError, match="before the first file"):
        check_calalign_files.pick_files(starts, np.array([-1.0]))


def test_file_term_is_the_normalized_sum_over_both_gradients():
    peri = {
        "GRAD_Y_OOBAGRD3": 2.0,
        "GRAD_Y_OOBAGRD6": 3.0,
        "GRAD_Z_OOBAGRD3": -1.0,
        "GRAD_Z_OOBAGRD6": 0.5,
        "SIG_OOBAGRD3": 0.5,
        "SIG_OOBAGRD6": 0.25,
        "REF_OOBAGRD3": 1.0,
        "REF_OOBAGRD6": 2.0,
    }
    term = check_calalign_files.file_term(
        peri, {"OOBAGRD3": np.array([1.5]), "OOBAGRD6": np.array([2.5])}
    )
    assert term["dy"][0] == pytest.approx(2.0 * 0.5 / 0.5 + 3.0 * 0.5 / 0.25)
    assert term["dz"][0] == pytest.approx(-1.0 * 0.5 / 0.5 + 0.5 * 0.5 / 0.25)


def test_a_good_file_set_passes(file_set):
    files = check_calalign_files.read_files(file_set)
    worst = check_calalign_files.check_files(
        files, expected_sources(), made_up_references()
    )
    assert check_calalign_files.failures(worst) == []
    assert set(worst) == {"matrix", "term", "fid_alignment", "reference"}


def edit_file(path: Path, extension: str, column: str, change) -> None:
    """Change one column of one extension in place, as a broken file would have it."""
    with fits.open(path, mode="update") as hdus:
        data = hdus[extension].data
        data[column] = change(np.array(data[column]))


def test_a_wrong_reference_fails_the_reference_and_term_checks(file_set, tmp_path):
    broken = tmp_path / "broken"
    shutil.copytree(file_set, broken)
    # 2021Q3's file holds the source on 2021-08-01
    edit_file(
        broken / "pcadD2021-07-02alignN0011.fits",
        "PERIFIDCORR",
        "REF_OOBAGRD3",
        lambda values: values + 0.01,
    )
    worst = check_calalign_files.check_files(
        check_calalign_files.read_files(broken),
        expected_sources(),
        made_up_references(),
    )
    failed = check_calalign_files.failures(worst)
    assert any(line.startswith("reference") for line in failed)
    assert any(line.startswith("term") for line in failed)


def test_an_uncompensated_fts_misalign_fails_the_fid_alignment_check(
    file_set, shipped_dir, tmp_path
):
    broken = tmp_path / "broken"
    shutil.copytree(file_set, broken)
    # put back the shipped FTS_MISALIGN, as the first N0011 build had it
    with fits.open(shipped_dir / "pcadD2021-07-02alignN0010.fits") as shipped:
        template = np.array(shipped["CALALIGN"].data["FTS_MISALIGN"])
    edit_file(
        broken / "pcadD2021-10-01alignN0011.fits",
        "CALALIGN",
        "FTS_MISALIGN",
        lambda _: template,
    )
    worst = check_calalign_files.check_files(
        check_calalign_files.read_files(broken),
        expected_sources(),
        made_up_references(),
    )
    failed = check_calalign_files.failures(worst)
    assert [line.split(":")[0] for line in failed] == ["fid_alignment"]


def test_a_wrong_matrix_fails_the_matrix_check(file_set, tmp_path):
    broken = tmp_path / "broken"
    shutil.copytree(file_set, broken)
    edit_file(
        broken / "pcadD2020-01-01alignN0011.fits",
        "CALALIGN",
        "ACA_MISALIGN",
        lambda values: np.array([np.eye(3)] * len(values)),
    )
    worst = check_calalign_files.check_files(
        check_calalign_files.read_files(broken),
        expected_sources(),
        made_up_references(),
    )
    assert any(
        line.startswith("matrix") for line in check_calalign_files.failures(worst)
    )
