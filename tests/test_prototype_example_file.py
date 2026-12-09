"""The prototype notebook's example CALALIGN file: still what this package's numbers make.

notebooks/pcadD2020-10-01alignN0011.fits is the N0011 file obsid 23059's
aspect interval would pick. If the coefficients, sigmas or references change,
these fail until the file is rebuilt (scripts/make_calalign_files.py) and
copied over.
"""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrometry_corr_gradient import calalign, caldb_files, gradient_term

EXAMPLE_FILE = (
    Path(__file__).parent.parent / "notebooks" / "pcadD2020-10-01alignN0011.fits"
)
SHIPPED_FILE = "pcadD2020-07-02alignN0010.fits"  # the file in force before it


def test_example_file_holds_the_2020q4_gradient_term():
    reference = caldb_files.reference_for(gradient_term.reference_table(), "2020Q4")
    no_periscope = {name: np.nan for name in caldb_files.PERISCOPE_COLUMNS}
    expected = caldb_files.perifidcorr_row(
        no_periscope, gradient_term.COEFFICIENTS, gradient_term.SIGMAS, reference
    )
    with fits.open(EXAMPLE_FILE) as hdus:
        assert hdus["CALALIGN"].header["CVSD0001"] == "2020-10-01T00:00:00"
        row = hdus["PERIFIDCORR"].data[0]
        for name, value in expected.items():
            if name in caldb_files.PERISCOPE_COLUMNS:
                continue
            assert float(row[name]) == pytest.approx(value, rel=1e-6), name


def test_example_file_keeps_the_shipped_matrices():
    shipped = calalign.calalign_table()
    shipped = shipped[shipped["file"] == SHIPPED_FILE]
    with fits.open(EXAMPLE_FILE) as hdus:
        data = hdus["CALALIGN"].data
        for detector, matrix in zip(
            data["INSTR_ID"], data["ACA_MISALIGN"], strict=True
        ):
            dy, dz, _ = caldb_files.misalign_offsets(np.reshape(matrix, (3, 3)))
            row = shipped[shipped["detector"] == detector.strip()][0]
            assert dy == pytest.approx(row["dy"], abs=1e-6), detector
            assert dz == pytest.approx(row["dz"], abs=1e-6), detector
