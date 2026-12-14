"""Check a set of CALALIGN files with the gradient term against this package's numbers.

Reads the files the way the CALDB lookup would use them, without this
package's file-building code, and compares what they give each matched source
in the calibration set with what the validation applies:

- **matrix:** the ACA_MISALIGN of the file the lookup picks (the latest
  CVSD0001 at or before the observation) against today's CALDB plus the
  candidate N0011 matrices (``calalign.current_caldb_matrices``), as dy and dz;
- **term:** the term from the file's PERIFIDCORR columns,
  ``sum of GRAD * (G - REF) / SIG``, against ``gradient_term.gradient_term``;
- **fid_alignment:** ``ACA_MISALIGN @ ACA_SC_ALIGN @ FTS_MISALIGN`` the same in
  every file for each detector, as in every shipped file;
- **reference:** every file's REF_* against the reference row for its start,
  so files no source falls in are checked too.

Logs the largest difference of each kind and exits 1 if one is over its
tolerance::

    python scripts/check_calalign_files.py FILE_DIR
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack
from cxotime import CxoTime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # this checkout's package, before any installed copy
from astrometry_corr_gradient import gradient_term
from astrometry_corr_gradient.calalign import calalign_table, current_caldb_matrices
from astrometry_corr_gradient.caldb_files import misalign_offsets

CALIBRATION_SET_PATH = ROOT / "notebooks" / "gradient_term_calibration_set.ecsv"
CANDIDATE_PATH = (
    ROOT / "astrometry_corr_gradient" / "data" / "calalign_candidate_n0011.ecsv"
)
ARCSEC_PER_DEG = 3600.0
ARCSEC_PER_RAD = 206264.806
GRADIENTS = ("OOBAGRD3", "OOBAGRD6")
AXIS_LETTERS = {"dy": "Y", "dz": "Z"}
# arcsec for matrix, term and fid_alignment; K for reference (the files hold 4-byte floats)
TOLERANCES = {"matrix": 1e-6, "term": 1e-5, "fid_alignment": 1e-8, "reference": 1e-5}
UNITS = {
    "matrix": "arcsec",
    "term": "arcsec",
    "fid_alignment": "arcsec",
    "reference": "K",
}

LOGGER = logging.getLogger(__name__)


class Sources(NamedTuple):
    """Matched sources and what the files should give them."""

    times: np.ndarray  # CXC seconds
    detectors: np.ndarray  # str
    gradients: dict[str, np.ndarray]  # mean OOBAGRD3 and OOBAGRD6, K
    matrix: dict[str, np.ndarray]  # expected ACA_MISALIGN dy and dz, arcsec
    term: dict[str, np.ndarray]  # expected term dy and dz, deg; NaN where none


def read_files(folder: Path) -> list[dict]:
    """Each file's name, start (CVSD0001, ISO and CXC seconds), matrices per detector and PERIFIDCORR row, in start order."""
    files = []
    for path in sorted(Path(folder).glob("pcadD*align*.fits")):
        with fits.open(path) as hdus:
            calalign = hdus["CALALIGN"]
            matrices = {
                str(row["INSTR_ID"]).strip(): {
                    name: np.array(row[name], float).reshape(3, 3)
                    for name in ("ACA_MISALIGN", "ACA_SC_ALIGN", "FTS_MISALIGN")
                }
                for row in calalign.data
            }
            peri = hdus["PERIFIDCORR"].data
            files.append(
                {
                    "name": path.name,
                    "start": str(calalign.header["CVSD0001"]),
                    "start_secs": float(CxoTime(calalign.header["CVSD0001"]).secs),
                    "matrices": matrices,
                    "peri": {name: float(peri[name][0]) for name in peri.columns.names},
                }
            )
    if not files:
        raise FileNotFoundError(f"no CALALIGN files in {folder}")
    files.sort(key=lambda entry: entry["start_secs"])
    return files


def pick_files(starts: np.ndarray, times: np.ndarray) -> np.ndarray:
    """The file the CALDB lookup picks at each time: the latest start at or before it.

    >>> pick_files(np.array([0.0, 10.0]), np.array([0.0, 9.0, 10.0])).tolist()
    [0, 0, 1]
    """
    picks = np.searchsorted(starts, times, side="right") - 1
    if (picks < 0).any():
        raise ValueError("a time before the first file")
    return picks


def file_term(peri: dict, gradients: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The term (deg) from a PERIFIDCORR row's columns: per axis, sum of GRAD * (G - REF) / SIG."""
    return {
        axis_name: sum(
            peri[f"GRAD_{letter}_{name}"]
            * (np.asarray(gradients[name], float) - peri[f"REF_{name}"])
            / peri[f"SIG_{name}"]
            for name in GRADIENTS
        )
        for axis_name, letter in AXIS_LETTERS.items()
    }


def fid_alignment(matrices: dict[str, np.ndarray]) -> np.ndarray:
    """ACA_MISALIGN @ ACA_SC_ALIGN @ FTS_MISALIGN: the fid frame to the ACA frame, as asp_solve fits the fids."""
    return (
        matrices["ACA_MISALIGN"] @ matrices["ACA_SC_ALIGN"] @ matrices["FTS_MISALIGN"]
    )


def rotation_arcsec(matrix: np.ndarray, reference: np.ndarray) -> float:
    """The largest small-angle component (arcsec) of the turn from ``reference`` to ``matrix``."""
    delta = matrix @ reference.T
    return float(ARCSEC_PER_RAD * np.abs([delta[1, 2], delta[0, 2], delta[0, 1]]).max())


def check_files(
    files: list[dict], sources: Sources, references: Table
) -> dict[str, float]:
    """The largest difference of each kind (see the module docstring): matrix, term, fid_alignment, reference."""
    starts = np.array([entry["start_secs"] for entry in files])
    picks = pick_files(starts, sources.times)
    worst = {name: 0.0 for name in TOLERANCES}
    for index in np.unique(picks):
        rows = picks == index
        entry = files[index]
        offsets = np.array(
            [
                misalign_offsets(entry["matrices"][detector]["ACA_MISALIGN"])[:2]
                for detector in sources.detectors[rows]
            ]
        )
        term = file_term(
            entry["peri"],
            {name: values[rows] for name, values in sources.gradients.items()},
        )
        for position, axis_name in enumerate(AXIS_LETTERS):
            worst["matrix"] = max(
                worst["matrix"],
                float(
                    np.abs(offsets[:, position] - sources.matrix[axis_name][rows]).max()
                ),
            )
            expected = np.asarray(sources.term[axis_name][rows], float)
            has_term = np.isfinite(expected)
            if has_term.any():
                worst["term"] = max(
                    worst["term"],
                    float(
                        ARCSEC_PER_DEG
                        * np.abs(term[axis_name][has_term] - expected[has_term]).max()
                    ),
                )
    first = files[0]["matrices"]
    for entry in files:
        for detector, matrices in entry["matrices"].items():
            worst["fid_alignment"] = max(
                worst["fid_alignment"],
                rotation_arcsec(
                    fid_alignment(matrices), fid_alignment(first[detector])
                ),
            )
    rows = gradient_term.reference_rows(
        np.array([entry["start"] for entry in files]), references
    )
    if (rows < 0).any():
        missing = [
            entry["name"] for entry, row in zip(files, rows, strict=True) if row < 0
        ]
        raise ValueError(f"files with no reference row: {missing}")
    for entry, row in zip(files, rows, strict=True):
        for name in GRADIENTS:
            worst["reference"] = max(
                worst["reference"],
                abs(entry["peri"][f"REF_{name}"] - float(references[name][row])),
            )
    return worst


def failures(
    worst: dict[str, float], tolerances: dict[str, float] = TOLERANCES
) -> list[str]:
    """One line per kind whose largest difference is over its tolerance.

    >>> failures({"matrix": 0.5, "term": 0.0}, {"matrix": 1e-6, "term": 1e-5})
    ['matrix: 5.0e-01 arcsec, over 1.0e-06']
    """
    return [
        f"{name}: {worst[name]:.1e} {UNITS[name]}, over {tolerance:.1e}"
        for name, tolerance in tolerances.items()
        if worst[name] > tolerance
    ]


def calibration_sources(
    calibration_set: Path = CALIBRATION_SET_PATH, candidates: Path = CANDIDATE_PATH
) -> Sources:
    """The calibration set's sources with the matrix and term the validation applies to them."""
    table = Table.read(calibration_set, format="ascii.ecsv")
    dates = np.asarray(table["date"]).astype(str)
    times = CxoTime(dates).secs
    detectors = np.asarray(table["detector"]).astype(str)
    gradients = {name: np.asarray(table[name], float) for name in GRADIENTS}
    matrices = vstack(
        [calalign_table(), calalign_table(candidates)], metadata_conflicts="silent"
    )
    dy, dz = current_caldb_matrices(detectors, times, matrices)
    term = gradient_term.gradient_term(dates, gradients)
    no_reference = np.asarray(term["no_reference"], bool)
    return Sources(
        times=times,
        detectors=detectors,
        gradients=gradients,
        matrix={"dy": np.asarray(dy, float), "dz": np.asarray(dz, float)},
        term={
            axis_name: np.where(
                no_reference, np.nan, np.asarray(term[axis_name], float)
            )
            for axis_name in AXIS_LETTERS
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file_dir", help="folder of the CALALIGN files to check")
    args = parser.parse_args(argv)
    files = read_files(Path(args.file_dir).expanduser())
    sources = calibration_sources()
    picks = pick_files(
        np.array([entry["start_secs"] for entry in files]), sources.times
    )
    LOGGER.info(
        "%d files (%s to %s); %d sources fall in %d of them",
        len(files),
        files[0]["start"],
        files[-1]["start"],
        len(sources.times),
        len(np.unique(picks)),
    )
    worst = check_files(files, sources, gradient_term.reference_table())
    for name, value in worst.items():
        LOGGER.info(
            "%s: largest difference %.1e %s (tolerance %.0e)",
            name,
            value,
            UNITS[name],
            TOLERANCES[name],
        )
    failed = failures(worst)
    for line in failed:
        LOGGER.error("FAILED %s", line)
    if not failed:
        LOGGER.info("all checks pass")
    return 1 if failed else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())
