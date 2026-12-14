"""Write the full set of CALALIGN files with the gradient term, one per reference span.

From a folder of the shipped CALALIGN files (as in the CALDB) and this
package's numbers: the coefficients and sigmas (``gradient_term``), the
reference table (``gradient_term.reference_table()``, 1999Q3 on) and the
quarterly matrices (``data/calalign_candidate_n0011.ecsv``, from 2021-07-02 12:00).
See ``astrometry_corr_gradient.caldb_files`` for what each file holds. Writes
the files and ``manifest.ecsv`` to OUT_DIR, never into the CALDB:

    python scripts/make_calalign_files.py ~/caldb/pcad/align OUT_DIR
"""

import argparse
import logging
import sys
from pathlib import Path

from astropy.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # this checkout's package, before any installed copy
from astrometry_corr_gradient import caldb_files, gradient_term

QUARTERLY_PATH = (
    ROOT / "astrometry_corr_gradient" / "data" / "calalign_candidate_n0011.ecsv"
)

LOGGER = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("shipped", help="folder of the shipped CALALIGN files")
    parser.add_argument("out_dir", help="folder for the new files and manifest.ecsv")
    parser.add_argument(
        "--quarterly-from",
        default=caldb_files.QUARTERLY_FROM,
        help="where the quarterly matrices start (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    shipped = Path(args.shipped).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    if out_dir.resolve() == shipped.resolve():
        raise ValueError("OUT_DIR must not be the shipped folder")
    manifest = caldb_files.write_file_set(
        shipped,
        out_dir,
        gradient_term.COEFFICIENTS,
        gradient_term.SIGMAS,
        gradient_term.reference_table(),
        Table.read(QUARTERLY_PATH, format="ascii.ecsv"),
        args.quarterly_from,
    )
    counts = {
        kind: int((manifest["matrix"] == kind).sum())
        for kind in ("shipped", "quarterly")
    }
    LOGGER.info(
        "wrote %d files (%s to %s; %d with shipped matrices, %d quarterly) and manifest.ecsv to %s",
        len(manifest),
        manifest["start"][0],
        manifest["start"][-1],
        counts["shipped"],
        counts["quarterly"],
        out_dir,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
