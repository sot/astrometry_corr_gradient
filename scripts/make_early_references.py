"""Write the reference rows before the calibration starts (1999Q3 to 2003Q4) from telemetry alone.

The calibration's references come from its matched observations, from 2004 on.
Before that there are too few matched sources, but the gradient telemetry runs
from launch (cheta's 5-minute OOBAGRD3 and OOBAGRD6 start 1999:204), so each
quarter's reference is the median, over kadi's dwells starting in its span, of
each gradient's dwell mean (``calibration.dwell_references()``). The spans are
``calibration.reference_spans()`` with today's N0009 and N0010 CALALIGN starts
(2003Q3's starts on 2003-06-09). Kadi's dwells are
Kalman dwells, so safe-mode telemetry stays out without the safing intervals.

Writes ``astrometry_corr_gradient/data/early_references.ecsv``, which
``scripts/update_gradient_term_data.py`` puts ahead of the calibration's rows.
Needs cheta and kadi; run it from anywhere:

    python scripts/make_early_references.py
"""

import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # this checkout's package, before any installed copy
from astrometry_corr_gradient import calibration
from astrometry_corr_gradient.gradient_term import GRADIENT_MSIDS, quarter_index

TELEMETRY_START = "1999:204"  # launch day, the first OOBAGRD3 and OOBAGRD6 samples
CALIBRATION_START = f"{calibration.FIRST_YEAR}:001"
TELEMETRY_STOP = (
    f"{calibration.FIRST_YEAR}:010"  # a few days on, for dwells that run past the start
)

LOGGER = logging.getLogger(__name__)


def main() -> None:
    from cheta import fetch
    from cxotime import CxoTime
    from kadi import events

    series = {
        name: fetch.Msid(name, TELEMETRY_START, TELEMETRY_STOP, stat="5min")
        for name in GRADIENT_MSIDS
    }
    times = series["OOBAGRD3"].times
    if not np.array_equal(times, series["OOBAGRD6"].times):
        raise ValueError("OOBAGRD3 and OOBAGRD6 have different sample times")
    dwells = events.dwells.filter(TELEMETRY_START, CALIBRATION_START)
    starts = np.array([dwell.tstart for dwell in dwells])
    stops = np.array([dwell.tstop for dwell in dwells])
    spans = calibration.reference_spans(
        int(quarter_index(TELEMETRY_START)[0]),
        calibration.FIRST_YEAR * 4 - 1,
        calibration.span_epoch_starts(),
    )
    table = calibration.dwell_references(
        starts,
        stops,
        times,
        {name: series[name].vals.astype(float) for name in GRADIENT_MSIDS},
        spans=spans,
    )
    table.meta.update(
        {
            "description": "reference rows before the calibration starts: each row's median over the kadi dwells of its span"
            " of each gradient's dwell mean (cheta 5-minute values); scripts/make_early_references.py",
            "made": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "telemetry": f"cheta 5min {TELEMETRY_START} to {TELEMETRY_STOP},"
            f" last sample {CxoTime(times[-1]).date}",
            "dwells": f"kadi dwells starting {TELEMETRY_START} to {CALIBRATION_START}",
            "spans": "calendar quarters, but for the boundaries moved to today's N0009 and N0010 CALALIGN starts",
        }
    )
    table["observations"].description = "dwells behind the median"
    for name in GRADIENT_MSIDS:
        table[name].unit = "K"
    table.write(calibration.EARLY_REFERENCES_PATH, format="ascii.ecsv", overwrite=True)
    LOGGER.info(
        "wrote %d quarters (%s to %s) to %s",
        len(table),
        table["quarter"][0],
        table["quarter"][-1],
        calibration.EARLY_REFERENCES_PATH,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
