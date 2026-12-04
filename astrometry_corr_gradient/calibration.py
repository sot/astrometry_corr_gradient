"""The gradient term's calibration: from an astromon database to its coefficients and references.

Four steps, each a function:

1. ``matched_sources()``: the X-ray to catalog cross matches from the astromon
   database, each rebased onto its detector's latest CALALIGN matrix (from this
   package's copy of the matrices), with the calibration's cuts (catalogs,
   detection quality, excluded targets, nominal SIM-Z), from 2004 on.
2. ``dwell_windows()``: each observation's dwell, from kadi's maneuvers: from
   its Kalman start to the next maneuver's start. An observation with more
   than one dwell is left out.
3. ``calibration_set()``: the matched sources with one dwell, without the
   observations whose sources disagree (a bad cross match), with each
   observation's OOBAGRD3 and OOBAGRD6 averaged over its dwell, bad telemetry
   masked, and what today's CALDB adds to each offset. One row per source, in
   time order.
4. ``solve()``: the coefficients (deg per K), sigmas and reference table, with the
   functions just before it (``quarter_references()``, ``fit_coefficients()``,
   ``recent_sigma()``).

The reference table's rows cover spans: calendar quarters, except that a
quarter boundary moves to an N0009 or N0010 CALALIGN start inside a quarter
(``reference_spans()``, ``span_epoch_starts()``). The fit and the sigmas keep
calendar quarters: the offsets are rebased onto one matrix, so the shipped
epochs do not enter them.

The only input is the astromon database. The telemetry comes from cheta
(``gradient_series()``) and the safing intervals from kadi and cheta
(``bad_intervals()``), each cached on disk; ``cached_series()`` and
``read_bad_intervals()`` read those caches without touching the archive.
"""

from pathlib import Path

import numpy as np
from astropy.table import Table
from cxotime import CxoTime

from astrometry_corr_gradient.calalign import (
    current_caldb_matrices,
    current_epochs,
    latest_matrices,
)
from astrometry_corr_gradient.crossmatch import inconsistent_obsid_mask
from astrometry_corr_gradient.gradient_term import (
    AXES,
    GRADIENT_MSIDS,
    label_index,
    quarter_index,
    reference_rows,
)
from astrometry_corr_gradient.groups import linked_group_ids
from astrometry_corr_gradient.telemetry import (
    align_msid_to_windows,
    cached_msid_fetch,
    get_bad_telemetry_intervals_cached,
    group_obsid_windows,
    mask_bad_telemetry_intervals,
)

FIRST_YEAR = 2004  # the calibration starts here
MIN_OBSERVATIONS = 10  # a quarter needs this many observations to set a reference
# the sigmas use the last 5 years: the 20 complete quarters before the export
SIGMA_QUARTERS = 20
# the reference rows before FIRST_YEAR, from telemetry alone (scripts/make_early_references.py)
EARLY_REFERENCES_PATH = Path(__file__).parent / "data" / "early_references.ecsv"
SAME_OBSID_THRESHOLD = 0.75  # arcsec; see crossmatch.inconsistent_obsid_mask
# the CALALIGN versions whose starts inside a quarter move a reference boundary
# (Jean, 2026-12-02); N0008's 10-day and monthly files of 1999-2003 keep the quarters.
# Read from CALDB 4.10.0, the release N0010 came with, so that later files (N0011)
# never change which boundaries move (frozen, 2026-12-04)
SPAN_VERSIONS = ("N0009", "N0010")
SPAN_RELEASE = "4.10.0"
COLUMN_DESCRIPTIONS = {
    "obsid": "the observation",
    "date": "the observation's time (UTC)",
    "year": "the same time as a decimal year",
    "detector": "ACIS-S, ACIS-I, HRC-S or HRC-I",
    "target": "the observation's target, as astromon names it",
    "linked_group": "sources linked by a shared observation or catalog counterpart",
    "dz_rebased": "X-ray minus catalog position in dz, with the detector's latest CALALIGN matrix",
    "dy_rebased": "the same in dy",
    "OOBAGRD3": "periscope gradient RT 505 to RT 504, mean over the dwell, bad telemetry masked",
    "OOBAGRD6": "periscope gradient RT 507 to RT 506, mean over the dwell, bad telemetry masked",
    "dz_caldb_shift": "what today's CALDB adds to dz_rebased: its matrix at this time minus the latest",
    "dy_caldb_shift": "the same in dy",
}


def matched_sources(database: str | Path) -> Table:
    """Step 1: the cross matches from an astromon database, rebased, from 2004 on."""
    from astrometry_corr_gradient.crossmatch import (
        CALIBRATION_CATALOG_HIERARCHY,
        fetch_crossmatches,
    )

    matches = fetch_crossmatches(str(database), catalogs=CALIBRATION_CATALOG_HIERARCHY)
    year = np.array([int(date[:4]) for date in matches["date_obs"]])
    return matches[year >= FIRST_YEAR]


def dwell_windows(start: str, stop: str) -> dict[int, tuple[float, float]]:
    """Step 2: each observation's dwell (CXC seconds), from kadi's maneuvers; one dwell per observation."""
    from cxotime import CxoTime
    from kadi import events

    rows = list(
        events.manvrs.filter(start=start, stop=stop).values(
            "obsid", "kalman_start", "next_manvr_start"
        )
    )
    maneuvers = Table(rows)

    def seconds(value: object) -> float:
        return np.nan if value is None else CxoTime(value).secs

    maneuvers["kalman_start_secs"] = [
        seconds(value) for value in maneuvers["kalman_start"]
    ]
    maneuvers["next_manvr_start_secs"] = [
        seconds(value) for value in maneuvers["next_manvr_start"]
    ]
    return group_obsid_windows(maneuvers)


def gradient_series(
    msid: str, start: str, stop: str, cache_dir: str | Path
) -> tuple[np.ndarray, np.ndarray]:
    """An MSID's 5-minute means from cheta, cached in ``cache_dir`` (only new telemetry is fetched)."""

    def from_archive(name: str, first: str, last: str) -> tuple[np.ndarray, np.ndarray]:
        from cheta import fetch

        data = fetch.Msid(name, first, last, stat="5min")
        return data.times, data.vals

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    return cached_msid_fetch(from_archive, cache_dir)(msid, start, stop)


def cached_series(cache_dir: str | Path, msid: str) -> tuple[np.ndarray, np.ndarray]:
    """An MSID's 5-minute series from the telemetry cache only (never the archive): times (CXC seconds), values."""
    cached = np.load(Path(cache_dir) / f"{msid}_5min.npz")
    return np.asarray(cached["times"]), np.asarray(cached["vals"])


def bad_intervals(
    start: str, stop: str, cache_path: str | Path, max_age_days: float = 30.0
) -> Table:
    """The safing intervals to mask, from kadi and cheta, cached at ``cache_path`` for ``max_age_days``."""
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    return get_bad_telemetry_intervals_cached(
        start, stop, cache_path, max_age_days=max_age_days
    )


def read_bad_intervals(path: str | Path) -> Table:
    """The safing intervals to mask, as saved (read only; never refreshed)."""
    return Table.read(path, format="ascii.ecsv")


def dwell_means(
    times: np.ndarray,
    values: np.ndarray,
    windows: dict[int, tuple[float, float]],
    obsids: np.ndarray,
    bad_intervals: Table,
) -> np.ndarray:
    """Each obsid's mean of the series over its dwell, with bad-telemetry intervals masked first."""
    masked = mask_bad_telemetry_intervals(times, values, bad_intervals)
    means = align_msid_to_windows(times, masked, windows)
    return np.array([means[int(obsid)] for obsid in obsids], dtype=float)


def calibration_set(
    matches: Table,
    windows: dict[int, tuple[float, float]],
    series: dict[str, tuple[np.ndarray, np.ndarray]],
    bad_intervals: Table,
    same_obsid_threshold: float = SAME_OBSID_THRESHOLD,
) -> Table:
    """Step 3: one row per matched source, ready for ``solve()``.

    Parameters
    ----------
    matches : astropy.table.Table
        Step 1's cross matches: ``obsid``, ``time``, ``detector``, ``target``,
        ``catalog``, ``name``, ``dz_rebased``, ``dy_rebased``.
    windows : dict
        Step 2's dwells, obsid -> (start, stop) in CXC seconds.
    series : dict
        OOBAGRD3 and OOBAGRD6, each (times, values).
    bad_intervals : astropy.table.Table
        The safing intervals to mask.
    same_obsid_threshold : float
        Arcsec; an observation whose sources disagree by more is left out.

    Returns
    -------
    astropy.table.Table
        ``obsid``, ``date`` (UTC), ``year`` (decimal), ``detector``,
        ``target``, ``linked_group`` (sources linked by an observation or a
        catalog counterpart), ``dz_rebased``, ``dy_rebased`` (arcsec), each
        gradient's dwell mean (K), and ``dz_caldb_shift``, ``dy_caldb_shift``
        (what today's CALDB adds to the rebased offsets), in time order.
    """
    matched = set(np.asarray(matches["obsid"]).tolist())
    windows = {obsid: windows[obsid] for obsid in matched if obsid in windows}
    matches = matches[np.isin(matches["obsid"], list(windows))]
    disagree = inconsistent_obsid_mask(
        np.asarray(matches["obsid"]),
        np.asarray(matches["dy_rebased"]),
        np.asarray(matches["dz_rebased"]),
        threshold=same_obsid_threshold,
    )
    matches = matches[~disagree]
    matches.sort("time")
    obsids = np.asarray(matches["obsid"])
    detectors = np.asarray(matches["detector"]).astype(str)
    source_names = np.array(
        [
            f"{catalog}|{name}"
            for catalog, name in zip(matches["catalog"], matches["name"], strict=True)
        ]
    )
    table = Table(
        {
            "obsid": obsids,
            "date": np.array([date[:19] for date in matches["time"].iso]),
            "year": np.asarray(matches["time"].decimalyear, float),
            "detector": detectors,
            "target": np.char.strip(np.asarray(matches["target"]).astype(str)),
            "linked_group": linked_group_ids(obsids, source_names),
            "dz_rebased": np.asarray(matches["dz_rebased"], float),
            "dy_rebased": np.asarray(matches["dy_rebased"], float),
        }
    )
    for name in GRADIENT_MSIDS:
        times, values = series[name]
        table[name] = dwell_means(times, values, windows, obsids, bad_intervals)
        table[name].unit = "K"
    current_dy, current_dz = current_caldb_matrices(
        detectors, np.asarray(matches["time"].secs)
    )
    reference = latest_matrices()
    for axis_name, current in (("dz", current_dz), ("dy", current_dy)):
        latest = np.array([reference[detector][axis_name] for detector in detectors])
        table[f"{axis_name}_caldb_shift"] = current - latest
    for axis_name in AXES:
        table[f"{axis_name}_rebased"].unit = "arcsec"
        table[f"{axis_name}_caldb_shift"].unit = "arcsec"
    for name, description in COLUMN_DESCRIPTIONS.items():
        table[name].description = description
    table.meta["calalign_reference"] = matches.meta.get("calalign_reference", reference)
    return table


# ---- the solve's pieces: quarters, the reference table, the coefficients and the sigmas ----


def quarter_label(index: int) -> str:
    """2024Q3 for the quarter that starts on 2024-07-01."""
    return f"{index // 4}Q{index % 4 + 1}"


def quarter_start(index: int) -> str:
    """The quarter's first day, e.g. 2024-07-01."""
    return f"{index // 4}-{3 * (index % 4) + 1:02d}-01"


def quarter_bounds(index: int) -> tuple[str, str]:
    """The quarter's calendar span, ISO: its first instant and the next quarter's.

    >>> quarter_bounds(2024 * 4 + 2)
    ('2024-07-01T00:00:00', '2024-10-01T00:00:00')
    """
    return f"{quarter_start(index)}T00:00:00", f"{quarter_start(index + 1)}T00:00:00"


def span_epoch_starts(table: Table | None = None) -> list[str]:
    """The starts (ISO) of CALDB ``SPAN_RELEASE``'s ``SPAN_VERSIONS`` files, the ones that may move a reference boundary."""
    epochs = current_epochs(table, release=SPAN_RELEASE)
    return [
        str(start)
        for start, version in zip(epochs["start"], epochs["version"], strict=True)
        if version in SPAN_VERSIONS
    ]


def reference_spans(first_quarter: int, last_quarter: int, epoch_starts=()) -> Table:
    """Each reference row's span: the calendar quarters, each boundary moved to an epoch start near it.

    An epoch start inside a quarter moves the nearer of that quarter's two
    boundaries to itself (on a tie, the later one), so the days between go with
    the quarter whose CALALIGN matrix they share. A start on a boundary moves
    nothing; one whose boundary is outside these quarters is ignored.

    >>> spans = reference_spans(2003 * 4 + 1, 2003 * 4 + 2, ["2003-06-09T00:00:00"])
    >>> [str(start) for start in spans["start"]]
    ['2003-04-01T00:00:00', '2003-06-09T00:00:00']

    Raises
    ------
    ValueError
        If two epoch starts would move the same boundary.
    """
    indexes = range(first_quarter, last_quarter + 1)
    boundaries = [quarter_bounds(index)[0] for index in indexes]
    boundaries.append(quarter_bounds(last_quarter)[1])
    moved: dict[int, str] = {}
    for epoch_start in epoch_starts:
        start = CxoTime(str(epoch_start)).isot[:19]
        seconds = CxoTime(start).secs
        index = int(quarter_index(start)[0])
        opening, closing = (CxoTime(bound).secs for bound in quarter_bounds(index))
        if seconds == opening:
            continue
        nearer = index if seconds - opening < closing - seconds else index + 1
        position = nearer - first_quarter
        if not 0 <= position < len(boundaries):
            continue
        if position in moved:
            raise ValueError(
                f"{moved[position]} and {start} would both move the boundary at"
                f" {boundaries[position]}"
            )
        moved[position] = start
    for position, start in moved.items():
        boundaries[position] = start
    return Table(
        {
            "quarter": [quarter_label(index) for index in indexes],
            "start": boundaries[:-1],
            "stop": boundaries[1:],
        }
    )


def span_quarter_index(times, spans: Table | None) -> np.ndarray:
    """Each time's reference quarter: the quarter of the span that holds it, else its calendar quarter."""
    quarters = quarter_index(times)
    if spans is None or len(spans) == 0:
        return quarters
    rows = reference_rows(times, spans)
    inside = rows >= 0
    quarters[inside] = [
        label_index(str(label)) for label in np.asarray(spans["quarter"])[rows[inside]]
    ]
    return quarters


def span_bounds(spans: Table | None, index: int) -> tuple[str, str]:
    """A quarter's span from ``spans`` if it has the quarter, else its calendar span."""
    if spans is not None:
        labels = list(np.asarray(spans["quarter"]).astype(str))
        label = quarter_label(index)
        if label in labels:
            row = spans[labels.index(label)]
            return str(row["start"]), str(row["stop"])
    return quarter_bounds(index)


def quarter_references(
    quarters: np.ndarray,
    gradients: dict,
    last_complete_quarter: int,
    *,
    lagging_from: int | None,
    min_observations: int = MIN_OBSERVATIONS,
    spans: Table | None = None,
) -> Table:
    """Make the reference table: one row per quarter Q, the OOBAGRD3 and OOBAGRD6 that observations in Q use.

    History, before ``lagging_from``, uses each quarter's own medians. From
    ``lagging_from`` (the release) on, a quarter uses the previous quarter's
    medians, and they never change. The quarter still filling always uses the
    previous one, having no medians of its own yet. Make the CALALIGN values
    the same way: the CALALIGN median and the reference come from the same
    quarter. Run it when a quarter ends, to add the next row.

    Parameters
    ----------
    quarters : numpy.ndarray
        Each observation's quarter, ``span_quarter_index()`` of its time (its
        calendar quarter without spans); one value per observation, not per source.
    gradients : dict
        OOBAGRD3 and OOBAGRD6 per observation (K).
    last_complete_quarter : int
        The latest quarter that has ended; later observations set no reference.
    lagging_from : int or None
        The first quarter that lags (the release); None: none does, apart from
        the quarter still filling.
    min_observations : int
        A quarter needs this many observations with both gradients; with fewer,
        the latest earlier quarter that has enough is used.
    spans : astropy.table.Table, optional
        ``reference_spans()``: each row's start and stop come from here;
        calendar quarters without it, or for a quarter it lacks.

    Returns
    -------
    astropy.table.Table
        From the first quarter that has a reference through the quarter after
        ``last_complete_quarter`` (the one now filling): its label, its span's
        start and stop, the quarter the reference comes from, the number of
        observations behind it, and each gradient's median over them.

    Raises
    ------
    ValueError
        If no complete quarter has enough observations.
    """
    columns = {name: np.asarray(gradients[name], float) for name in GRADIENT_MSIDS}
    usable = np.all([np.isfinite(column) for column in columns.values()], axis=0)
    medians, counts = {}, {}
    for index in np.unique(quarters[usable]):
        rows = usable & (quarters == index)
        if index <= last_complete_quarter and rows.sum() >= min_observations:
            medians[int(index)] = {
                name: float(np.median(column[rows])) for name, column in columns.items()
            }
            counts[int(index)] = int(rows.sum())
    if not medians:
        raise ValueError(
            f"no complete quarter has {min_observations} observations with both gradients"
        )
    sources = np.array(sorted(medians))
    table_rows = []
    for index in range(int(sources[0]), last_complete_quarter + 2):
        own = lagging_from is None or index < lagging_from
        candidates = sources[sources <= index] if own else sources[sources < index]
        if candidates.size == 0:
            continue  # a lagging first quarter has nothing before it
        source = int(candidates.max())
        start, stop = span_bounds(spans, index)
        table_rows.append(
            {
                "quarter": quarter_label(index),
                "start": start,
                "stop": stop,
                "from_quarter": quarter_label(source),
                "observations": counts[source],
            }
            | medians[source]
        )
    return Table(rows=table_rows)


def dwell_references(
    dwell_starts: np.ndarray,
    dwell_stops: np.ndarray,
    times: np.ndarray,
    gradients: dict,
    min_dwells: int = MIN_OBSERVATIONS,
    spans: Table | None = None,
) -> Table:
    """Reference rows from telemetry alone: each quarter's median, over its dwells, of each gradient's dwell mean.

    For the quarters before the calibration starts (1999Q3 to 2003Q4), which have
    gradient telemetry but too few matched sources. A dwell belongs to the
    span it starts in (``spans``; calendar quarters without them); its mean is
    the average of the samples from its start to its stop, and a dwell with no
    samples is left out. Kadi's dwells are
    Kalman dwells, so safe-mode telemetry stays out without the safing
    intervals. Each row uses its own quarter, as history does.

    Parameters
    ----------
    dwell_starts, dwell_stops : numpy.ndarray
        Each dwell's start and stop, CXC seconds.
    times : numpy.ndarray
        The telemetry's times, CXC seconds, increasing.
    gradients : dict
        OOBAGRD3 and OOBAGRD6 at ``times`` (K).
    min_dwells : int
        A quarter needs this many dwells with samples; with fewer it gets no row.
    spans : astropy.table.Table, optional
        ``reference_spans()``; calendar quarters without them.

    Returns
    -------
    astropy.table.Table
        One row per quarter with enough dwells, in ``quarter_references()``'s
        columns; ``observations`` counts the dwells.
    """
    times = np.asarray(times, float)
    first = np.searchsorted(times, np.asarray(dwell_starts, float), side="left")
    last = np.searchsorted(times, np.asarray(dwell_stops, float), side="left")
    has_samples = last > first
    means = {}
    for name in GRADIENT_MSIDS:
        cumulative = np.concatenate(
            [[0.0], np.cumsum(np.asarray(gradients[name], float))]
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            means[name] = (cumulative[last] - cumulative[first]) / (last - first)
    quarters = span_quarter_index(CxoTime(np.asarray(dwell_starts, float)), spans)
    table_rows = []
    for index in np.unique(quarters[has_samples]):
        rows = has_samples & (quarters == index)
        if rows.sum() < min_dwells:
            continue
        start, stop = span_bounds(spans, int(index))
        table_rows.append(
            {
                "quarter": quarter_label(int(index)),
                "start": start,
                "stop": stop,
                "from_quarter": quarter_label(int(index)),
                "observations": int(rows.sum()),
            }
            | {name: float(np.median(means[name][rows])) for name in GRADIENT_MSIDS}
        )
    names = [
        "quarter",
        "start",
        "stop",
        "from_quarter",
        "observations",
        *GRADIENT_MSIDS,
    ]
    if not table_rows:
        return Table(names=names, dtype=[str, str, str, str, int, float, float])
    return Table(rows=table_rows, names=names)


def fit_coefficients(
    quarters: np.ndarray, offset: np.ndarray, gradients: dict
) -> dict[str, float]:
    """One axis's coefficients, in the offset's units per K, fit within calendar quarters. Not part of processing.

    One row per matched source. Each quarter's mean is taken out of the offset
    and of both gradients, then one least-squares fit with no intercept, so the
    coefficients follow how the offset moves with the gradients inside a
    quarter, not their slow drift over the years.
    """
    columns = [np.asarray(gradients[name], float) for name in GRADIENT_MSIDS]
    usable = np.isfinite(offset) & np.all(
        [np.isfinite(column) for column in columns], axis=0
    )
    _, group = np.unique(quarters[usable], return_inverse=True)
    counts = np.bincount(group)

    def within_quarter(values: np.ndarray) -> np.ndarray:
        return (
            values[usable]
            - (np.bincount(group, weights=values[usable]) / counts)[group]
        )

    design = np.column_stack([within_quarter(column) for column in columns])
    fitted = np.linalg.lstsq(
        design, within_quarter(np.asarray(offset, float)), rcond=None
    )[0]
    return dict(zip(GRADIENT_MSIDS, (float(k) for k in fitted), strict=True))


def recent_sigma(
    quarters: np.ndarray,
    values: np.ndarray,
    last_complete_quarter: int,
    quarter_count: int = SIGMA_QUARTERS,
) -> float:
    """A gradient's standard deviation (K) over the last ``quarter_count`` complete quarters: its sigma.

    The sigma of the normalized form, term = k x (gradient - reference) / sigma
    with k = c x sigma; it scales k and leaves the term unchanged. The values'
    mean over those quarters is taken out (one degree of freedom); NaN values,
    older quarters and the quarter still filling are left out. One row per
    matched source, as for the coefficients.

    >>> recent_sigma(np.array([0, 1, 1, 2]), np.array([9.0, 1.0, 3.0, 5.0]), 2, quarter_count=2)
    2.0
    """
    quarters = np.asarray(quarters)
    values = np.asarray(values, float)
    window = (quarters > last_complete_quarter - quarter_count) & (
        quarters <= last_complete_quarter
    )
    usable = values[window & np.isfinite(values)]
    if usable.size < 2:
        raise ValueError(
            f"too few values for a sigma over the last {quarter_count} quarters"
        )
    return float(np.std(usable, ddof=1))


def solve(
    calibration: Table,
    last_complete_quarter: int,
    lagging_from: int | None,
    epoch_starts=None,
) -> tuple[dict, dict, Table]:
    """Step 4: the coefficients (deg per K), sigmas (K) and reference table, unrounded.

    The coefficients are fit on the offsets in arcsec, then given in deg per K,
    as aca_corr_fid applies them to the fid angles (as CALALIGN's PERIFIDCORR
    coefficients). The coefficients use every source with both gradients, the
    sigmas those of the last ``SIGMA_QUARTERS`` complete quarters (5 years), and the
    references one value per observation (its sources share its gradients).
    ``last_complete_quarter`` and ``lagging_from`` are as for
    ``quarter_references()``. The references are over ``reference_spans()``
    with ``epoch_starts`` (today's N0009 and N0010 starts by default; empty
    for calendar quarters); the fit and the sigmas over calendar quarters.
    """
    quarters = quarter_index(np.asarray(calibration["date"]).astype(str))
    gradients = {name: np.asarray(calibration[name], float) for name in GRADIENT_MSIDS}
    coefficients = {
        axis_name: {
            name: arcsec_per_kelvin / 3600
            for name, arcsec_per_kelvin in fit_coefficients(
                quarters,
                np.asarray(calibration[f"{axis_name}_rebased"], float),
                gradients,
            ).items()
        }
        for axis_name in AXES
    }
    both = np.all([np.isfinite(column) for column in gradients.values()], axis=0)
    sigmas = {
        name: recent_sigma(quarters[both], column[both], last_complete_quarter)
        for name, column in gradients.items()
    }
    spans = reference_spans(
        int(quarters.min()),
        max(int(quarters.max()), last_complete_quarter + 1),
        span_epoch_starts() if epoch_starts is None else epoch_starts,
    )
    span_quarters = span_quarter_index(
        np.asarray(calibration["date"]).astype(str), spans
    )
    _, first_rows = np.unique(np.asarray(calibration["obsid"]), return_index=True)
    references = quarter_references(
        span_quarters[first_rows],
        {name: column[first_rows] for name, column in gradients.items()},
        last_complete_quarter=last_complete_quarter,
        lagging_from=lagging_from,
        spans=spans,
    )
    return coefficients, sigmas, references
