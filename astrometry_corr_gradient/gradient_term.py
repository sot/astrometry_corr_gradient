"""An absolute astrometry correction using the periscope gradients: what processing needs.

This correction is applied as a shift of the fid centroids, in aca_corr_fid.
Its size is the gradient term, which corrects each observation's dz and dy
for the periscope gradients OOBAGRD3 and OOBAGRD6. Its numbers reach the
pipeline through the CALDB, as new columns in CALALIGN's PERIFIDCORR
(``caldb_files``): one CALALIGN file per reference span, with new quarterly
matrices from 2021-07-02 on. This file is the reference implementation and
the source of those numbers.

What to implement, for each observation, on each axis (dz and dy)::

    term = c3 * (OOBAGRD3 - ref3) + c6 * (OOBAGRD6 - ref6)

- OOBAGRD3, OOBAGRD6: the observation's mean of each gradient, in K. In the
  aspect pipeline, the means aca_corr_fid already computes (below). The
  calibration averaged cheta's 5-minute means over the dwell (from the end of
  its maneuver to the start of the next), with telemetry in safing intervals
  masked.
- c3, c6: ``COEFFICIENTS``, deg per K, as the periscope correction's
  coefficients in CALALIGN's PERIFIDCORR. One pair per axis for the whole
  mission.
- ref3, ref6: the row of ``reference_table()`` whose span, from ``start`` to
  ``stop`` (UTC), holds the observation's start time (DATE-OBS): each
  gradient's median over that span's observations. A span is a calendar
  quarter, except where one of today's CALDB's N0009 or N0010 CALALIGN files
  starts inside a quarter: the quarter boundary nearer that start moves to
  it, so the days between take the references of the quarter whose matrix
  they share (2003-06-09, 2006-12-10, 2012-09-13, 2013-01-19 and each July 2
  from 2013 to 2021). With fixed coefficients, c3 * OOBAGRD3 + c6 * OOBAGRD6
  drifts over the mission as the gradients drift (about 3" in dy and 2" in dz
  since 2004). Subtracting the span's references removes that drift: the
  correction's median over a span is close to zero, and each span's median
  offset stays where CALALIGN puts it. In the pipeline there is no date to
  look up: the CALALIGN file the CALDB picks at the aspect interval's start
  carries its span's row (REF_OOBAGRD3, REF_OOBAGRD6).
- The term is in degrees: the expected X-ray minus catalog offset (times 3600
  for arcsec). The corrected offset is the observed one minus the term.
- No term if a gradient is missing or no row's span holds the time (in the
  pipeline: or the CALALIGN file has no gradient columns): the term is 0 and
  the observation is flagged.
- Check an implementation against ``vector_table()``, the test vectors.

Applying it: shift the fid centroids. In ``aca_corr_fid`` (ds15
``tool_functions.c``, ``apply_centroid_correction()``), after the thermal and
periscope corrections, subtract the term from every row of every good fid
slot; both are in degrees::

    ang_y_sm -= term_dy
    ang_z_sm -= term_dz

- dy goes with ang_y_sm and dz with ang_z_sm, with the same sign.
  ``fid_centroid_shift()`` gives the two numbers.
- The gradients are ``meanGradient3`` and ``meanGradient6``, which
  aca_corr_fid already computes for the periscope correction: the mean of the
  OBC engineering samples over the fid centroids' time range, bad samples
  interpolated. Without them (no usable OBC data, or the periscope correction
  turned off) there is no term.
- With the periscope correction, each good fid centroid becomes::

      ang_y_sm -= peri_y_grd3 * (G3(t) - mean G3) + peri_y_grd6 * (G6(t) - mean G6)
                  + term_dy

  and likewise ang_z_sm with the z coefficients and term_dz. The periscope
  correction removes how the gradients change during the observation; the
  term removes how far their mean is from its span's reference.
- Tested on 2026-11-25 with obsid 23059 (ACIS-S, 2020-10-27; term dy
  +0.593", dz +0.436"): the new aspect solution moves X-ray events by 0.997
  times minus the term on both axes, and the median offset of the three
  catalog-matched sources goes from 0.61" to 0.14". ``scripts/shift_fids.py``
  and ``scripts/compare_asol.py`` repeat the test on another observation.

The same term, normalized::

    term = k3 * (OOBAGRD3 - ref3) / s3 + k6 * (OOBAGRD6 - ref6) / s6

- s3, s6: ``SIGMAS``, each gradient's standard deviation over the last 5
  years (20 complete calendar quarters of matched sources), in K.
- k3, k6: ``coefficients_per_sigma()``, c x s: the degrees for a one-sigma
  move, so the two gradients compare directly. The sigmas cancel, so they
  change k but never the term; k and s go together.
- PERIFIDCORR stores this form: GRAD_Y_OOBAGRD3 and the rest are k, SIG_* are
  s and REF_* are ref3 and ref6 (``caldb_files.perifidcorr_row()``).

Still open:

- The averaging window: aca_corr_fid's fid time range, the dwell (as in the
  calibration), or the observation's GTI span. On 23059 the fid-range and
  dwell means give terms within 0.0005".
- The reference table starts at 1999Q3, the first quarter with gradient
  telemetry (cheta's OOBAGRD3 and OOBAGRD6 start at launch, 1999:204). Rows
  before 2004 (basis ``dwells``) come from telemetry alone: the median over
  every kadi dwell's mean, since the calibration's matched sources start in
  2004. They are not yet checked against X-ray positions: astromon has
  1,078 matched sources in 2000-2003 for that check, and no observations
  before 2000-01-31, so 1999 cannot be checked.

Units are K, as the OBC files label the gradients. Each gradient is a
temperature difference between two periscope thermistors (OOBAGRD3: RT 505 to
RT 504; OOBAGRD6: RT 507 to RT 506), so these K are delta K: degC gives the
same numbers; divide a degF difference by 1.8.

Needs only numpy and astropy. The numbers at the end of this file are written
by ``scripts/update_gradient_term_data.py``; don't edit them by hand.

Examples
--------
The first test vector:

>>> first = vector_table()[0]
>>> term = gradient_term(first["date"], {name: first[name] for name in GRADIENT_MSIDS})
>>> bool(abs(term["dz"][0] - first["dz"]) < 1e-9 and abs(term["dy"][0] - first["dy"]) < 1e-9)
True
"""

import numpy as np
from astropy.table import Table
from astropy.time import Time

AXES = ("dz", "dy")
GRADIENT_MSIDS = ("OOBAGRD3", "OOBAGRD6")


def quarter_index(times) -> np.ndarray:
    """Each time's calendar quarter (UTC) as one integer: year * 4 + quarter - 1.

    Times can be ISO strings, Chandra's year:day-of-year strings, or an astropy Time.

    >>> quarter_index(["2024-07-01 00:00:00", "2024-09-30 23:59:59"])
    array([8098, 8098])
    >>> quarter_index("2024:274:23:59:59")  # 2024-09-30
    array([8098])
    """
    if not isinstance(times, Time):
        times = Time(np.atleast_1d(np.asarray(times, dtype=str)), scale="utc")
    # The calendar comes from ISO stamps rounded to the millisecond: a quarter's first
    # instant that has been through CXC seconds can come back a few nanoseconds early
    # (2002-07-01 00:00:00 as 2002-06-30 23:59:59.999999985), in the quarter before.
    stamps = np.atleast_1d(Time(times, precision=3, copy=True).utc.isot)
    year_months = np.char.replace(stamps.astype("U7"), "-", "").astype(int)
    return (year_months // 100) * 4 + (year_months % 100 - 1) // 3


def label_index(label: str) -> int:
    """The quarter index of a label such as 2024Q3."""
    return int(label[:4]) * 4 + int(label[5]) - 1


def reference_table() -> Table:
    """The reference table: observations from a row's ``start`` to its ``stop`` (UTC) use its OOBAGRD3 and OOBAGRD6 (K).

    One row per calendar quarter, named for it; its span is the quarter, except
    next to an N0009 or N0010 CALALIGN start inside a quarter (see the module
    notes). ``basis`` says how a row was made: ``matched``, over the span's
    observations with matched sources (the calibration, from 2004); ``dwells``,
    over every kadi dwell, from telemetry alone (before 2004).
    """
    table = Table.read(REFERENCE_CSV, format="ascii.csv")
    for name in GRADIENT_MSIDS:
        table[name].unit = "K"
    return table


def reference_rows(times, references: Table | None = None) -> np.ndarray:
    """Each time's row of the reference table: the one whose span holds it (start <= time < stop); -1 if none.

    Times can be ISO strings, Chandra's year:day-of-year strings, or an astropy
    Time. ``references`` needs ``start`` and ``stop`` columns (ISO, UTC), spans
    in time order; the embedded table by default.

    >>> references = reference_table()
    >>> str(references["quarter"][reference_rows("2020-07-01T06:00:00", references)[0]])
    '2020Q2'
    """
    references = reference_table() if references is None else references
    if not isinstance(times, Time):
        times = Time(np.atleast_1d(np.asarray(times, dtype=str)), scale="utc")
    seconds = np.atleast_1d(times.cxcsec)
    starts = Time(np.asarray(references["start"]).astype(str), scale="utc").cxcsec
    stops = Time(np.asarray(references["stop"]).astype(str), scale="utc").cxcsec
    if np.any(np.diff(starts) <= 0):
        raise ValueError("the reference table's spans are not in time order")
    rows = np.searchsorted(starts, seconds, side="right") - 1
    inside = (rows >= 0) & (seconds < stops[np.clip(rows, 0, None)])
    return np.where(inside, rows, -1)


def vector_table() -> Table:
    """The test vectors: observations, their gradients (K), and the dz and dy terms they get (deg)."""
    table = Table.read(TEST_VECTOR_CSV, format="ascii.csv")
    for name in GRADIENT_MSIDS:
        table[name].unit = "K"
    for axis_name in AXES:
        table[axis_name].unit = "deg"
    return table


def gradient_term(
    times,
    gradients: dict,
    references: Table | None = None,
    coefficients: dict | None = None,
) -> dict[str, np.ndarray]:
    """The gradient term for each observation (deg), and why it is zero where it is.

    Parameters
    ----------
    times
        Each observation's time: ISO, Chandra's year:day-of-year, or an astropy Time.
    gradients : dict
        OOBAGRD3 and OOBAGRD6 per observation (K); both are required. NaN where
        the telemetry is missing.
    references : astropy.table.Table, optional
        The reference table; the embedded one (``reference_table()``) by default.
    coefficients : dict, optional
        Deg per K by axis and gradient; ``COEFFICIENTS`` by default.

    Returns
    -------
    dict
        ``dz`` and ``dy`` in degrees (subtract them from the X-ray position), and two flags:
        ``no_telemetry`` (a gradient is not finite) and ``no_reference`` (no
        row's span holds the observation's time). Flagged observations get 0.

    Raises
    ------
    KeyError
        If OOBAGRD3 or OOBAGRD6 is not given.
    """
    missing = [name for name in GRADIENT_MSIDS if name not in gradients]
    if missing:
        raise KeyError(f"gradients missing for {missing}")
    references = reference_table() if references is None else references
    coefficients = COEFFICIENTS if coefficients is None else coefficients
    rows = reference_rows(times, references)
    columns = {
        name: np.broadcast_to(np.asarray(gradients[name], float), rows.shape)
        for name in GRADIENT_MSIDS
    }
    no_reference = rows < 0
    no_telemetry = ~np.all(
        [np.isfinite(columns[name]) for name in GRADIENT_MSIDS], axis=0
    )
    usable = ~no_reference & ~no_telemetry
    term = {}
    for axis_name in AXES:
        total = np.zeros(len(rows))
        for name in GRADIENT_MSIDS:
            reference = np.asarray(references[name], float)[np.where(usable, rows, 0)]
            total += np.where(
                usable, coefficients[axis_name][name] * (columns[name] - reference), 0.0
            )
        term[axis_name] = total
    return term | {
        "no_telemetry": no_telemetry,
        "no_reference": no_reference & ~no_telemetry,
    }


def fid_centroid_shift(
    times,
    gradients: dict,
    references: Table | None = None,
    coefficients: dict | None = None,
) -> dict[str, np.ndarray]:
    """What to subtract from each good fid centroid, in degrees: the dy term from ang_y_sm, dz from ang_z_sm.

    Takes the same arguments as ``gradient_term()``. Returns ``ang_y_sm`` and
    ``ang_z_sm`` (deg; the term itself, already in degrees) and the term's
    ``no_telemetry`` and ``no_reference`` flags; flagged observations get 0.

    >>> gradients = {"OOBAGRD3": -0.139041, "OOBAGRD6": 0.083546}  # obsid 23059
    >>> shift = fid_centroid_shift("2020-10-27T18:19:13", gradients)
    >>> term = gradient_term("2020-10-27T18:19:13", gradients)
    >>> bool(np.allclose(shift["ang_y_sm"], term["dy"]))
    True
    """
    term = gradient_term(times, gradients, references, coefficients)
    return {
        "ang_y_sm": term["dy"],
        "ang_z_sm": term["dz"],
        "no_telemetry": term["no_telemetry"],
        "no_reference": term["no_reference"],
    }


def shift_fid_centroids(
    slots,
    ang_y_sm,
    ang_z_sm,
    good_fid_slots,
    shift_y_deg: float,
    shift_z_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fid centroids with the gradient term applied: every row of a good fid slot, minus the shift (deg).

    ``slots``, ``ang_y_sm`` and ``ang_z_sm`` are ACACENT columns, one value per
    row; ``good_fid_slots`` are the FIDPROPS slots whose id_status starts with
    GOOD; the shifts come from ``fid_centroid_shift()``. Returns new arrays of
    the same type; other rows are unchanged.
    """
    rows = np.isin(np.asarray(slots), np.asarray(good_fid_slots))
    shifted = []
    for column, shift in ((ang_y_sm, shift_y_deg), (ang_z_sm, shift_z_deg)):
        values = np.array(column)  # a copy, in the column's own type
        values[rows] = values[rows] - np.asarray(shift, values.dtype)
        shifted.append(values)
    return shifted[0], shifted[1]


def coefficients_per_sigma(
    coefficients: dict | None = None, sigmas: dict | None = None
) -> dict[str, dict[str, float]]:
    """The coefficients in deg per sigma (k = c x s): the term for a one-sigma swing of each gradient.

    ``COEFFICIENTS`` and ``SIGMAS`` by default.
    """
    coefficients = COEFFICIENTS if coefficients is None else coefficients
    sigmas = SIGMAS if sigmas is None else sigmas
    return {
        axis_name: {name: by_gradient[name] * sigmas[name] for name in GRADIENT_MSIDS}
        for axis_name, by_gradient in coefficients.items()
    }


# ---- the data: written by scripts/update_gradient_term_data.py, not by hand ----
# from gradient_term_calibration_set.ecsv, made 2026-12-02 21:04 UTC, astromon database astromon_gaussian_redo_20261122_2132.h5

COEFFICIENTS = {  # deg per K of each gradient, as CALALIGN's PERIFIDCORR
    "dz": {"OOBAGRD3": 1.3201e-04, "OOBAGRD6": -3.7726e-03},
    "dy": {"OOBAGRD3": 4.3303e-04, "OOBAGRD6": -3.2034e-03},
}

SIGMAS = {  # K: each gradient's standard deviation over the last 5 years (20 complete quarters)
    "OOBAGRD3": 0.17439,
    "OOBAGRD6": 0.014,
}

# observations from start to stop (UTC) use the row: each gradient's median (K) over from_quarter's
# span's observations: its own for history, the previous quarter's from the release on. Spans are
# calendar quarters, but for the boundaries moved to N0009 and N0010 CALALIGN starts.
# basis: matched, over observations with matched sources (the calibration, from 2004); dwells,
# over every kadi dwell, from telemetry alone (before the calibration starts)
REFERENCE_CSV = """\
quarter,start,stop,from_quarter,observations,OOBAGRD3,OOBAGRD6,basis
1999Q3,1999-07-01T00:00:00,1999-10-01T00:00:00,1999Q3,305,1.03949,0.03165,dwells
1999Q4,1999-10-01T00:00:00,2000-01-01T00:00:00,1999Q4,470,1.00873,0.03165,dwells
2000Q1,2000-01-01T00:00:00,2000-04-01T00:00:00,2000Q1,405,0.97532,0.03165,dwells
2000Q2,2000-04-01T00:00:00,2000-07-01T00:00:00,2000Q2,358,0.97764,0.03165,dwells
2000Q3,2000-07-01T00:00:00,2000-10-01T00:00:00,2000Q3,376,0.97513,0.03165,dwells
2000Q4,2000-10-01T00:00:00,2001-01-01T00:00:00,2000Q4,379,0.95885,0.03362,dwells
2001Q1,2001-01-01T00:00:00,2001-04-01T00:00:00,2001Q1,339,0.95159,0.03478,dwells
2001Q2,2001-04-01T00:00:00,2001-07-01T00:00:00,2001Q2,327,0.95638,0.03475,dwells
2001Q3,2001-07-01T00:00:00,2001-10-01T00:00:00,2001Q3,376,0.95740,0.03478,dwells
2001Q4,2001-10-01T00:00:00,2002-01-01T00:00:00,2001Q4,286,0.93527,0.03478,dwells
2002Q1,2002-01-01T00:00:00,2002-04-01T00:00:00,2002Q1,363,0.93482,0.03478,dwells
2002Q2,2002-04-01T00:00:00,2002-07-01T00:00:00,2002Q2,323,0.94663,0.03478,dwells
2002Q3,2002-07-01T00:00:00,2002-10-01T00:00:00,2002Q3,365,0.93997,0.03478,dwells
2002Q4,2002-10-01T00:00:00,2003-01-01T00:00:00,2002Q4,336,0.92502,0.03478,dwells
2003Q1,2003-01-01T00:00:00,2003-04-01T00:00:00,2003Q1,436,0.92773,0.03478,dwells
2003Q2,2003-04-01T00:00:00,2003-06-09T00:00:00,2003Q2,287,0.92985,0.03478,dwells
2003Q3,2003-06-09T00:00:00,2003-10-01T00:00:00,2003Q3,443,0.86700,0.04103,dwells
2003Q4,2003-10-01T00:00:00,2004-01-01T00:00:00,2003Q4,317,0.84418,0.04103,dwells
2004Q1,2004-01-01T00:00:00,2004-04-01T00:00:00,2004Q1,52,0.85056,0.04103,matched
2004Q2,2004-04-01T00:00:00,2004-07-01T00:00:00,2004Q2,39,0.85104,0.04103,matched
2004Q3,2004-07-01T00:00:00,2004-10-01T00:00:00,2004Q3,34,0.83864,0.04103,matched
2004Q4,2004-10-01T00:00:00,2005-01-01T00:00:00,2004Q4,54,0.82879,0.04103,matched
2005Q1,2005-01-01T00:00:00,2005-04-01T00:00:00,2005Q1,60,0.83839,0.04107,matched
2005Q2,2005-04-01T00:00:00,2005-07-01T00:00:00,2005Q2,58,0.83208,0.04236,matched
2005Q3,2005-07-01T00:00:00,2005-10-01T00:00:00,2005Q3,36,0.81990,0.04219,matched
2005Q4,2005-10-01T00:00:00,2006-01-01T00:00:00,2005Q4,61,0.81237,0.04169,matched
2006Q1,2006-01-01T00:00:00,2006-04-01T00:00:00,2006Q1,65,0.77691,0.04416,matched
2006Q2,2006-04-01T00:00:00,2006-07-01T00:00:00,2006Q2,59,0.78264,0.04416,matched
2006Q3,2006-07-01T00:00:00,2006-10-01T00:00:00,2006Q3,46,0.77511,0.04416,matched
2006Q4,2006-10-01T00:00:00,2006-12-10T00:00:00,2006Q4,28,0.75456,0.04416,matched
2007Q1,2006-12-10T00:00:00,2007-04-01T00:00:00,2007Q1,71,0.67968,0.05355,matched
2007Q2,2007-04-01T00:00:00,2007-07-01T00:00:00,2007Q2,54,0.68311,0.05355,matched
2007Q3,2007-07-01T00:00:00,2007-10-01T00:00:00,2007Q3,54,0.67950,0.05355,matched
2007Q4,2007-10-01T00:00:00,2008-01-01T00:00:00,2007Q4,73,0.67174,0.05355,matched
2008Q1,2008-01-01T00:00:00,2008-04-01T00:00:00,2008Q1,101,0.67236,0.05355,matched
2008Q2,2008-04-01T00:00:00,2008-07-01T00:00:00,2008Q2,72,0.67892,0.05355,matched
2008Q3,2008-07-01T00:00:00,2008-10-01T00:00:00,2008Q3,48,0.65850,0.05385,matched
2008Q4,2008-10-01T00:00:00,2009-01-01T00:00:00,2008Q4,65,0.65136,0.05415,matched
2009Q1,2009-01-01T00:00:00,2009-04-01T00:00:00,2009Q1,77,0.62974,0.05667,matched
2009Q2,2009-04-01T00:00:00,2009-07-01T00:00:00,2009Q2,44,0.61008,0.05667,matched
2009Q3,2009-07-01T00:00:00,2009-10-01T00:00:00,2009Q3,45,0.60383,0.05667,matched
2009Q4,2009-10-01T00:00:00,2010-01-01T00:00:00,2009Q4,69,0.60569,0.05667,matched
2010Q1,2010-01-01T00:00:00,2010-04-01T00:00:00,2010Q1,84,0.57560,0.05926,matched
2010Q2,2010-04-01T00:00:00,2010-07-01T00:00:00,2010Q2,61,0.56648,0.05980,matched
2010Q3,2010-07-01T00:00:00,2010-10-01T00:00:00,2010Q3,75,0.53294,0.05982,matched
2010Q4,2010-10-01T00:00:00,2011-01-01T00:00:00,2010Q4,66,0.49463,0.06217,matched
2011Q1,2011-01-01T00:00:00,2011-04-01T00:00:00,2011Q1,79,0.47395,0.06293,matched
2011Q2,2011-04-01T00:00:00,2011-07-01T00:00:00,2011Q2,50,0.50084,0.06293,matched
2011Q3,2011-07-01T00:00:00,2011-10-01T00:00:00,2011Q3,58,0.49724,0.06293,matched
2011Q4,2011-10-01T00:00:00,2012-01-01T00:00:00,2011Q4,62,0.44689,0.06415,matched
2012Q1,2012-01-01T00:00:00,2012-04-01T00:00:00,2012Q1,56,0.36382,0.06606,matched
2012Q2,2012-04-01T00:00:00,2012-07-01T00:00:00,2012Q2,47,0.42086,0.06576,matched
2012Q3,2012-07-01T00:00:00,2012-09-13T00:00:00,2012Q3,36,0.35585,0.06606,matched
2012Q4,2012-09-13T00:00:00,2013-01-19T00:00:00,2012Q4,130,0.24952,0.06918,matched
2013Q1,2013-01-19T00:00:00,2013-04-01T00:00:00,2013Q1,50,0.16022,0.07213,matched
2013Q2,2013-04-01T00:00:00,2013-07-02T12:00:00,2013Q2,62,0.20171,0.07082,matched
2013Q3,2013-07-02T12:00:00,2013-10-01T00:00:00,2013Q3,59,0.10244,0.07231,matched
2013Q4,2013-10-01T00:00:00,2014-01-01T00:00:00,2013Q4,59,0.09111,0.07232,matched
2014Q1,2014-01-01T00:00:00,2014-04-01T00:00:00,2014Q1,49,0.05123,0.07365,matched
2014Q2,2014-04-01T00:00:00,2014-07-02T12:00:00,2014Q2,49,0.05881,0.07414,matched
2014Q3,2014-07-02T12:00:00,2014-10-01T00:00:00,2014Q3,57,-0.02140,0.07734,matched
2014Q4,2014-10-01T00:00:00,2015-01-01T00:00:00,2014Q4,51,0.03313,0.07324,matched
2015Q1,2015-01-01T00:00:00,2015-04-01T00:00:00,2015Q1,66,-0.01201,0.07544,matched
2015Q2,2015-04-01T00:00:00,2015-07-02T11:59:59,2015Q2,50,0.05197,0.07462,matched
2015Q3,2015-07-02T11:59:59,2015-10-01T00:00:00,2015Q3,60,0.02382,0.07542,matched
2015Q4,2015-10-01T00:00:00,2016-01-01T00:00:00,2015Q4,80,-0.04047,0.07636,matched
2016Q1,2016-01-01T00:00:00,2016-04-01T00:00:00,2016Q1,105,-0.12004,0.07856,matched
2016Q2,2016-04-01T00:00:00,2016-07-02T00:00:00,2016Q2,67,-0.08712,0.07856,matched
2016Q3,2016-07-02T00:00:00,2016-10-01T00:00:00,2016Q3,70,-0.15563,0.07856,matched
2016Q4,2016-10-01T00:00:00,2017-01-01T00:00:00,2016Q4,77,-0.21702,0.08009,matched
2017Q1,2017-01-01T00:00:00,2017-04-01T00:00:00,2017Q1,96,-0.27589,0.08455,matched
2017Q2,2017-04-01T00:00:00,2017-07-02T12:00:00,2017Q2,82,-0.24248,0.08169,matched
2017Q3,2017-07-02T12:00:00,2017-10-01T00:00:00,2017Q3,76,-0.23614,0.08169,matched
2017Q4,2017-10-01T00:00:00,2018-01-01T00:00:00,2017Q4,86,-0.31444,0.08794,matched
2018Q1,2018-01-01T00:00:00,2018-04-01T00:00:00,2018Q1,75,-0.31283,0.09014,matched
2018Q2,2018-04-01T00:00:00,2018-07-02T12:00:00,2018Q2,80,-0.29561,0.08794,matched
2018Q3,2018-07-02T12:00:00,2018-10-01T00:00:00,2018Q3,60,-0.29060,0.08682,matched
2018Q4,2018-10-01T00:00:00,2019-01-01T00:00:00,2018Q4,93,-0.27777,0.10357,matched
2019Q1,2019-01-01T00:00:00,2019-04-01T00:00:00,2019Q1,87,-0.28328,0.10669,matched
2019Q2,2019-04-01T00:00:00,2019-07-02T12:00:00,2019Q2,75,-0.26677,0.10044,matched
2019Q3,2019-07-02T12:00:00,2019-10-01T00:00:00,2019Q3,58,-0.30661,0.10341,matched
2019Q4,2019-10-01T00:00:00,2020-01-01T00:00:00,2019Q4,108,-0.28907,0.11305,matched
2020Q1,2020-01-01T00:00:00,2020-04-01T00:00:00,2020Q1,94,-0.25826,0.11349,matched
2020Q2,2020-04-01T00:00:00,2020-07-02T00:00:00,2020Q2,91,-0.26192,0.11863,matched
2020Q3,2020-07-02T00:00:00,2020-10-01T00:00:00,2020Q3,78,-0.26912,0.10669,matched
2020Q4,2020-10-01T00:00:00,2021-01-01T00:00:00,2020Q4,142,-0.33137,0.10895,matched
2021Q1,2021-01-01T00:00:00,2021-04-01T00:00:00,2021Q1,123,-0.31877,0.11995,matched
2021Q2,2021-04-01T00:00:00,2021-07-02T12:00:00,2021Q2,126,-0.33687,0.10626,matched
2021Q3,2021-07-02T12:00:00,2021-10-01T00:00:00,2021Q3,113,-0.32070,0.10379,matched
2021Q4,2021-10-01T00:00:00,2022-01-01T00:00:00,2021Q4,109,-0.33426,0.11946,matched
2022Q1,2022-01-01T00:00:00,2022-04-01T00:00:00,2022Q1,95,-0.33919,0.11550,matched
2022Q2,2022-04-01T00:00:00,2022-07-01T00:00:00,2022Q2,77,-0.34174,0.11277,matched
2022Q3,2022-07-01T00:00:00,2022-10-01T00:00:00,2022Q3,101,-0.33217,0.12706,matched
2022Q4,2022-10-01T00:00:00,2023-01-01T00:00:00,2022Q4,101,-0.30987,0.11757,matched
2023Q1,2023-01-01T00:00:00,2023-04-01T00:00:00,2023Q1,112,-0.33731,0.13034,matched
2023Q2,2023-04-01T00:00:00,2023-07-01T00:00:00,2023Q2,101,-0.32543,0.12544,matched
2023Q3,2023-07-01T00:00:00,2023-10-01T00:00:00,2023Q3,117,-0.35515,0.14104,matched
2023Q4,2023-10-01T00:00:00,2024-01-01T00:00:00,2023Q4,129,-0.37089,0.13896,matched
2024Q1,2024-01-01T00:00:00,2024-04-01T00:00:00,2024Q1,139,-0.34068,0.13689,matched
2024Q2,2024-04-01T00:00:00,2024-07-01T00:00:00,2024Q2,119,-0.32256,0.14209,matched
2024Q3,2024-07-01T00:00:00,2024-10-01T00:00:00,2024Q3,70,-0.29177,0.13988,matched
2024Q4,2024-10-01T00:00:00,2025-01-01T00:00:00,2024Q4,94,-0.35629,0.14375,matched
2025Q1,2025-01-01T00:00:00,2025-04-01T00:00:00,2025Q1,129,-0.30814,0.14299,matched
2025Q2,2025-04-01T00:00:00,2025-07-01T00:00:00,2025Q2,102,-0.33968,0.14061,matched
2025Q3,2025-07-01T00:00:00,2025-10-01T00:00:00,2025Q3,91,-0.32439,0.13906,matched
2025Q4,2025-10-01T00:00:00,2026-01-01T00:00:00,2025Q4,103,-0.33272,0.13994,matched
2026Q1,2026-01-01T00:00:00,2026-04-01T00:00:00,2026Q1,131,-0.37816,0.13770,matched
2026Q2,2026-04-01T00:00:00,2026-07-01T00:00:00,2026Q2,83,-0.33739,0.13934,matched
2026Q3,2026-07-01T00:00:00,2026-10-01T00:00:00,2026Q3,58,-0.34537,0.13795,matched
2026Q4,2026-10-01T00:00:00,2027-01-01T00:00:00,2026Q3,58,-0.34537,0.13795,matched
"""

# matched observations, their gradients (K) and the dz and dy terms they get (deg); the last
# one gets no term
TEST_VECTOR_CSV = """\
obsid,date,OOBAGRD3,OOBAGRD6,dz,dy,no_term
7833,2008-04-01 04:58:27,0.70672,0.05355,3.6699e-06,1.2038e-05,-
13977,2012-07-01 02:51:34,0.43824,0.06293,2.2685e-05,4.5704e-05,-
19888,2016-10-01 15:29:43,-0.10007,0.07312,4.1734e-05,7.2971e-05,-
27455,2022-10-02 05:54:37,-0.51387,0.12805,-6.6467e-05,-1.2191e-04,-
30979,2025-07-02 12:02:23,-0.26719,0.14234,-4.8232e-06,1.4262e-05,-
30432,2026-10-02 09:37:21,-0.38185,0.14024,-1.3455e-05,-2.3133e-05,-
11749,2010-05-29 20:41:42,nan,nan,0.0000e+00,0.0000e+00,no telemetry
"""
