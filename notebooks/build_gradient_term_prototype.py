"""Generate notebooks/gradient_term_prototype.ipynb.

Run this script to (re)build the notebook from scratch; the notebook itself
is what gets committed and opened, this script is just how it's produced.
The gradient term's code and data live in astrometry_corr_gradient/gradient_term.py; the
notebook says what to implement, shows the coefficients, the reference table
and the test vectors, says how to apply the term to the fid centroids in
aca_corr_fid (with obsid 23059 as the worked example and test), then prints
the file. gradient_term_validation.ipynb checks the residuals with it.
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent

markdown_intro = """\
# Add an absolute astrometry correction using the periscope gradients OOBAGRD3 and OOBAGRD6

This correction is applied as a shift of the fid centroids, in `aca_corr_fid`.
Its size is the gradient term, which corrects each observation's dz and dy
for the periscope gradients OOBAGRD3 and OOBAGRD6.

Its numbers come through the CALDB, as new columns in CALALIGN's PERIFIDCORR,
next to the periscope coefficients. They come in a new set of CALALIGN files
(N0011), one per reference span. From 2021-07-02 on, each file also has
new matrices for its quarter: ACA_MISALIGN, and FTS_MISALIGN turned the other
way so that the fid alignment `asp_solve` fits with stays as shipped. After
the release, each quarter gets a new file. The software does not change
from quarter to quarter.

The pipeline already corrects the fid centroids with OOBAGRD3 and OOBAGRD6:
`aca_corr_fid`'s periscope correction, with CALALIGN's PERIFIDCORR
coefficients. That correction is relative: it removes temporal drift during
an observation, based on how the gradients change from their mean over the
observation. So it leaves each observation's average position about where it
was.

The new correction is absolute: one constant per observation, from how far
the observation's mean gradients are from its reference row's. It moves
each observation's average position, which the periscope correction leaves
alone.

The code, the numbers and the test vectors are in
`astrometry_corr_gradient/gradient_term.py`, which needs only numpy and
astropy. `astrometry_corr_gradient/caldb_files.py` writes the numbers into
the CALALIGN files.

**What to implement**, for each aspect interval, on dz and dy:

`term = k3 * (OOBAGRD3 - ref3) / s3 + k6 * (OOBAGRD6 - ref6) / s6`

1. **Gradients:** the interval's mean OOBAGRD3 and OOBAGRD6, in K. Each is a
   temperature difference between two periscope thermistors (RT 505 to RT 504,
   and RT 507 to RT 506, as the OBC files describe them), so these K are delta
   K. In the aspect pipeline, the means `aca_corr_fid` already computes for the
   periscope correction. The calibration averaged them over the dwell (from
   the end of its maneuver to the start of the next), with telemetry in safing
   intervals masked.
2. **Coefficients and sigmas:** k3 and k6 for the axis (deg per sigma) and s3
   and s6 (K), from PERIFIDCORR's `GRAD_*` and `SIG_*` columns. This is the
   same CALALIGN file and row that give the periscope coefficients: the file
   the CALDB lookup picks at the interval's start.
3. **References:** ref3 and ref6 (K), from the same row's `REF_*` columns.
   Each file carries the references of its span: its calendar quarter,
   except next to an N0009 or N0010 CALALIGN start inside a quarter, where
   the boundary moves to that start. So the CALDB lookup by time picks them;
   the pipeline looks up no date. They remove the drift that fixed
   coefficients would otherwise give over the mission; see below.
4. **Result:** the term in degrees, the expected X-ray minus catalog offset
   (times 3600 for arcsec). The corrected offset is the observed one minus
   the term.
5. **Apply:** in `aca_corr_fid`, subtract the term from every good fid
   centroid, both in degrees: `ang_y_sm -= term_dy`, `ang_z_sm -= term_dz`.
   Details and a test below.
6. **Record:** the term and its inputs in the ACACENT and aspect solution
   headers (below).
7. **No term** if a mean gradient is missing, or the CALALIGN file has no
   gradient columns (a CALDB from before N0011): the term is 0, and the
   headers say why.
8. **Check:** match the test vectors below.

**Still open:**

- The averaging window: `aca_corr_fid`'s fid time range, the dwell (as in the
  calibration), or the observation's GTI span. On obsid 23059 the fid-range
  and dwell means give terms within 0.0005".
- The reference table starts at 1999Q3, the first quarter with gradient
  telemetry (cheta's OOBAGRD3 and OOBAGRD6 start at launch, 1999:204). Rows
  before 2004 (basis `dwells`) come from telemetry alone: the median over
  every kadi dwell's mean, since the calibration's matched sources start in
  2004. They are not yet checked against X-ray positions: astromon has
  1,078 matched sources in 2000-2003 for that check, and no observations
  before 2000-01-31, so 1999 cannot be checked.
- The PERIFIDCORR column names (`GRAD_*`, `SIG_*`, `REF_*`) and the header
  keyword names are placeholders until CXC's conventions settle them.

Below: the coefficients, the reference table, the test vectors, how to apply
the term to the fid centroids, then the whole file.
`docs/going_forward.md` says how astromon uses the headers and how each
quarter's file is made.
`gradient_term_validation.ipynb` shows that the term works.
"""

code_setup = r'''
import inspect
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from cxotime import CxoTime
from IPython.display import Markdown, display

# this checkout's package, before any installed copy
sys.path.insert(0, str(Path.cwd().parent))
from astrometry_corr_gradient import calalign, caldb_files, gradient_term

# The N0011 file set, planned from this package's data (today's CALDB files
# and the reference table), as scripts/make_calalign_files.py writes it
shipped = calalign.current_epochs()
file_set = caldb_files.file_plan(
    Table(
        {
            "path": np.array(list(shipped["file"]), dtype=object),
            "start": list(shipped["start"]),
        }
    ),
    gradient_term.reference_table(),
    caldb_files.QUARTERLY_FROM,
)
file_starts = CxoTime(list(file_set["start"])).secs


def n0011_perifidcorr(date: str) -> tuple[str, dict]:
    """The N0011 file the CALDB lookup picks at ``date``, and its PERIFIDCORR row's gradient columns.

    4-byte floats, as in the file. The periscope columns are left out: the
    term doesn't use them.
    """
    plan_row = file_set[int(np.flatnonzero(file_starts <= CxoTime(date).secs)[-1])]
    reference = caldb_files.reference_for(
        gradient_term.reference_table(), str(plan_row["quarter"])
    )
    no_periscope = {name: np.nan for name in caldb_files.PERISCOPE_COLUMNS}
    row = caldb_files.perifidcorr_row(
        no_periscope, gradient_term.COEFFICIENTS, gradient_term.SIGMAS, reference
    )
    return str(plan_row["file"]), {
        name: np.float32(value)
        for name, value in row.items()
        if name not in caldb_files.PERISCOPE_COLUMNS
    }
'''

markdown_module = """\
## The whole file

`astrometry_corr_gradient/gradient_term.py`. Its docstring, at the top, says
what to implement; the numbers are at the end. After a new calibration set,
`python scripts/update_gradient_term_data.py` rewrites them.
"""

code_module = r"""
print(inspect.getsource(gradient_term))
"""

markdown_coefficients = """\
## Coefficients

Two ways to write the same term:

- **Per K:** `term = c3 * (OOBAGRD3 - ref3) + c6 * (OOBAGRD6 - ref6)`
- **Per sigma:** `term = k3 * (OOBAGRD3 - ref3) / s3 + k6 * (OOBAGRD6 - ref6) / s6`

**ref3** and **ref6** are the references of the row whose span holds the
observation, from the table below.
**s** is each gradient's standard deviation over the last 5 years. **k** = c x s
is the degrees for a one-sigma move (also shown in arcsec), so the two
gradients compare directly. The sigmas cancel: they change k, never the term.

PERIFIDCORR holds the per-sigma form: `GRAD_Y_OOBAGRD3`, `GRAD_Y_OOBAGRD6`,
`GRAD_Z_OOBAGRD3` and `GRAD_Z_OOBAGRD6` are k, `SIG_OOBAGRD3` and
`SIG_OOBAGRD6` are s, all 4-byte floats like the periscope columns. They stay
the same in every file until the coefficients are refit.
"""

code_coefficients = r"""
per_sigma = gradient_term.coefficients_per_sigma()
header = "| axis | gradient | c (deg per K) | s (K) | k (deg per sigma) | k (arcsec per sigma) |"
rows = [
    f"| {axis_name} | {name} | {gradient_term.COEFFICIENTS[axis_name][name]:.4e}"
    f" | {gradient_term.SIGMAS[name]} | {per_sigma[axis_name][name]:.3e}"
    f" | {3600 * per_sigma[axis_name][name]:.4f} |"
    for axis_name in gradient_term.AXES
    for name in gradient_term.GRADIENT_MSIDS
]
display(Markdown("\n".join([header, "|---|---|---|---|---|---|", *rows])))
print("COEFFICIENTS =", gradient_term.COEFFICIENTS)
print("SIGMAS =", gradient_term.SIGMAS)
print(
    "per sigma (deg) =",
    {
        axis_name: {name: float(f"{k:.4e}") for name, k in by_gradient.items()}
        for axis_name, by_gradient in per_sigma.items()
    },
)
"""

markdown_drift = """\
## Why the references: removing the drift

With fixed coefficients for the whole mission, `c3 * OOBAGRD3 + c6 * OOBAGRD6`
drifts over the mission, because the gradients drift: OOBAGRD3 from about
0.85 K in 2004 to about -0.35 K now, and OOBAGRD6 from about 0.04 K to 0.14 K.
That comes to about 3" in dy and 2" in dz since 2004 (table below). This
correction should not take out that slow drift; CALALIGN handles the slow
changes in the offsets. The coefficients themselves were fit within each
quarter, so they only describe how the offsets follow the gradients over
weeks to months.

We compensate for the drift with time-based references. Each row's reference
is the median of each gradient over the observations in its span (its
calendar quarter, or up to a nearby N0009 or N0010 CALALIGN start), and the
correction is measured from it:

`term = c3 * (OOBAGRD3 - ref3) + c6 * (OOBAGRD6 - ref6)`

This subtracts the correction's typical value in each span, so over a span's
observations its median is close to zero: typically 0.006", at most 0.08".
(Not exactly zero, because the medians are taken of each gradient, not of the
correction.) The correction then removes only how each observation differs
from the span's typical one, which narrows the scatter; each span's median
offset stays where CALALIGN puts it.

Past quarters use their own observations. A new quarter's observations are
processed before the quarter is over, so from the release on each new quarter
uses the previous quarter's medians: the table gains a row, and the CALDB a
file, each quarter.

The drift the references remove: the correction at each quarter's typical
gradients, `c3 * ref3 + c6 * ref6`, every second year:
"""

code_drift = r"""
references = gradient_term.reference_table()
drift = references["quarter", "OOBAGRD3", "OOBAGRD6"]
for axis_name in gradient_term.AXES:
    drift[f"{axis_name} drift"] = np.round(
        3600  # deg to arcsec
        * sum(
            gradient_term.COEFFICIENTS[axis_name][name]
            * np.asarray(references[name], float)
            for name in gradient_term.GRADIENT_MSIDS
        ),
        2,
    )
    drift[f"{axis_name} drift"].unit = "arcsec"
rows = sorted(set(range(0, len(drift), 8)) | {len(drift) - 1})
drift[rows].pprint(max_width=-1)
"""

markdown_references = """\
## Reference table

One row per calendar quarter. Observations from its `start` to its `stop`
(UTC) use its OOBAGRD3 and OOBAGRD6, in K, as ref3 and ref6. The span is the
quarter, except that a boundary moves to an N0009 or N0010 CALALIGN start
inside a quarter: 2003Q3 starts on 2003-06-09, 2007Q1 on 2006-12-10, 2012Q4
on 2012-09-13, 2013Q1 on 2013-01-19, and each third quarter from 2013 to 2021
on July 2, when that year's CALALIGN file starts. Each row goes into the
CALALIGN files that start in its span (`REF_OOBAGRD3`, `REF_OOBAGRD6`): one
file, or more in the early years, where a shipped file starts inside the span.
`gradient_term()` only looks up the row;
how the row was made does not matter to it. `from_quarter` is the quarter
whose observations made the row; `observations` is how many. `basis` is
`matched` for rows from observations with matched sources (2004 on) and
`dwells` for rows from every dwell's telemetry (1999Q3 to 2003Q4).
"""

code_references = r"""
gradient_term.reference_table().pprint(max_lines=-1, max_width=-1)
"""

markdown_vectors = """\
## Test vectors

Real observations and the term each should get, in degrees, with the N0011
CALALIGN file the CALDB lookup picks at each one's date and the term from
that file's PERIFIDCORR row (`caldb_files.term_from_perifidcorr()`, the
formula `aca_corr_fid` would use). The last one has no telemetry, so it gets
no term. Any other implementation should match these too: from
`gradient_term()`'s numbers, or from the file.
"""

code_vectors = r"""
vectors = gradient_term.vector_table()
gradients = {name: vectors[name] for name in gradient_term.GRADIENT_MSIDS}
term = gradient_term.gradient_term(vectors["date"], gradients)
files = [n0011_perifidcorr(date) for date in vectors["date"]]
from_file = np.array(
    [
        caldb_files.term_from_perifidcorr(
            row, {name: float(gradients[name][index]) for name in gradients}
        )
        for index, (_, row) in enumerate(files)
    ]
)
from_file[~np.isfinite(from_file)] = 0.0  # no telemetry, no term
vectors["N0011 file"] = [name for name, _ in files]
vectors["dy from file"] = from_file[:, 0]
vectors["dz from file"] = from_file[:, 1]
for name in ("dz", "dy", "dy from file", "dz from file"):
    vectors[name].unit = "deg"
    vectors[name].format = ".4e"
vectors.pprint(max_width=-1)
for axis_name in gradient_term.AXES:
    print(
        f"{axis_name}: largest difference from the vectors (deg),"
        f" gradient_term() {np.max(np.abs(term[axis_name] - vectors[axis_name])):.1e},"
        f" the file {np.max(np.abs(vectors[f'{axis_name} from file'] - vectors[axis_name])):.1e}"
    )
"""

markdown_fid = """\
## Applying it: shift the fid centroids

The term goes where the periscope correction already is: `aca_corr_fid`
(ds15 `tool_functions.c`, `apply_centroid_correction()`). That function loops
over the ACACENT rows and, for every row of every good fid slot, corrects
`ang_y_sm` and `ang_z_sm` (degrees) twice:

1. **ACIS thermal correction** (`apply_thermalcorr`): scales the fid positions
   about their center of expansion with the ACIS detector housing
   temperature. ACIS only; it turns itself off when the good fids are HRC's.
2. **Periscope correction** (`apply_pericorr`): removes how OOBAGRD3 and
   OOBAGRD6 change during the observation, relative to their mean. Its
   coefficients come from CALALIGN's PERIFIDCORR: `asp_get_calib`
   (`Load_Periscope_corr()`, `load_acis_fidcorr.c`) reads PERIFIDCORR's one
   row and writes the four values into FIDPROPS keywords (`PERI_Y_GRD3` and
   the rest), which `aca_corr_fid` reads. ACIS and HRC.

The term is one more subtraction after those, the same for every row of the
observation. It needs the periscope correction's mean gradients, so it applies
wherever the periscope correction does, HRC included:

```
ang_y_sm -= term_dy
ang_z_sm -= term_dz
```

- **Axes and sign:** dy goes with `ang_y_sm` and dz with `ang_z_sm`, with the
  same sign. `caldb_files.term_from_perifidcorr()` gives the two numbers, in
  degrees.
- **Gradients:** `info->obcinfo.meanGradient3` and `meanGradient6`, which
  `calc_periscope_corr_values()` already computes: the mean of the OBC
  engineering samples over the fid centroids' time range, with bad samples
  interpolated. Without them (no usable OBC data, or `apply_pericorr` off)
  there is no term.
- **Coefficients, sigmas and references:** the same route as the periscope
  coefficients. `asp_get_calib` reads PERIFIDCORR's new columns from the
  CALALIGN file it already uses, which the CALDB lookup picked at the
  aspect interval's start. It writes them into new FIDPROPS keywords, and
  `aca_corr_fid` reads them from there.

With the periscope correction, each good fid centroid becomes

```
ang_y_sm -= peri_y_grd3 * (G3(t) - mean G3) + peri_y_grd6 * (G6(t) - mean G6) + term_dy
```

and likewise `ang_z_sm` with the z coefficients and `term_dz`. The periscope
correction removes how the gradients change during the observation; the term
removes how far their mean is from the span's reference.

Below: the whole correction as runnable Python, step by step; what changes in
`aca_corr_fid`'s C; an example; and the test in the aspect pipeline.
"""

markdown_prototype = """\
### The correction, step by step

`gradient_term_fid_correction()` below is the whole correction for one aspect
interval, in the order `aca_corr_fid` would run it. It works on plain ACACENT
and OBC columns, the good fid slots from FIDPROPS, and the PERIFIDCORR row's
gradient columns (as FIDPROPS would carry them). Steps 1 and 2 exist in
`aca_corr_fid` already, for the periscope correction; they are here so the
prototype runs on its own. Steps 3 to 5 are new. `scripts/shift_fids.py`
runs the same steps on real files, with the term from `gradient_term.py`
instead of a CALALIGN file. It is what the aspect pipeline test used.
"""

code_prototype = r'''
DATA_NORMAL = 0  # ACACENT status of a normal record (ds15 aspect_lib/acacent.h)
EGAUSS = 8  # ACACENT alg of the Kalman filter's centroids (asp_l1_std.kalman_alg)


GRADIENT_COLUMNS = [  # PERIFIDCORR's new columns (FIDPROPS keywords in the pipeline)
    *caldb_files.GRADIENT_COLUMNS.values(),
    *(
        f"{kind}_{name}"
        for kind in ("SIG", "REF")
        for name in gradient_term.GRADIENT_MSIDS
    ),
]


def gradient_term_fid_correction(
    perifidcorr: dict,
    acacent: Table,
    good_fid_slots: list[int],
    obc: Table,
    kalman_alg: int = EGAUSS,
) -> tuple[Table, dict]:
    """The gradient term applied to one aspect interval's fid centroids, as aca_corr_fid would.

    perifidcorr: the PERIFIDCORR row of the CALALIGN file the CALDB lookup
        picked at the interval's start (in the pipeline, the FIDPROPS keywords
        asp_get_calib copies it into): GRAD_* (deg per sigma), SIG_* and REF_*
        (K). A file from before N0011 has none of them.
    acacent: ACACENT columns time, slot, alg, status, ang_y_sm and ang_z_sm
        (deg), after the thermal and periscope corrections.
    good_fid_slots: the FIDPROPS slots whose id_status starts with GOOD (in
        aca_corr_fid, the slots with info->datndx[slot] >= 0).
    obc: OBC engineering columns TIME, OOBAGRD3 and OOBAGRD6 (K), and
        OOBAGRD3_GOOD and OOBAGRD6_GOOD: True where the sample's QUALITY bit
        is good (aca_corr_fid: *obcptr.quality.oobagrd3 == GOOD_NEW).

    Returns the corrected ACACENT and a record of what was done.
    """
    # 1. The fid time range. aca_corr_fid has it: info->sampdata.tmin, tmax.
    #    The first and last time of the good fid rows with status DATA_NORMAL
    #    and the Kalman filter's algorithm.
    usable = (
        np.isin(acacent["slot"], good_fid_slots)
        & (acacent["status"] == DATA_NORMAL)
        & (acacent["alg"] == kalman_alg)
    )
    if not usable.any():
        return acacent, {"applied": False, "status": "NOFIDS"}
    tmin = float(acacent["time"][usable].min())
    tmax = float(acacent["time"][usable].max())

    # 2. The mean gradients. aca_corr_fid has them, for the periscope
    #    correction: info->obcinfo.meanGradient3 and meanGradient6, from
    #    calc_periscope_corr_values(). The OBC samples with
    #    tmin <= TIME <= tmax; bad samples filled by linear interpolation over
    #    sample index (the nearest good value at either end); then the plain
    #    mean, before any smoothing.
    in_range = (obc["TIME"] >= tmin) & (obc["TIME"] <= tmax)
    means = {}
    for name in gradient_term.GRADIENT_MSIDS:
        values = np.asarray(obc[name][in_range], float)
        good = np.asarray(obc[f"{name}_GOOD"][in_range], bool)
        if not good.any():  # aca_corr_fid turns the periscope correction off too
            return acacent, {"applied": False, "status": "NOTELEM"}
        index = np.arange(len(values))
        means[name] = float(np.mean(np.interp(index, index[good], values[good])))

    # 3. NEW: the term, which is the fid shift (deg), once per aspect
    #    interval, from the PERIFIDCORR row:
    #    GRAD * (mean - REF) / SIG, summed over the two gradients.
    if any(name not in perifidcorr for name in GRADIENT_COLUMNS):
        # a CALALIGN file from before N0011: warn, and leave the centroids
        return acacent, {"applied": False, "status": "NOCOLS", "means": means}
    shift_y_deg, shift_z_deg = caldb_files.term_from_perifidcorr(perifidcorr, means)

    # 4. NEW: subtract it from every row of every good fid slot, whatever its
    #    algorithm or status (as the other two corrections do), after the
    #    periscope correction. In aca_corr_fid's row loop:
    #    acacent.ang_y_sm -= (float)term_dy, and likewise z.
    corrected = acacent.copy()
    new_y, new_z = gradient_term.shift_fid_centroids(
        acacent["slot"],
        acacent["ang_y_sm"],
        acacent["ang_z_sm"],
        good_fid_slots,
        shift_y_deg,
        shift_z_deg,
    )
    corrected["ang_y_sm"][:] = new_y
    corrected["ang_z_sm"][:] = new_z

    # 5. NEW: record what was done in the headers (below).
    return corrected, {
        "applied": True,
        "status": "APPLIED",
        "tmin": tmin,
        "tmax": tmax,
        "means": means,
        "references": {
            name: float(perifidcorr[f"REF_{name}"])
            for name in gradient_term.GRADIENT_MSIDS
        },
        "term_dy": shift_y_deg,  # deg
        "term_dz": shift_z_deg,
        "shift_y_deg": shift_y_deg,
        "shift_z_deg": shift_z_deg,
        "rows_shifted": int(np.isin(acacent["slot"], good_fid_slots).sum()),
    }
'''

markdown_c = """\
### What changes in `aca_corr_fid`

In `apply_centroid_correction()`, steps 3 and 4 above. `grad_y_grd3` and the
rest are the new FIDPROPS keywords, from PERIFIDCORR's `GRAD_*`, `SIG_*` and
`REF_*` (names to be settled):

```c
/* once, before the row loop: the gradient term (deg) */
double g3 = (info->obcinfo.meanGradient3 - info->ref_grd3) / info->sig_grd3;
double g6 = (info->obcinfo.meanGradient6 - info->ref_grd6) / info->sig_grd6;
double term_dy = info->grad_y_grd3 * g3 + info->grad_y_grd6 * g6;
double term_dz = info->grad_z_grd3 * g3 + info->grad_z_grd6 * g6;

/* each row of a good fid slot, after the periscope correction */
acacent.ang_y_sm -= (float)term_dy;
acacent.ang_z_sm -= (float)term_dz;
```

- **Already in `aca_corr_fid`:** the good fid slots (`info->datndx`), the fid
  time range (`info->sampdata.tmin`, `tmax`) and the mean gradients
  (`info->obcinfo.meanGradient3`, `meanGradient6`).
- **New in `asp_get_calib`:** read PERIFIDCORR's eight new columns and write
  them into eight new FIDPROPS keywords, as `Load_Periscope_corr()` does the
  four periscope coefficients. `Load_Periscope_corr()` can only fill keywords
  the FIDPROPS file already has, so the FIDPROPS template needs them too.
- **Read the new values on their own, in both tools.** `CALALIGN_Open` and
  `FIDPROPS_Open` fail with `dsFINDCOLUMNERR` when any requested element is
  missing. Today `Load_Periscope_corr()` then falls back to default periscope
  coefficients, and `aca_corr_fid` reopens FIDPROPS without them and turns the
  periscope correction off. If the new elements were requested in the same
  open, a CALALIGN file from before N0011 (or a FIDPROPS without the new
  keywords) would turn the periscope correction off as well as the term.
- **No date and no table in the code.** The CALDB lookup picks the CALALIGN
  file valid at the aspect interval's start, and each file carries its span's
  references. A new quarter needs a new file, not new software.
- **No term** (warn, and leave the centroids as they are) when the mean
  gradients don't exist (the periscope correction is off or has no usable OBC
  data: `NOTELEM`), there are no normal fid centroids (`NOFIDS`), or the
  CALALIGN file has no gradient columns (`NOCOLS`).
- **More than one aspect interval:** each interval is its own pipeline run,
  with the CALALIGN file valid at its start, its own means and its own term.
- **Suggested, not decided:** a parameter to turn it off, like
  `apply_pericorr` (`OFF`).
- **Checks:** the term matches the test vectors above;
  `scripts/check_calalign_files.py` checks the files' matrices and terms; on a
  real observation, `scripts/compare_asol.py` gives 1.0 on each axis.
"""

markdown_example = """\
### Example

A made-up aspect interval with obsid 23059's DATE-OBS and mean gradients
(ACIS-S, 2020-10-27): ACACENT rows every 2.05 s for 5 minutes, good fid slots
0 to 2 and star slots 3 to 7, and OBC samples every 32.8 s with one bad sample
in the range. The PERIFIDCORR row is that date's N0011 file's. The fids move
by minus the term; the stars don't move.
"""

code_example = r"""
start = 720209953.786
times = start + np.arange(0.0, 300.0, 2.05)
positions = {  # made-up (ang_y_sm, ang_z_sm) of each slot, deg
    0: (0.6853, -0.4319),
    1: (-0.5902, -0.4317),
    2: (0.1207, 0.6612),
    3: (0.3101, 0.2203),
    4: (-0.4417, 0.5120),
    5: (0.0954, -0.6630),
    6: (-0.2381, -0.1179),
    7: (0.5560, 0.4021),
}
slots = np.repeat(np.array(list(positions), np.uint8), len(times))
acacent = Table(
    {
        "time": np.tile(times, len(positions)),
        "slot": slots,
        "alg": np.full(len(slots), EGAUSS, np.uint8),
        "status": np.full(len(slots), DATA_NORMAL, np.uint8),
        "ang_y_sm": np.float32([positions[slot][0] for slot in slots]),
        "ang_z_sm": np.float32([positions[slot][1] for slot in slots]),
    }
)
obc_times = start - 40.0 + np.arange(0.0, 400.0, 32.8)
obc = Table(
    {
        "TIME": obc_times,
        "OOBAGRD3": np.full(len(obc_times), -0.139041),  # 23059's mean, K
        "OOBAGRD6": np.full(len(obc_times), 0.083546),
        "OOBAGRD3_GOOD": np.ones(len(obc_times), bool),
        "OOBAGRD6_GOOD": np.ones(len(obc_times), bool),
    }
)
obc["OOBAGRD3"][4], obc["OOBAGRD3_GOOD"][4] = 99.0, False  # a bad sample, filled

calalign_file, perifidcorr = n0011_perifidcorr("2020-10-27T18:19:13")
print("CALALIGN file:", calalign_file)
for name, value in perifidcorr.items():
    print(f"  {name} = {value:.6g}")
print()
corrected, record = gradient_term_fid_correction(perifidcorr, acacent, [0, 1, 2], obc)
for key, value in record.items():
    print(f"{key}: {value}")

# the first row of each slot, before and after (float32, as in ACACENT, so the
# change is exact to about 0.0002")
first = np.unique(acacent["slot"], return_index=True)[1]
summary = Table(
    {
        "slot": acacent["slot"][first],
        "good fid": np.isin(acacent["slot"][first], [0, 1, 2]),
        "ang_y_sm before": acacent["ang_y_sm"][first],
        "ang_y_sm after": corrected["ang_y_sm"][first],
        "ang_z_sm before": acacent["ang_z_sm"][first],
        "ang_z_sm after": corrected["ang_z_sm"][first],
        "change y (arcsec)": 3600
        * (corrected["ang_y_sm"][first].astype(float) - acacent["ang_y_sm"][first]),
        "change z (arcsec)": 3600
        * (corrected["ang_z_sm"][first].astype(float) - acacent["ang_z_sm"][first]),
    }
)
for name in ("change y (arcsec)", "change z (arcsec)"):
    summary[name].format = "+.4f"
summary.pprint(max_width=-1)
"""

markdown_headers = """\
### Record the term in the headers

A few header keywords say whether the term was applied, by how much and from
which numbers. astromon needs them: it takes the applied term back out of each
observation's offsets before fitting the next quarter's matrices, and checks
it against its own recompute (`docs/going_forward.md`). They also tell a
future calibration which observations already have the term, so none is
corrected twice.

| Keyword | Value | Why |
|---|---|---|
| `GTRMAPP` | `APPLIED`, or why not: `NOCOLS` (the CALALIGN file has no gradient columns), `NOTELEM` (no mean gradients), `NOFIDS` (no normal fid centroids), `OFF` (turned off) | Tells "no term" from a term of 0 |
| `GTRM_DY`, `GTRM_DZ` | The term, deg | What was applied: the fid shift itself |
| `GTRM_G3`, `GTRM_G6` | The mean gradients used, K | The one input not in the CALDB; shows whether a recompute differs because of the averaging |
| `GTRM_R3`, `GTRM_R6` | The references used, K | The span's reference, readable without a CALDB copy |

Plus a `HISTORY` line in words.

- **Not recorded:** the coefficients and sigmas, the CALALIGN file name, the
  reference quarter or a version. The coefficients and sigmas stay the same
  until a refit, and `CALDBVER` (already in every aspect solution) plus the
  interval's start time identify the file.
- **Where:** the ACACENT header, where the correction happens, and each
  aspect interval's aspect solution (`asol1`): users and astromon see the
  aspect solution, not ACACENT. `asp_solve` has to write them there itself.
  The pipeline copies headers with CIAO's header library, which carries only
  a fixed list of keywords, so in the 23059 test the keywords written into
  ACACENT did not reach the aspect solution.
- **Not in the merged aspect solution** (`ASPSOLOBI`, which `asp_combine`
  makes from the intervals): astromon reads the interval files, and
  `asp_combine` does not change.
- **FITS limits:** names up to 8 characters, cards of 80, string values up to
  68 characters, `HISTORY` text up to 72 characters per card. All of these
  fit. Longer names would need the non-standard HIERARCH convention.
- **Names and format** are only a suggestion; CXC's keyword conventions come
  first.

The cards for the example above, then for the same aspect interval with a
shipped CALALIGN file (before N0011), whose PERIFIDCORR has only the
periscope coefficients:
"""

code_headers = r'''
def term_header(record: dict) -> fits.Header:
    """The header keywords for one aspect interval, from gradient_term_fid_correction()'s record."""
    header = fits.Header()
    header["GTRMAPP"] = (record["status"], "gradient absolute corr applied")
    if record["applied"]:
        header["GTRM_DY"] = (round(record["term_dy"], 10), "[deg] gradient term dy")
        header["GTRM_DZ"] = (round(record["term_dz"], 10), "[deg] gradient term dz")
        for number, name in zip("36", gradient_term.GRADIENT_MSIDS, strict=True):
            header[f"GTRM_G{number}"] = (
                round(record["means"][name], 6),
                f"[K] mean {name} over the fid time range",
            )
        for number, name in zip("36", gradient_term.GRADIENT_MSIDS, strict=True):
            header[f"GTRM_R{number}"] = (
                round(record["references"][name], 6),
                f"[K] reference {name}",
            )
        header.add_history(
            f"gradient term: fid ang_y_sm -= {record['shift_y_deg']:.9f},"
            f" ang_z_sm -= {record['shift_z_deg']:.9f} deg"
        )
    return header


header = term_header(record)
print(repr(header))
print()
shipped_row = {name: np.float32(0.0) for name in caldb_files.PERISCOPE_COLUMNS}
_, record_shipped = gradient_term_fid_correction(shipped_row, acacent, [0, 1, 2], obc)
print(repr(term_header(record_shipped)))
print()
print(
    "every card fits in 80 characters:",
    all(len(card.image) == 80 for card in header.cards),
)
'''

markdown_fid_test = """\
### Tested in the aspect pipeline

On obsid 23059 the aspect pipeline ran twice: as usual, and with the fid
centroids shifted as above, by `scripts/shift_fids.py` right after
`aca_corr_fid`, with the term from `gradient_term.py` (the CALALIGN files did
not exist yet). Its log gave term dy +0.5928", dz +0.4364";
ang_y_sm -= 0.000164668 deg, ang_z_sm -= 0.000121215 deg, on 58,752 rows of 3
good fid slots. The example gives the same term in arcsec to 4 decimals. In
degrees it differs by up to 1.3e-8 (0.00005"): the coefficients and
references in `gradient_term.py` were revised after the test.

- **Aspect solution:** the shifted run's aspect solution moves X-ray events by
  -0.591" in y and -0.435" in z, 0.997 times minus the term on both axes
  (`scripts/compare_asol.py`). A wrong sign would give -1; swapped axes, 0.74
  and 1.36. The shift shows up first in the aspect solution's dy and dz, then,
  after `asp_offaxis_corr` at the end of the pipeline, in its attitude.
- **Sources:** after chandra_repro with each aspect solution and celldetect,
  the three sources matched to catalog counterparts moved by the same amount.
  Their offsets from the catalog went from 0.61", 0.49" and 0.68" to 0.14",
  0.25" and 0.07".

23059 is in the calibration set, so this checks how the term is applied, not
the term itself; `gradient_term_validation.ipynb` checks the term.
"""

nb = nbf.v4.new_notebook()
nb.cells = [
    nbf.v4.new_markdown_cell(markdown_intro),
    nbf.v4.new_code_cell(code_setup.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_coefficients),
    nbf.v4.new_code_cell(code_coefficients.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_drift),
    nbf.v4.new_code_cell(code_drift.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_references),
    nbf.v4.new_code_cell(code_references.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_vectors),
    nbf.v4.new_code_cell(code_vectors.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_fid),
    nbf.v4.new_markdown_cell(markdown_prototype),
    nbf.v4.new_code_cell(code_prototype.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_c),
    nbf.v4.new_markdown_cell(markdown_example),
    nbf.v4.new_code_cell(code_example.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_headers),
    nbf.v4.new_code_cell(code_headers.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_fid_test),
    nbf.v4.new_markdown_cell(markdown_module),
    nbf.v4.new_code_cell(code_module.strip("\n")),
]

out_path = HERE / "gradient_term_prototype.ipynb"
nbf.write(nb, out_path)
print(f"wrote {out_path}")
