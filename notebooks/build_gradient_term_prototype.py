"""Generate notebooks/gradient_term_prototype.ipynb.

Run this script to (re)build the notebook from scratch; the notebook itself
is what gets committed and opened, this script is just how it's produced.
The notebook is the reference for adding the gradient term to the aspect
pipeline. It covers the calculation, the example CALALIGN file next to it
(pcadD2020-10-01alignN0011.fits), how aca_corr_fid applies the term to the fid
centroids, the changes by file, a worked example with the header keywords,
and the 23059 pipeline test. How the numbers are made is in gradient_term.py
and the calibration and validation notebooks.
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent

markdown_intro = """\
# Add an absolute astrometry correction using the periscope gradients OOBAGRD3 and OOBAGRD6

This notebook is the reference for adding the gradient term to the aspect
pipeline. It defines the term, shows where the pipeline applies it, implements
it as a prototype in Python, and lists the changes by file. An example
CALALIGN file and a worked example give the expected term and header
keywords, and the last section summarizes a test in the aspect pipeline on
obsid 23059.

## What the gradient term is

The pipeline already uses the periscope gradients OOBAGRD3 and OOBAGRD6 to
correct the fid centroids. That correction, the periscope correction in
`aca_corr_fid`, is relative. It removes the drift caused by changes in the
gradients during an observation, measured from their mean over the
observation, so it leaves the observation's average position where it was.

The mean gradients also predict each observation's absolute astrometry offset
(X-ray minus catalog position). The gradient term is that prediction: one
constant pair of offsets, dy and dz, per aspect interval, based on how far the
interval's mean gradients are from a reference. Subtracting the term from the
fid centroids moves the aspect solution, and with it the X-ray events, by
minus the term.

The reference is each gradient's median over the observations in a reference
span, which is normally a calendar quarter. The term's median over a span is
therefore close to zero, and each span's median offset stays where its
CALALIGN matrix puts it.

## How the numbers reach the pipeline

The numbers live in the CALDB, not in the code. A new set of CALALIGN files,
N0011, has one file per reference span. Each file adds eight columns to the
PERIFIDCORR extension, next to the four periscope coefficients: the
coefficients, sigmas and references for the two gradients. The pipeline's
usual CALDB lookup picks the file that is valid at the start of each aspect
interval, so the code never looks up a date. After the release, each new
quarter gets a new CALALIGN file; the software does not change.

From 2021-07-02 on, each N0011 file also has new alignment matrices for its
quarter. ACA_MISALIGN changes, and FTS_MISALIGN changes to compensate, so the
fid alignment that `asp_solve` fits with stays the same as in the shipped
files.

## The calculation

For each aspect interval, the term on each axis (dy and dz) is

`term = k3 * (G3 - ref3) / s3 + k6 * (G6 - ref6) / s6`

- **G3 and G6** are the interval's mean OOBAGRD3 and OOBAGRD6, in K. Each
  gradient is the temperature difference between two periscope thermistors
  (RT 505 and RT 504, and RT 507 and RT 506, as the OBC files describe them),
  so these are differences in K. `aca_corr_fid` already computes these means
  for the periscope correction, over the fid time range: from the first to
  the last good fid centroid of the interval. (The calibration averaged over
  each dwell instead; on obsid 23059 the two give terms within 0.0005".)
- **k3 and k6** are the coefficients for the axis, in degrees per sigma, and
  **s3 and s6** are the sigmas, in K. They are in PERIFIDCORR's `GRAD_*` and
  `SIG_*` columns, in the same CALALIGN file and row as the periscope
  coefficients.
- **ref3 and ref6** are the references, in K, from the same row's `REF_*`
  columns. Each file carries the references for its own span.

The term is in degrees (multiply by 3600 for arcsec). It is the expected X-ray
minus catalog offset, so the corrected offset is the observed offset minus the
term.

In the pipeline:

1. `aca_corr_fid`, after the periscope correction, subtracts the term from
   every good fid centroid: `ang_y_sm -= term_dy` and `ang_z_sm -= term_dz`,
   both in degrees.
2. The ACACENT and aspect solution headers record the term and its inputs.
3. If a mean gradient is missing, or the CALALIGN file has no gradient columns
   (a CALDB from before N0011), no term is applied, and the headers record
   why.

The worked example below gives the expected term and header keywords.

**Still open:** the PERIFIDCORR column names (`GRAD_*`, `SIG_*`, `REF_*`) and
the header keyword names are placeholders until they are settled against CXC's
conventions.

## The rest of this notebook

The sections below cover, in order: the example CALALIGN file; how to apply
the term to the fid centroids, first step by step in Python and then in
`aca_corr_fid`'s C; the changes, by file; a worked example with the header
keywords it should write; and the test in the aspect pipeline.

For background on how the numbers are made, see:

- `gradient_term_calibration.ipynb`: the fit, the coefficients in both forms,
  why each span has its own reference, and the reference table.
- `gradient_term_validation.ipynb`: evidence that the term works.
- `astrometry_corr_gradient/gradient_term.py`: the numbers themselves.
- `docs/going_forward.md`: astromon and the quarterly update.
"""

code_setup = r"""
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

# this checkout's package, before any installed copy
sys.path.insert(0, str(Path.cwd().parent))
from astrometry_corr_gradient import calalign, caldb_files, gradient_term
"""

markdown_file = """\
## The example CALALIGN file

`pcadD2020-10-01alignN0011.fits`, in this directory, is the N0011 file for
aspect intervals that start between 2020-10-01 and 2020-12-31. Obsid 23059,
which the example below uses, is one of them. The file has the same extensions
as the shipped CALALIGN files. PERIFIDCORR still has one row, now with the
eight new columns after the four periscope coefficients, all 4-byte floats.
The matrices are the same as N0010's, because the quarterly matrices start on
2021-07-02. Running the pipeline with this file in place of
`pcadD2020-07-02alignN0010.fits` therefore changes only the term.
"""

code_file = r"""
CALALIGN_FILE = Path("pcadD2020-10-01alignN0011.fits")
with fits.open(CALALIGN_FILE) as hdus:
    hdus.info()
    print()
    print("CVSD0001 =", hdus["CALALIGN"].header["CVSD0001"])
    for line in list(hdus["CALALIGN"].header["HISTORY"])[-3:]:
        print("HISTORY", line)
    print()
    peri = hdus["PERIFIDCORR"]
    perifidcorr = {name: peri.data[name][0] for name in peri.columns.names}
    columns = Table(
        {
            "PERIFIDCORR column": peri.columns.names,
            "unit": [column.unit or "" for column in peri.columns],
            "value": [float(value) for value in perifidcorr.values()],
        }
    )
    columns["value"].format = ".6g"
    columns.pprint(max_width=-1)
    print()
    shipped = calalign.calalign_table()
    shipped = shipped[shipped["file"] == "pcadD2020-07-02alignN0010.fits"]
    matrices = Table(
        names=["detector", "dy", "dz", "N0010 dy", "N0010 dz"],
        dtype=[str, float, float, float, float],
    )
    for detector, matrix in zip(
        hdus["CALALIGN"].data["INSTR_ID"],
        hdus["CALALIGN"].data["ACA_MISALIGN"],
        strict=True,
    ):
        dy, dz, _ = caldb_files.misalign_offsets(np.reshape(matrix, (3, 3)))
        row = shipped[shipped["detector"] == detector.strip()][0]
        matrices.add_row([detector.strip(), dy, dz, row["dy"], row["dz"]])
    for name in matrices.colnames[1:]:
        matrices[name].format = ".4f"
    print("ACA_MISALIGN offsets (arcsec), this file and N0010:")
    matrices.pprint(max_width=-1)
"""

markdown_fid = """\
## Applying the term: shift the fid centroids

The term belongs where the periscope correction already is: in
`aca_corr_fid`, in `apply_centroid_correction()` (ds15 `tool_functions.c`).
That function loops over the ACACENT rows and applies two corrections to
`ang_y_sm` and `ang_z_sm` (degrees) for every row of every good fid slot:

1. The **ACIS thermal correction** (`apply_thermalcorr`) scales the fid
   positions about their center of expansion according to the ACIS detector
   housing temperature. It applies to ACIS only and turns itself off when the
   good fids are HRC's.
2. The **periscope correction** (`apply_pericorr`) removes the effect of
   changes in OOBAGRD3 and OOBAGRD6 during the observation, relative to their
   mean. It applies to both ACIS and HRC. Its coefficients come from
   CALALIGN's PERIFIDCORR: `asp_get_calib` (`Load_Periscope_corr()` in
   `load_acis_fidcorr.c`) reads PERIFIDCORR's one row and writes the four
   values into FIDPROPS keywords (`PERI_Y_GRD3` and the rest), which
   `aca_corr_fid` then reads.

The term is one more subtraction after these two, the same for every row of
the interval:

```
ang_y_sm -= term_dy
ang_z_sm -= term_dz
```

Because the term uses the periscope correction's mean gradients, it applies
wherever the periscope correction does, HRC included.

- **Axes and sign:** dy goes with `ang_y_sm` and dz with `ang_z_sm`, with the
  same sign. `caldb_files.term_from_perifidcorr()` computes both, in degrees.
- **Gradients:** the means are `info->obcinfo.meanGradient3` and
  `meanGradient6`, which `calc_periscope_corr_values()` already computes as
  the mean of the OBC
  engineering samples over the fid centroids' time range, with bad samples
  interpolated. If they are not available (no usable OBC data, or
  `apply_pericorr` turned off), there is no term.
- **Coefficients, sigmas and references** follow the same route as the
  periscope coefficients. `asp_get_calib` reads PERIFIDCORR's new columns from
  the CALALIGN file it already uses (the one the CALDB lookup picked for the
  start of the aspect interval) and writes them into new FIDPROPS keywords,
  which `aca_corr_fid` reads.

With both corrections, each good fid centroid becomes

```
ang_y_sm -= peri_y_grd3 * (G3(t) - mean G3) + peri_y_grd6 * (G6(t) - mean G6) + term_dy
```

and likewise for `ang_z_sm`, with the z coefficients and `term_dz`. The
periscope correction removes how the gradients change during the observation;
the term removes how far their mean is from the span's reference.
"""

markdown_prototype = """\
### The correction, step by step

`gradient_term_fid_correction()` below applies the whole correction to one
aspect interval, in the order `aca_corr_fid` would. Its inputs are plain
ACACENT and OBC columns, the good fid slots from FIDPROPS, and the gradient
columns of the PERIFIDCORR row, which FIDPROPS would carry in the pipeline.
Steps 1 and 2 already exist in `aca_corr_fid` for the periscope correction;
they are repeated here so the prototype runs on its own. Steps 3 to 5 are new.

`scripts/shift_fids.py` runs the same steps on real files, taking the term
from `gradient_term.py` instead of a CALALIGN file. We used it for the aspect
pipeline test.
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
    """Apply the gradient term to one aspect interval's fid centroids, as aca_corr_fid would.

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
    # 1. Find the fid time range (in aca_corr_fid: info->sampdata.tmin, tmax):
    #    the first and last times of the good fid rows with status DATA_NORMAL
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

    # 2. Average the gradients (in aca_corr_fid, for the periscope correction:
    #    info->obcinfo.meanGradient3 and meanGradient6, from
    #    calc_periscope_corr_values()). Take the OBC samples with
    #    tmin <= TIME <= tmax, fill bad samples by linear interpolation over
    #    sample index (the nearest good value at either end), then take the
    #    plain mean, before any smoothing.
    in_range = (obc["TIME"] >= tmin) & (obc["TIME"] <= tmax)
    means = {}
    for name in gradient_term.GRADIENT_MSIDS:
        values = np.asarray(obc[name][in_range], float)
        good = np.asarray(obc[f"{name}_GOOD"][in_range], bool)
        if not good.any():  # aca_corr_fid turns the periscope correction off too
            return acacent, {"applied": False, "status": "NOTELEM"}
        index = np.arange(len(values))
        means[name] = float(np.mean(np.interp(index, index[good], values[good])))

    # 3. NEW: compute the term (the fid shift, deg) once per aspect interval
    #    from the PERIFIDCORR row: GRAD * (mean - REF) / SIG, summed over the
    #    two gradients.
    if any(name not in perifidcorr for name in GRADIENT_COLUMNS):
        # a CALALIGN file from before N0011: warn, and leave the centroids
        return acacent, {"applied": False, "status": "NOCOLS", "means": means}
    shift_y_deg, shift_z_deg = caldb_files.term_from_perifidcorr(perifidcorr, means)

    # 4. NEW: after the periscope correction, subtract the term from every row
    #    of every good fid slot, whatever its algorithm or status, as the
    #    other two corrections do. In aca_corr_fid's row loop:
    #    acacent.ang_y_sm -= (float)term_dy, and likewise for z.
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

    # 5. NEW: record what was done, for the headers (below).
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

Steps 3 and 4 above go into `apply_centroid_correction()`. `grad_y_grd3` and
the rest are the new FIDPROPS keywords, copied from PERIFIDCORR's `GRAD_*`,
`SIG_*` and `REF_*` columns (names to be settled):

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
- **The new values are read separately** from the periscope coefficients, in
  both `asp_get_calib` and `aca_corr_fid` (see the changes by file, below).
  `CALALIGN_Open` and `FIDPROPS_Open` fail with `dsFINDCOLUMNERR` if any
  requested element is missing. Today, when that happens,
  `Load_Periscope_corr()` falls back to default periscope coefficients, and
  `aca_corr_fid` reopens FIDPROPS without them and turns the periscope
  correction off. If the new elements were requested in the same open, a
  CALALIGN file from before N0011 (or a FIDPROPS file without the new
  keywords) would turn off the periscope correction as well as the term.
- **No dates or tables in the code.** The CALDB lookup picks the CALALIGN file
  that is valid at the start of the aspect interval, and each file carries its
  span's references. A new quarter needs a new file, not new software.
- **When there is no term,** `aca_corr_fid` warns and leaves the centroids
  unchanged. This
  happens when the mean gradients don't exist (the periscope correction is off
  or has no usable OBC data: `NOTELEM`), when there are no normal fid
  centroids (`NOFIDS`), or when the CALALIGN file has no gradient columns
  (`NOCOLS`).
- **More than one aspect interval:** each interval is its own pipeline run,
  with the CALALIGN file valid at its start, its own means and its own term.
- **Checks:** the worked example below gives the expected term and header
  keywords; `scripts/check_calalign_files.py` checks the files' matrices and
  terms; and on a real observation, `scripts/compare_asol.py` should give 1.0
  on each axis.
"""

markdown_work_list = """\
### Changes by file

Each ds15 tool reads and writes only the columns and keywords that its data
product declares. So every new value needs three things: a line in the
template `vario/src/vio_data_product.temp`, a field in the product's struct
(`aspect_lib/<product>.h`), and a binding in its `Define_Elements`
(`aspect_lib/<product>.c`). The names below are placeholders until CXC
settles them. FITS keyword names must be 8 characters or fewer, as with the
periscope keywords: `peri_y_grd3` in the code is `PERIY3` in the file.

**Routing the values through FIDPROPS follows the existing convention, but we
don't feel strongly about it.** `aca_corr_fid`'s inputs are ACACENT, FIDPROPS
and the OBC file, so the periscope coefficients reach it as FIDPROPS keywords
that `asp_get_calib` copies from CALALIGN. The prototype sends the eight new
values the same way. The alternative is to give `aca_corr_fid` the CALALIGN
file as a parameter and read the eight columns there. That needs no new
FIDPROPS keywords and avoids the question of which stage creates FIDPROPS
(below), but it adds a parameter that the pipeline must fill with the CALDB
file. Either route would work.

**Data products**

| Product | Name in the code | Name in the file | Type | Like the existing |
|---|---|---|---|---|
| CALALIGN, extension PERIFIDCORR (`PFIDCORR` in the template): columns | `grad_y_oobagrd3`, `grad_y_oobagrd6`, `grad_z_oobagrd3`, `grad_z_oobagrd6`, `sig_oobagrd3`, `sig_oobagrd6`, `ref_oobagrd3`, `ref_oobagrd6` | the same, in upper case (`GRAD_Y_OOBAGRD3` and so on, as in the example file) | float | `peri_y_oobagrd3` |
| FIDPROPS: keywords | `grad_y_grd3`, `grad_y_grd6`, `grad_z_grd3`, `grad_z_grd6` | `GRADY3`, `GRADY6`, `GRADZ3`, `GRADZ6` | float | `peri_y_grd3` (`PERIY3`) |
| | `sig_grd3`, `sig_grd6`, `ref_grd3`, `ref_grd6` | `GRDSIG3`, `GRDSIG6`, `GRDREF3`, `GRDREF6` | float | |
| ACACENT and ASPSOL: keywords | `gtrm_app` | `GTRMAPP` | char | ACACENT's `cal_file`, ASPSOL's `asp_alg` |
| | `gtrm_dy`, `gtrm_dz` | `GTRM_DY`, `GTRM_DZ` | double | ASPSOL's `pitchamp` |
| | `gtrm_g3`, `gtrm_g6`, `gtrm_r3`, `gtrm_r6` | `GTRM_G3`, `GTRM_G6`, `GTRM_R3`, `GTRM_R6` | float | ACACENT's `t_int` (`INTGTIME`) |

Each value keeps the type the pipeline already holds it in. The term is a
double, as the C above computes it; the gradients, sigmas and references are
floats, as `meanGradient3` and the CALALIGN columns are. The FIDPROPS names
are new suggestions, 8 characters or fewer like the periscope ones. We chose
`GRDSIG` and `GRDREF` rather than `SIG` and `REF` so it is clear they belong
to the gradient term.

**Tools**

1. **`asp_get_calib`** (`load_acis_fidcorr.c`, called from
   `asp_get_calib.c`): a new function next to `Load_Periscope_corr()` opens
   the CALALIGN file again, requesting only the eight new columns. If the
   open fails with `dsFINDCOLUMNERR` (a file from before N0011), the function
   warns and leaves the FIDPROPS keywords unset; otherwise it copies the row
   into the eight FIDPROPS keywords. Because it uses its own open, an older
   file never affects the periscope coefficients.
   - No ds15 tool creates FIDPROPS. They all open an existing file, made by
     an earlier stage that we have not traced. `Load_Periscope_corr()` can
     only fill keywords the file already has, so either that earlier stage
     must write the eight new keywords, or this function must add them.
2. **`aca_corr_fid`** (`tool_functions.c`):
   - It reads the eight FIDPROPS keywords in a separate step, so that missing
     keywords turn off only the term (`NOCOLS`). Today a missing periscope
     keyword makes `aca_corr_fid` reopen FIDPROPS without the periscope
     keywords and turn the periscope correction off; the new keywords are
     not part of that open.
   - In `apply_centroid_correction()`, it computes the term once (the C
     above) and subtracts it from every row of every good fid slot, after
     the periscope correction.
   - It writes the seven keywords and a `HISTORY` line to the ACACENT
     header, or only `GTRMAPP` when there is no term.
   - Optionally, a parameter turns the term off, like `apply_pericorr`
     (`OFF`).
3. **`asp_solve`** (`ACA_Solve.cc`) already opens ACACENT and FIDPROPS, and
   sets some aspect solution keywords from its own values
   (`aspsol.asp_alg`). It also reads the seven keywords from ACACENT and sets
   them on ASPSOL. `asp_offaxis_corr`, which rewrites the aspect solution in
   place at the end of the pipeline, keeps them. To check this, we took
   23059's final aspect solution, restored it to its state before
   `asp_offaxis_corr` (dropped the corrected columns and removed `BOREVER`),
   added the seven keywords, and ran CIAO 4.17's `asp_offaxis_corr` on it.
   The output matched the archived file, and the keywords were unchanged.
4. **No change** is needed in `asp_combine` (the merged aspect solution
   carries none of this) or in `asp_offaxis_corr`.

**Tests**

- With `pcadD2020-10-01alignN0011.fits` as the CALALIGN file for obsid 23059
  (`runasp.py --param align=...`), the ACACENT and aspect solution headers
  hold the example's seven keywords, and `scripts/compare_asol.py` against a
  run with the shipped file gives 1.0 on each axis, as in the fid-shift test.
- With the shipped `pcadD2020-07-02alignN0010.fits` instead, `GTRMAPP` is
  `'NOCOLS'`, the periscope correction runs as before, and the aspect
  solution is the same as today's.
"""

markdown_example = """\
### Example

This is a made-up aspect interval with obsid 23059's DATE-OBS and mean
gradients (ACIS-S, 2020-10-27). It has ACACENT rows every 2.05 s for 5
minutes, good fid slots 0 to 2, star slots 3 to 7, and OBC samples every
32.8 s, with one bad sample in the fid time range. The PERIFIDCORR row comes
from the example file. The fid centroids should move by minus the term, and
the stars should not move.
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

A few header keywords record whether the term was applied, how large it was,
and which numbers produced it. astromon needs them: before fitting the next
quarter's matrices, it removes the applied term from each observation's
offsets and checks it against its own recomputation
(`docs/going_forward.md`). The keywords also tell a future calibration which
observations already have the term, so that none is corrected twice.

| Keyword | Value | Why |
|---|---|---|
| `GTRMAPP` | `APPLIED`, or the reason it was not: `NOCOLS` (the CALALIGN file has no gradient columns), `NOTELEM` (no mean gradients), `NOFIDS` (no normal fid centroids), `OFF` (turned off) | Distinguishes "no term" from a term of 0 |
| `GTRM_DY`, `GTRM_DZ` | The term, deg | The fid shift that was applied |
| `GTRM_G3`, `GTRM_G6` | The mean gradients used, K | The one input not in the CALDB; shows whether a recomputed term differs because of the averaging |
| `GTRM_R3`, `GTRM_R6` | The references used, K | The span's references, readable without a copy of the CALDB |

There is also a `HISTORY` line describing the shift.

- **Not recorded:** the coefficients and sigmas, the CALALIGN file name, the
  reference quarter and a version number. The coefficients and sigmas stay
  the same until the next refit, and `CALDBVER` (already in every aspect
  solution) together with the interval's start time identifies the file.
- **Where:** in the ACACENT header, where the correction happens, and in each
  aspect interval's aspect solution (`asol1`), because users and astromon see
  the aspect solution, not ACACENT. `asp_solve` has to write them there
  itself. The pipeline copies headers with CIAO's header library, which
  carries only a fixed list of keywords, so in the 23059 test the keywords
  written into ACACENT did not reach the aspect solution.
- **Not in the merged aspect solution** (`ASPSOLOBI`, which `asp_combine`
  makes from the intervals): astromon reads the interval files, so
  `asp_combine` does not need to change.
- **FITS limits:** names up to 8 characters, 80-character cards, string
  values up to 68 characters, and `HISTORY` text up to 72 characters per
  card. All of these keywords fit. Longer names would need the non-standard
  HIERARCH convention.
- **Names and format** are only a suggestion; CXC's keyword conventions take
  precedence.

Below are the cards for the example above, and then for the same aspect
interval with a shipped CALALIGN file (before N0011), whose PERIFIDCORR has
only the periscope coefficients:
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
# the same row as a shipped file has it: only the periscope coefficients
shipped_row = {name: perifidcorr[name] for name in caldb_files.PERISCOPE_COLUMNS}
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

We ran the aspect pipeline on obsid 23059 twice: once as usual, and once with
the fid centroids shifted as above by `scripts/shift_fids.py`, right after
`aca_corr_fid`. That run took the term from `gradient_term.py`, because the
CALALIGN files did not exist yet. Its log gave a term of dy +0.5928" and dz
+0.4364", applied as ang_y_sm -= 0.000164668 deg and
ang_z_sm -= 0.000121215 deg on 58,752 rows of 3 good fid slots. The example
above gives the same term in arcsec to 4 decimal places. In degrees the two
differ by up to 1.3e-8 (0.00005"), because the coefficients and references in
`gradient_term.py` were revised after the test.

- **Aspect solution:** with the shifted run's aspect solution, X-ray events
  move by -0.591" in y and -0.435" in z, which is 0.997 times minus the term
  on both axes (`scripts/compare_asol.py`). A wrong sign would give -1, and
  swapped axes would give 0.74 and 1.36. The shift appears first in the
  aspect solution's dy and dz and then, after `asp_offaxis_corr` at the end of
  the pipeline, in its attitude.
- **Sources:** we ran chandra_repro with each aspect solution, then
  celldetect. The three sources matched to catalog counterparts all moved by
  the same amount, and their offsets from the catalog went from 0.61", 0.49"
  and 0.68" to 0.14", 0.25" and 0.07".

Because 23059 is in the calibration set, this test checks how the term is
applied, not the term itself. `gradient_term_validation.ipynb` checks the
term.
"""

nb = nbf.v4.new_notebook()
nb.cells = [
    nbf.v4.new_markdown_cell(markdown_intro),
    nbf.v4.new_code_cell(code_setup.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_file),
    nbf.v4.new_code_cell(code_file.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_fid),
    nbf.v4.new_markdown_cell(markdown_prototype),
    nbf.v4.new_code_cell(code_prototype.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_c),
    nbf.v4.new_markdown_cell(markdown_work_list),
    nbf.v4.new_markdown_cell(markdown_example),
    nbf.v4.new_code_cell(code_example.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_headers),
    nbf.v4.new_code_cell(code_headers.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_fid_test),
]

out_path = HERE / "gradient_term_prototype.ipynb"
nbf.write(nb, out_path)
print(f"wrote {out_path}")
