"""Generate notebooks/gradient_term_prototype.ipynb.

Run this script to (re)build the notebook from scratch; the notebook itself
is what gets committed and opened, this script is just how it's produced.
The notebook is for the aspect pipeline's developers: what to implement, the
example CALALIGN file next to it (pcadD2020-10-01alignN0011.fits), how to
apply the term to the fid centroids in aca_corr_fid, a worked example with the
header keywords it should write, and the 23059 pipeline test. How the numbers
are made is in gradient_term.py and the calibration and validation notebooks.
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
the observation's mean gradients are from its span's references. It moves
each observation's average position, which the periscope correction leaves
alone.

**What to implement**, for each aspect interval, on dz and dy:

`term = k3 * (OOBAGRD3 - ref3) / s3 + k6 * (OOBAGRD6 - ref6) / s6`

1. **Gradients:** the interval's mean OOBAGRD3 and OOBAGRD6, in K. Each is a
   temperature difference between two periscope thermistors (RT 505 to RT 504,
   and RT 507 to RT 506, as the OBC files describe them), so these K are delta
   K. In the aspect pipeline, the means `aca_corr_fid` already computes for the
   periscope correction: over the fid time range, from the first to the last
   good fid centroid of the interval. (The calibration averaged over each
   dwell instead; on obsid 23059 the two give terms within 0.0005".)
2. **Coefficients and sigmas:** k3 and k6 for the axis (deg per sigma) and s3
   and s6 (K), from PERIFIDCORR's `GRAD_*` and `SIG_*` columns. This is the
   same CALALIGN file and row that give the periscope coefficients: the file
   the CALDB lookup picks at the interval's start.
3. **References:** ref3 and ref6 (K), from the same row's `REF_*` columns.
   Each file carries its span's references, so the CALDB lookup by time picks
   them; the pipeline looks up no date.
4. **Result:** the term in degrees, the expected X-ray minus catalog offset
   (times 3600 for arcsec). The corrected offset is the observed one minus
   the term.
5. **Apply:** in `aca_corr_fid`, subtract the term from every good fid
   centroid, both in degrees: `ang_y_sm -= term_dy`, `ang_z_sm -= term_dz`.
6. **Record:** the term and its inputs in the ACACENT and aspect solution
   headers.
7. **No term** if a mean gradient is missing, or the CALALIGN file has no
   gradient columns (a CALDB from before N0011): the term is 0, and the
   headers say why.
8. **Check:** the example below gives the same term and header keywords.

**Still open:**

- The PERIFIDCORR column names (`GRAD_*`, `SIG_*`, `REF_*`) and the header
  keyword names are placeholders until CXC's conventions settle them.

Below: the example CALALIGN file; how to apply the term to the fid
centroids, step by step in Python and then in `aca_corr_fid`'s C; the work
list, by file; a worked example with the header keywords it should write;
and the test in the aspect pipeline.

How the numbers are made, for background: `gradient_term_calibration.ipynb`
(the fit; the coefficients in both forms; why each span has its own
reference, the drift it removes; the reference table),
`gradient_term_validation.ipynb` (that the term works),
`astrometry_corr_gradient/gradient_term.py` (the numbers themselves), and
`docs/going_forward.md` (astromon and the quarterly update).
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

`pcadD2020-10-01alignN0011.fits`, next to this notebook: the N0011 file an
aspect interval starting from 2020-10-01 to 2020-12-31 gets, obsid 23059's
among them (the example below). It has the shipped files' extensions.
PERIFIDCORR still has one row, with the eight new columns after the four
periscope coefficients, all 4-byte floats. Its matrices are N0010's,
unchanged: the quarterly matrices start on 2021-07-02. So a pipeline run with
it in place of `pcadD2020-07-02alignN0010.fits` changes only the term.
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
`aca_corr_fid`'s C; the work list, by file; an example; the header keywords;
and the test in the aspect pipeline.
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
- **Read the new values on their own,** in `asp_get_calib` and
  `aca_corr_fid` (work list below). `CALALIGN_Open` and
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
- **Checks:** the example below gives the same term and header keywords;
  `scripts/check_calalign_files.py` checks the files' matrices and terms; on a
  real observation, `scripts/compare_asol.py` gives 1.0 on each axis.
"""

markdown_work_list = """\
### Work list, by file

Each ds15 tool reads and writes only the columns and keywords its data
product declares. So every new value needs three things: a line in the
template, `vario/src/vio_data_product.temp`; a field in the product's struct
(`aspect_lib/<product>.h`); and a binding in its `Define_Elements`
(`aspect_lib/<product>.c`). The names below are placeholders until CXC
settles them. FITS keyword names must be 8 characters or fewer, as for the
periscope keywords: `peri_y_grd3` in the code is `PERIY3` in the file.

**The route through FIDPROPS follows the existing convention.** We don't feel
strongly about it. `aca_corr_fid`'s inputs are ACACENT, FIDPROPS and the OBC
file, so the periscope coefficients reach it as FIDPROPS keywords that
`asp_get_calib` copies from CALALIGN; the prototype sends the eight new values
the same way. Giving `aca_corr_fid` the CALALIGN file as a parameter, and
reading the eight columns there, would work as well. It would need no new
FIDPROPS keywords and settle which stage creates FIDPROPS (below), but it
would add a parameter the pipeline fills with the CALDB file. Use whichever
fits the pipeline better.

**Data products**

| Product | Name in the code | Name in the file | Type | Like the existing |
|---|---|---|---|---|
| CALALIGN, extension PERIFIDCORR (`PFIDCORR` in the template): columns | `grad_y_oobagrd3`, `grad_y_oobagrd6`, `grad_z_oobagrd3`, `grad_z_oobagrd6`, `sig_oobagrd3`, `sig_oobagrd6`, `ref_oobagrd3`, `ref_oobagrd6` | the same, in upper case (`GRAD_Y_OOBAGRD3` and so on, as in the example file) | float | `peri_y_oobagrd3` |
| FIDPROPS: keywords | `grad_y_grd3`, `grad_y_grd6`, `grad_z_grd3`, `grad_z_grd6` | `GRADY3`, `GRADY6`, `GRADZ3`, `GRADZ6` | float | `peri_y_grd3` (`PERIY3`) |
| | `sig_grd3`, `sig_grd6`, `ref_grd3`, `ref_grd6` | `GRDSIG3`, `GRDSIG6`, `GRDREF3`, `GRDREF6` | float | |
| ACACENT and ASPSOL: keywords | `gtrm_app` | `GTRMAPP` | char | ACACENT's `cal_file`, ASPSOL's `asp_alg` |
| | `gtrm_dy`, `gtrm_dz` | `GTRM_DY`, `GTRM_DZ` | double | ASPSOL's `pitchamp` |
| | `gtrm_g3`, `gtrm_g6`, `gtrm_r3`, `gtrm_r6` | `GTRM_G3`, `GTRM_G6`, `GTRM_R3`, `GTRM_R6` | float | ACACENT's `t_int` (`INTGTIME`) |

Each value keeps the type the pipeline holds it in: the term in double, as
the C above computes it; the gradients, sigmas and references in float, as
`meanGradient3` and the CALALIGN columns are. The FIDPROPS names are new
suggestions, 8 characters or fewer like the periscope ones; `GRDSIG` and
`GRDREF` rather than `SIG` and `REF` so they read as the gradient term's.

**Tools**

1. **`asp_get_calib`** (`load_acis_fidcorr.c`, called from
   `asp_get_calib.c`): a new function next to `Load_Periscope_corr()`. It
   opens the CALALIGN file again, asking for the eight new columns only.
   If the open fails with `dsFINDCOLUMNERR` (a file from before N0011), it
   warns and leaves the FIDPROPS keywords unset; otherwise it copies the one
   row into the eight FIDPROPS keywords. In its own open, an older file
   never changes the periscope coefficients.
   - No ds15 tool creates FIDPROPS; they all open an existing file, which
     comes from an earlier stage (not traced here). `Load_Periscope_corr()`
     can only fill keywords the file already has, so either that stage
     writes the eight new keywords, or this function adds them.
2. **`aca_corr_fid`** (`tool_functions.c`):
   - Read the eight FIDPROPS keywords in their own step, so that missing
     ones turn off only the term (`NOCOLS`). Today a missing periscope
     keyword makes it reopen FIDPROPS without them and turn the periscope
     correction off; the new keywords must not join that open.
   - In `apply_centroid_correction()`, compute the term once (the C above)
     and subtract it from every row of every good fid slot, after the
     periscope correction.
   - Write the seven keywords and a `HISTORY` line to the ACACENT header;
     only `GTRMAPP` when there is no term.
   - Optional: a parameter to turn the term off, like `apply_pericorr`
     (`OFF`).
3. **`asp_solve`** (`ACA_Solve.cc`): it already opens ACACENT and FIDPROPS,
   and sets aspect solution keywords from its own values (`aspsol.asp_alg`).
   Read the seven keywords from ACACENT and set them on ASPSOL.
   `asp_offaxis_corr`, which then rewrites the aspect solution in place,
   keeps them: 23059's final aspect solution, put back as it was before
   `asp_offaxis_corr` (corrected columns dropped, `BOREVER` removed) with the
   seven keywords added, came out of CIAO 4.17's `asp_offaxis_corr` the same
   as the archived one, with the keywords unchanged.
4. **No change:** `asp_combine` (the merged aspect solution carries none of
   it) and `asp_offaxis_corr`.

**First tests**

- Obsid 23059 with `pcadD2020-10-01alignN0011.fits` as the CALALIGN file
  (`runasp.py --param align=...`): the ACACENT and aspect solution headers
  hold the example's seven keywords, and `scripts/compare_asol.py` against a
  run with the shipped file gives 1.0 on each axis, as the fid-shift test
  did.
- The same with the shipped `pcadD2020-07-02alignN0010.fits`: `GTRMAPP =
  'NOCOLS'`, the periscope correction as before, and the aspect solution the
  same as today's.
"""

markdown_example = """\
### Example

A made-up aspect interval with obsid 23059's DATE-OBS and mean gradients
(ACIS-S, 2020-10-27): ACACENT rows every 2.05 s for 5 minutes, good fid slots
0 to 2 and star slots 3 to 7, and OBC samples every 32.8 s with one bad sample
in the range. The PERIFIDCORR row is the example file's. The fids move by
minus the term; the stars don't move.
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
