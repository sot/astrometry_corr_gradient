"""Generate notebooks/gradient_term_calibration.ipynb.

Run this script to (re)build the notebook from scratch; the notebook itself
is what gets committed and opened, this script is just how it's produced.
The gradient term's calibration from an astromon database, with the steps in
astrometry_corr_gradient/calibration.py: the matched sources, the dwells, the
calibration set and the solve; then checks against the previous calibration
set and the numbers in astrometry_corr_gradient/gradient_term.py.
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent

markdown_intro = """\
# Gradient term: calibration from the astromon database

From an astromon database to the gradient term's numbers. The code is in
`astrometry_corr_gradient/calibration.py`, one function per step:

1. **Matched sources:** the X-ray to catalog cross matches, rebased onto each
   detector's latest CALALIGN matrix. Cuts: astromon's match cuts, the
   calibration catalogs, a few excluded targets and observations, SIM-Z within
   4 mm of nominal, and 2004 on.
2. **Dwells:** each observation's dwell, from the end of its maneuver to the
   start of the next, from kadi.
3. **Calibration set:** one row per source, with OOBAGRD3 and OOBAGRD6
   averaged over each dwell.
4. **Solve:** the coefficients, sigmas and reference table.
5. **The numbers:** the coefficients in both forms, why each span has a
   reference (the drift it removes), and the reference table.

The only setting is `DATABASE`, the astromon database, which is read and never
written. The CALALIGN matrices are this repo's copy. The telemetry comes from
cheta, with telemetry in safing intervals (from kadi and cheta) masked. Both
are cached in `cache/`, so a rerun fetches only what is new.

The calibration set is saved as `gradient_term_calibration_set.ecsv`;
`python scripts/update_gradient_term_data.py` then writes the numbers into
the module.
"""

code_setup = r"""
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.table import Table
from astropy.time import Time
from IPython.display import Markdown, display

os.environ.setdefault("SKA", "/Users/jean/ska")
# this checkout's package and scripts, before any installed copy
sys.path.insert(0, str(Path.cwd().parent))
sys.path.insert(1, str(Path.cwd().parent / "scripts"))
from update_gradient_term_data import RELEASE_QUARTER

from astrometry_corr_gradient import calibration, gradient_term

DATABASE = "/Users/jean/git/astrometry_scratch_20260929/median_bins_telemetry/snapshots/astromon_gaussian_redo_20261122_2132.h5"
CACHE_DIR = Path.cwd().parent / "cache"
CALIBRATION_PATH = Path("gradient_term_calibration_set.ecsv")
START = "2004:001"
STOP = (
    Time.now() + 5 * u.day
).yday  # a few days past now, so the newest observations are covered
print(f"database: {DATABASE}")
print(f"cache: {CACHE_DIR}")
"""

markdown_matches = """\
## 1. Matched sources
"""

code_matches = r"""
matches = calibration.matched_sources(DATABASE)
print(f"{len(matches):,} matched sources from {calibration.FIRST_YEAR} on")
print(
    "rebased onto:",
    {
        detector: row["start"]
        for detector, row in matches.meta["calalign_reference"].items()
    },
)
"""

markdown_dwells = """\
## 2. Dwells
"""

code_dwells = r"""
windows = calibration.dwell_windows(START, STOP)
print(f"{len(windows):,} observations with one dwell, {START} to {STOP[:8]}")
"""

markdown_set = """\
## 3. Calibration set
"""

code_set = r"""
series = {
    name: calibration.gradient_series(name, START, STOP, CACHE_DIR)
    for name in gradient_term.GRADIENT_MSIDS
}
bad_intervals = calibration.bad_intervals(
    START, STOP, CACHE_DIR / "bad_telemetry_intervals.ecsv"
)
calibration_table = calibration.calibration_set(matches, windows, series, bad_intervals)
print(
    f"{len(calibration_table):,} sources in {len(np.unique(calibration_table['obsid'])):,} observations,"
    f" {calibration_table['date'][0][:10]} to {calibration_table['date'][-1][:10]}"
)
print(
    ", ".join(
        f"{detector} {int((calibration_table['detector'] == detector).sum()):,}"
        for detector in np.unique(calibration_table["detector"])
    )
)
calibration_table[:5].pprint(max_width=-1)
"""

markdown_previous = """\
## 3a. Check against the previous calibration set

The calibration set saved last time, if there is one: which sources came or
went, and whether the common ones changed. A new database adds sources; the
same database should give the same set.
"""

code_previous = r"""
if CALIBRATION_PATH.exists():
    previous = Table.read(CALIBRATION_PATH, format="ascii.ecsv")
    print(f"previous: {len(previous):,} sources, made {previous.meta.get('made')}")

    def keys(table: Table) -> list[tuple]:
        return [
            (int(row["obsid"]), str(row["date"]), round(float(row["dz_rebased"]), 6))
            for row in table
        ]

    new_keys, old_keys = keys(calibration_table), keys(previous)
    print(
        f"new: {len(set(new_keys) - set(old_keys))}, gone: {len(set(old_keys) - set(new_keys))}"
    )
    position = {key: index for index, key in enumerate(old_keys)}
    common = [
        (index, position[key]) for index, key in enumerate(new_keys) if key in position
    ]
    if common:
        here, there = (np.array(indexes) for indexes in zip(*common, strict=True))
        for name in ("dz_rebased", "dy_rebased", "OOBAGRD3", "OOBAGRD6"):
            now, before = (
                np.asarray(calibration_table[name], float)[here],
                np.asarray(previous[name], float)[there],
            )
            finite = np.isfinite(now) & np.isfinite(before)
            largest = (
                float(np.max(np.abs(now[finite] - before[finite])))
                if finite.any()
                else 0.0
            )
            same_missing = np.array_equal(np.isnan(now), np.isnan(before))
            print(
                f"{name}: {len(common):,} common sources, largest change {largest:.2e}, same missing values: {same_missing}"
            )
else:
    print("no previous calibration set")
"""

markdown_save = """\
## 3b. Save

The calibration set, with where it came from in its header.
"""

code_save = r"""
def git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], capture_output=True, text=True, check=True
    ).stdout.strip()


changed = git("status", "--porcelain", "--", "..")
calibration_table.meta.update(
    {
        "description": "the gradient term's calibration set, one row per matched source (gradient_term_calibration.ipynb)",
        "made": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "database": str(DATABASE),
        "telemetry_last_sample": {
            name: Time(series[name][0][-1], format="cxcsec").iso[:16]
            for name in gradient_term.GRADIENT_MSIDS
        },
        "dwells": f"kadi maneuvers {START} to {STOP}",
        "git_commit": git("rev-parse", "HEAD"),
        "git_changes": changed.splitlines() if changed else "none",
    }
)
calibration_table.write(CALIBRATION_PATH, format="ascii.ecsv", overwrite=True)
reread = Table.read(CALIBRATION_PATH, format="ascii.ecsv")
for name in calibration_table.colnames:
    written, read_back = np.asarray(calibration_table[name]), np.asarray(reread[name])
    if written.dtype.kind == "f":
        assert np.array_equal(written, read_back, equal_nan=True), name
    else:
        assert list(written) == list(read_back), name
print(
    f"wrote {CALIBRATION_PATH}: {len(reread):,} sources, {len(reread.colnames)} columns; it reads back the same"
)
"""

markdown_solve = """\
## 4. Solve, and compare with the module

The term on each axis is `c3 * (OOBAGRD3 - ref3) + c6 * (OOBAGRD6 - ref6)`.

- **Coefficients** c3 and c6, per axis (`calibration.fit_coefficients()`):
  fit within calendar quarters. Each quarter's mean is taken out of the
  rebased offset and of both gradients, then one least-squares fit with no
  intercept, over every source with both gradients. So they follow how the
  offsets move with the gradients inside a quarter (weeks to months), not the
  slow drift over the years. Fit in arcsec per K, given in deg per K, as the
  periscope correction's coefficients.
- **Sigmas** s3 and s6 (`calibration.recent_sigma()`): each gradient's
  standard deviation over the sources of the last 5 years (20 complete
  quarters). They only scale the per-sigma form CALALIGN stores (section 5)
  and cancel in the term.
- **References** ref3 and ref6 (`calibration.quarter_references()`): each
  gradient's median over a span's observations, one value per observation,
  since an observation's sources share its gradients. Each span is its
  calendar quarter, except that a boundary moves to an N0009 or N0010
  CALALIGN start inside a quarter (`calibration.reference_spans()`); the
  coefficients and sigmas keep calendar quarters. History uses each span's
  own medians; from the release quarter on, the previous quarter's. The
  quarter still filling uses the previous quarter's too.
"""

code_solve = r"""
last_complete_quarter = int(gradient_term.quarter_index(Time.now())[0]) - 1
coefficients, sigmas, references = calibration.solve(
    calibration_table,
    last_complete_quarter=last_complete_quarter,
    lagging_from=gradient_term.label_index(RELEASE_QUARTER),
)
rows = []
for axis_name in gradient_term.AXES:
    for name in gradient_term.GRADIENT_MSIDS:
        rows.append(
            {
                "axis": axis_name,
                "gradient": name,
                "c now (deg per K)": f"{coefficients[axis_name][name]:.4e}",
                "c in the module": f"{gradient_term.COEFFICIENTS[axis_name][name]:.4e}",
                "s now (K)": round(sigmas[name], 5),
                "s in the module": gradient_term.SIGMAS[name],
            }
        )
Table(rows=rows).pprint(max_width=-1)
embedded = gradient_term.reference_table()
print(
    f"reference table: {len(references)} quarters now ({references['quarter'][0]} to {references['quarter'][-1]}),"
    f" {len(embedded)} in the module"
)
common_quarters = sorted(set(references["quarter"]) & set(embedded["quarter"]))
for name in gradient_term.GRADIENT_MSIDS:
    now = np.array(
        [
            references[name][list(references["quarter"]).index(q)]
            for q in common_quarters
        ]
    )
    module = np.array(
        [embedded[name][list(embedded["quarter"]).index(q)] for q in common_quarters]
    )
    print(
        f"{name}: largest difference over {len(common_quarters)} quarters {np.max(np.abs(now - module)):.1e} K"
    )
"""

markdown_numbers = """\
## 5. The numbers

The module's numbers (`gradient_term.py`), which section 4 compares with this
fit: the coefficients in both forms, why each span has a reference, and the
reference table.

### 5a. Coefficients

Two ways to write the same term:

- **Per K:** `term = c3 * (OOBAGRD3 - ref3) + c6 * (OOBAGRD6 - ref6)`
- **Per sigma:** `term = k3 * (OOBAGRD3 - ref3) / s3 + k6 * (OOBAGRD6 - ref6) / s6`

**k** = c x s is the degrees for a one-sigma move (also shown in arcsec), so
the two gradients compare directly. The sigmas cancel: they change k, never
the term.

CALALIGN's PERIFIDCORR holds the per-sigma form: `GRAD_Y_OOBAGRD3`,
`GRAD_Y_OOBAGRD6`, `GRAD_Z_OOBAGRD3` and `GRAD_Z_OOBAGRD6` are k,
`SIG_OOBAGRD3` and `SIG_OOBAGRD6` are s, and `REF_OOBAGRD3` and
`REF_OOBAGRD6` the span's references (`caldb_files.perifidcorr_row()`). k
and s stay the same in every file until the coefficients are refit.
"""

code_coefficients = r"""
per_sigma = gradient_term.coefficients_per_sigma()
header = "| axis | gradient | c (deg per K) | s (K) | k (deg per sigma) | k (arcsec per sigma) |"
table_rows = [
    f"| {axis_name} | {name} | {gradient_term.COEFFICIENTS[axis_name][name]:.4e}"
    f" | {gradient_term.SIGMAS[name]} | {per_sigma[axis_name][name]:.3e}"
    f" | {3600 * per_sigma[axis_name][name]:.4f} |"
    for axis_name in gradient_term.AXES
    for name in gradient_term.GRADIENT_MSIDS
]
display(Markdown("\n".join([header, "|---|---|---|---|---|---|", *table_rows])))
"""

markdown_drift = """\
### 5b. Why the references: removing the drift

With fixed coefficients for the whole mission, `c3 * OOBAGRD3 + c6 * OOBAGRD6`
drifts over the mission, because the gradients drift: OOBAGRD3 from about
0.85 K in 2004 to about -0.35 K now, and OOBAGRD6 from about 0.04 K to 0.14 K.
That comes to about 3" in dy and 2" in dz since 2004 (first table below). The
term should not take out that slow drift; CALALIGN's matrices handle the slow
changes in the offsets. The coefficients were fit within each quarter, so
they only describe how the offsets follow the gradients over weeks to months.

The references remove the drift. Each span's reference is the median of each
gradient over its observations, and the term is measured from it. This takes
out the term's typical value in each span, so over a span's own observations
the term's median is close to zero (second table below). It is not exactly
zero, because the medians are taken of each gradient, not of the term. The
term then removes only how each observation differs from the span's typical
one, which narrows the scatter; each span's median offset stays where
CALALIGN puts it.

Past spans use their own observations. A new quarter's observations are
processed before the quarter is over, so from the release on each new quarter
uses the previous quarter's medians: the table gains a row, and the CALDB a
CALALIGN file, each quarter. Over such a span the term's median need not be
near zero; the quarter still filling, which uses the previous quarter's
references already, is shown separately below.

The drift the references remove: the term at each quarter's typical
gradients, `c3 * ref3 + c6 * ref6`, every second year:
"""

code_drift = r"""
module_references = gradient_term.reference_table()
drift = module_references["quarter", "OOBAGRD3", "OOBAGRD6"]
for axis_name in gradient_term.AXES:
    drift[f"{axis_name} drift"] = np.round(
        3600  # deg to arcsec
        * sum(
            gradient_term.COEFFICIENTS[axis_name][name]
            * np.asarray(module_references[name], float)
            for name in gradient_term.GRADIENT_MSIDS
        ),
        2,
    )
    drift[f"{axis_name} drift"].unit = "arcsec"
every_second_year = sorted(set(range(0, len(drift), 8)) | {len(drift) - 1})
drift[every_second_year].pprint(max_width=-1)
"""

code_span_medians = r"""
# the term's median over each span's observations (one value per observation),
# for the spans made from matched sources
_, first_rows = np.unique(np.asarray(calibration_table["obsid"]), return_index=True)
observations = calibration_table[np.sort(first_rows)]
observation_gradients = {
    name: np.asarray(observations[name], float) for name in gradient_term.GRADIENT_MSIDS
}
observation_terms = gradient_term.gradient_term(
    observations["date"], observation_gradients
)
span_rows = gradient_term.reference_rows(observations["date"], module_references)
usable = (span_rows >= 0) & ~observation_terms["no_telemetry"]
spans = []
for row in np.unique(span_rows[usable]):
    if module_references["basis"][row] != "matched":
        continue
    in_span = usable & (span_rows == row)
    spans.append(
        {
            "quarter": str(module_references["quarter"][row]),
            "references from": str(module_references["from_quarter"][row]),
            "observations": int(in_span.sum()),
            "dy median": 3600 * float(np.median(observation_terms["dy"][in_span])),
            "dz median": 3600 * float(np.median(observation_terms["dz"][in_span])),
        }
    )
spans = Table(rows=spans)
own = spans["quarter"] == spans["references from"]
for axis_name in ("dy", "dz"):
    size = np.abs(spans[f"{axis_name} median"][own])
    print(
        f"{axis_name}: over {int(own.sum())} spans' own observations, the term's median is"
        f' typically {np.median(size):.4f}" (median of its size), at most {np.max(size):.3f}"'
    )
for name in ("dy median", "dz median"):
    spans[name].format = "+.3f"
    spans[name].unit = "arcsec"
print()
print("spans that use another quarter's references:")
spans[~own].pprint(max_width=-1)
"""

markdown_references = """\
### 5c. Reference table

One row per calendar quarter. Observations from its `start` to its `stop`
(UTC) use its OOBAGRD3 and OOBAGRD6, in K, as ref3 and ref6. The span is the
quarter, except that a boundary moves to an N0009 or N0010 CALALIGN start
inside a quarter: 2003Q3 starts on 2003-06-09, 2007Q1 on 2006-12-10, 2012Q4
on 2012-09-13, 2013Q1 on 2013-01-19, and each third quarter from 2013 to 2021
on July 2, when that year's CALALIGN file starts. Each row goes into the
CALALIGN files that start in its span (`REF_OOBAGRD3`, `REF_OOBAGRD6`): one
file, or more in the early years, where a shipped file starts inside the span.
`from_quarter` is the quarter whose observations made the row; `observations`
is how many. `basis` is `matched` for rows from observations with matched
sources (2004 on) and `dwells` for rows from every dwell's telemetry (1999Q3
to 2003Q4, `scripts/make_early_references.py`).
"""

code_references = r"""
module_references.pprint(max_lines=-1, max_width=-1)
"""

markdown_notes = """\
## Notes

- **To make new numbers:** point `DATABASE` at a newer database and rerun,
  then `python scripts/update_gradient_term_data.py` and
  `python scripts/make_mock_n0011.py`.
- **A new CALALIGN file:** `python scripts/update_calalign_table.py
  /path/to/calalign` rewrites the repo's copy of the matrices.
- **Not here yet:**
  - averaging the gradients over each observation's GTI span instead of its
    dwell;
  - a check of the 1999Q3 to 2003Q4 references against X-ray positions.
    Those rows come from telemetry alone (`scripts/make_early_references.py`;
    the module adds them ahead of this calibration's). astromon has about
    1,080 matched sources in 2000-2003 and no observations before
    2000-01-31.
"""

nb = nbf.v4.new_notebook()
nb.cells = [
    nbf.v4.new_markdown_cell(markdown_intro),
    nbf.v4.new_code_cell(code_setup.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_matches),
    nbf.v4.new_code_cell(code_matches.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_dwells),
    nbf.v4.new_code_cell(code_dwells.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_set),
    nbf.v4.new_code_cell(code_set.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_previous),
    nbf.v4.new_code_cell(code_previous.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_save),
    nbf.v4.new_code_cell(code_save.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_solve),
    nbf.v4.new_code_cell(code_solve.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_numbers),
    nbf.v4.new_code_cell(code_coefficients.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_drift),
    nbf.v4.new_code_cell(code_drift.strip("\n")),
    nbf.v4.new_code_cell(code_span_medians.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_references),
    nbf.v4.new_code_cell(code_references.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_notes),
]

out_path = HERE / "gradient_term_calibration.ipynb"
nbf.write(nb, out_path)
print(f"wrote {out_path}")
