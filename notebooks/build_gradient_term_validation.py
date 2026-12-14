"""Generate notebooks/gradient_term_validation.ipynb.

Run this script to (re)build the notebook from scratch; the notebook itself
is what gets committed and opened, this script is just how it's produced.
The residual check of astrometry_corr_gradient/gradient_term.py on the matched
sources (gradient_term_calibration_set.ecsv): the module's data against a fresh fit from the
calibration set, then the offsets left after the CALALIGN values alone and with the
gradient term, by period and over time, for the planned scheme (history
within each quarter, lagging from the release) against lagging throughout.
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent

markdown_intro = """\
# Gradient term: does it work?

The gradient term from `astrometry_corr_gradient/gradient_term.py`, checked on
the matched sources in `gradient_term_calibration_set.ecsv`, which
`gradient_term_calibration.ipynb` makes.

**The plan**

- **History:** each quarter is corrected with its own CALALIGN value and its
  own reference.
- **From the 2026 release:** each new quarter uses the previous quarter's.
  Once set, they are not revised.
- **Both parts follow this rule:** the CALALIGN value and the term's
  reference come from the same quarter.

The check compares the plan with **lagging throughout**: the previous
quarter's values everywhere.

**The CALALIGN values**

- **Before 2021-07-02:** today's CALDB.
- **From 2021-07-02:** the candidate N0011 matrices,
  `astrometry_corr_gradient/data/calalign_candidate_n0011.ecsv`, one per quarter
  and detector. They are made the old way: each quarter's median offset,
  without the term, with one constant per detector on top. They go through the
  same matrix code as the shipped CALALIGN files.
- **In-sample, like today's CALDB:** a quarter's matrix is made from all of its
  sources, including the ones it is tested on.

**How it is scored**

dr is the offset on the sky, from dz and dy together. r68 and r90 are the
radii that hold 68% and 90% of the sources, in arcsec. For dz and dy alone,
the tables give the same percentiles of |dz| and |dy|.

**What it shows**

- **The module's numbers** come back exactly from the calibration set.
- **The candidate N0011 matrices work.** Before 2021-07-02 they leave today's CALDB
  as is. From 2021Q4 on, each quarter's median is at zero, as intended.
  2021Q3's medians are 0.005" in dz and -0.013" in dy: four of its sources
  come before the first candidate matrix, which starts with the last shipped file at
  2021-07-02 12:00 (two on 2021-07-01, two that morning), so they keep today's
  CALDB.
- **The term helps in every period.** dr r68 / r90 drops from 0.353" / 0.585"
  to 0.289" / 0.481" before 2021-07-02, and from 0.585" / 0.861" to 0.385" /
  0.621" since.
- **The plan beats lagging throughout since 2021-07-02**, by 0.048" in r68 and
  0.079" in r90. Before 2021-07-02 they are within 0.012", a tie in practice.
- **The biggest difference between the plan and lagging is Safe Mode #10, in
  late 2022.** Lagging spikes there; the plan doesn't.
"""

code_setup = r"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table, vstack
from astropy.time import Time

# this checkout's package, before any installed copy
sys.path.insert(0, str(Path.cwd().parent))
sys.path.insert(1, str(Path.cwd().parent / "scripts"))
from make_candidate_n0011 import CANDIDATE_PATH, build
from update_gradient_term_data import (
    RELEASE_QUARTER,
    handoff_data,
)

from astrometry_corr_gradient import calibration, gradient_term
from astrometry_corr_gradient.calalign import (
    LAST_SHIPPED_START,
    calalign_table,
    current_caldb_matrices,
    latest_matrices,
)
from astrometry_corr_gradient.candidate_n0011 import (
    candidate_matrices,
    detector_constants,
    quarter_levels,
)
from astrometry_corr_gradient.groups import block_bootstrap_difference

AXES = gradient_term.AXES
inputs = Table.read("gradient_term_calibration_set.ecsv", format="ascii.ecsv")
dates = np.asarray(inputs["date"]).astype(str)
years = np.asarray(inputs["year"], float)
assert np.all(np.diff(years) >= 0), "the sources should be in time order"
detectors = np.asarray(inputs["detector"]).astype(str)
offsets = {
    axis_name: np.asarray(inputs[f"{axis_name}_rebased"], float) for axis_name in AXES
}
gradients = {
    name: np.asarray(inputs[name], float) for name in gradient_term.GRADIENT_MSIDS
}
quarters = gradient_term.quarter_index(dates)
export_quarter = int(
    gradient_term.quarter_index(inputs.meta["made"].removesuffix(" UTC"))[0]
)
release_quarter = gradient_term.label_index(RELEASE_QUARTER)
print(
    f"{len(inputs):,} matched sources, {dates[0][:10]} to {dates[-1][:10]},"
    f" made {inputs.meta['made']}; lagging from {RELEASE_QUARTER}"
)
"""

markdown_data = """\
## 1. The module's numbers

Remake the coefficients, sigmas, reference table and test vectors from the
calibration set, `gradient_term_calibration_set.ecsv`, and the telemetry-only
references before 2004, `data/early_references.ecsv`. They should match the
module exactly.
"""

code_data = r"""
early = Table.read(calibration.EARLY_REFERENCES_PATH, format="ascii.ecsv")
coefficients, sigmas, references, vectors = handoff_data(inputs, early_references=early)
assert coefficients == gradient_term.COEFFICIENTS
assert sigmas == gradient_term.SIGMAS
embedded = gradient_term.reference_table()
assert list(embedded["quarter"]) == list(references["quarter"])
assert list(embedded["start"]) == list(references["start"])
assert list(embedded["stop"]) == list(references["stop"])
assert list(embedded["from_quarter"]) == list(references["from_quarter"])
for name in gradient_term.GRADIENT_MSIDS:
    assert np.allclose(embedded[name], references[name], rtol=0, atol=1e-9)
assert list(gradient_term.vector_table()["obsid"]) == list(vectors["obsid"])
print(
    "the module's coefficients, sigmas, reference table and test vectors match a fresh fit from the calibration set"
)
print("coefficients (deg per K):", gradient_term.COEFFICIENTS)
print("sigmas (K):", gradient_term.SIGMAS)
"""

markdown_residuals = """\
## 2. The residuals

The offset left after the CALALIGN values, alone and with the term, by period.
A source without telemetry gets no term, as in processing.

"Better" means the difference holds up when the data are resampled in 30-day
blocks; "tie" means it doesn't.
"""

code_residuals = r'''
CUTOVER_DATE = LAST_SHIPPED_START  # candidate N0011 from the last shipped file's start
shipped = calalign_table()
reference = latest_matrices(shipped)  # what the offsets are rebased onto
times = Time(dates).cxcsec
reference_offsets = {
    axis_name: np.array([reference[detector][axis_name] for detector in detectors])
    for axis_name in AXES
}
last_complete = export_quarter - 1


def after_calalign(candidates: Table) -> dict[str, np.ndarray]:
    """The offsets if processed with today's CALDB plus the candidate N0011 matrices."""
    current_dy, current_dz = current_caldb_matrices(
        detectors, times, vstack([shipped, candidates], metadata_conflicts="silent")
    )
    current = {"dz": current_dz, "dy": current_dy}
    return {
        axis_name: offsets[axis_name]
        + (current[axis_name] - reference_offsets[axis_name])
        for axis_name in AXES
    }


# the plan: the saved candidate N0011 (own quarters before the release); lagging throughout: every quarter lags
saved = calalign_table(CANDIDATE_PATH)
fresh = build(inputs)
assert list(saved["start"]) == list(fresh["start"])
assert list(saved["detector"]) == list(fresh["detector"])
for axis_name in AXES:
    assert np.allclose(saved[axis_name], fresh[axis_name], rtol=0, atol=1e-9)
candidate_sets = {
    "plan": saved,
    "lagging throughout": candidate_matrices(
        inputs, last_complete_quarter=last_complete, lagging_from=int(quarters.min())
    ),
}
calaligns = {
    scheme: after_calalign(candidates) for scheme, candidates in candidate_sets.items()
}
print(
    f"the saved candidate N0011 ({len(saved)} matrices, {saved['start'][0]} to {saved['start'][-1]})"
    " matches a fresh build from the calibration set"
)

# before 2021-07-02 the candidate matrices change nothing: today's CALDB
before = times < Time(CUTOVER_DATE).cxcsec
for axis_name in AXES:
    today = offsets[axis_name] + np.asarray(inputs[f"{axis_name}_caldb_shift"], float)
    for by_axis in calaligns.values():
        assert np.allclose(
            by_axis[axis_name][before], today[before], rtol=0, atol=1e-9, equal_nan=True
        )
print("before 2021-07-02: today's CALDB, unchanged")

# each quarter's median is at zero once the detector constants are added back;
# the first quarter's also counts its sources from before 2021-07-02, which keep today's CALDB
first_candidate_quarter = int(gradient_term.quarter_index(CUTOVER_DATE)[0])
levels = quarter_levels(
    inputs, last_complete, gradient_term.label_index(RELEASE_QUARTER)
)
constants = detector_constants(inputs, levels)
for axis_name in AXES:
    added_back = calaligns["plan"][axis_name] + np.array(
        [constants[axis_name][detector] for detector in detectors]
    )
    medians = {
        index: float(
            np.median(added_back[(quarters == index) & np.isfinite(added_back)])
        )
        for index in range(first_candidate_quarter, last_complete + 1)
    }
    assert all(
        abs(median) < 1e-9
        for index, median in medians.items()
        if index > first_candidate_quarter
    )
    print(
        f"{axis_name}: each quarter's median is 0 from"
        f" {calibration.quarter_label(first_candidate_quarter + 1)};"
        f" {calibration.quarter_label(first_candidate_quarter)}'s is"
        f" {medians[first_candidate_quarter]:+.3f} arcsec"
    )
early = int(np.sum((quarters == first_candidate_quarter) & before))
print(
    f"({calibration.quarter_label(first_candidate_quarter)} has {early} sources from before"
    " 2021-07-02, which keep today's CALDB)"
)

_, first_rows = np.unique(np.asarray(inputs["obsid"]), return_index=True)
spans = gradient_term.reference_table()  # the module's spans, for both schemes
lagging_table = calibration.quarter_references(
    calibration.span_quarter_index(dates, spans)[first_rows],
    {name: column[first_rows] for name, column in gradients.items()},
    last_complete_quarter=last_complete,
    lagging_from=int(quarters.min()),
    spans=spans,
)
for name in gradient_term.GRADIENT_MSIDS:
    lagging_table[name] = np.round(lagging_table[name], 5)
terms = {
    "plan": gradient_term.gradient_term(dates, gradients),
    "lagging throughout": gradient_term.gradient_term(
        dates, gradients, lagging_table, gradient_term.COEFFICIENTS
    ),
}
VERSIONS = {}
for scheme in ("plan", "lagging throughout"):
    VERSIONS[f"{scheme}: CALALIGN alone"] = calaligns[scheme]
    VERSIONS[f"{scheme}: CALALIGN + term"] = {  # the term is in deg, the offsets arcsec
        axis_name: calaligns[scheme][axis_name] - 3600 * terms[scheme][axis_name]
        for axis_name in AXES
    }
for by_axis in VERSIONS.values():
    by_axis["dr"] = np.hypot(by_axis["dz"], by_axis["dy"])
scored = np.logical_and.reduce(
    [np.isfinite(by_axis["dr"]) for by_axis in VERSIONS.values()]
    + [~term["no_reference"] for term in terms.values()]
)
print(
    f"{int(scored.sum()):,} sources, {int((scored & ~terms['plan']['no_telemetry']).sum()):,} with the term"
)


def decimal_year(date: str) -> float:
    return float(Time(date).decimalyear)


CUTOVER = decimal_year(CUTOVER_DATE)
WINDOWS = [
    ("mission", -np.inf, np.inf),
    ("before 2021-07-02", -np.inf, CUTOVER),
    (
        "2006-12-10 to 2012-09-13",
        decimal_year("2006-12-10"),
        decimal_year("2012-09-13"),
    ),
    ("2013-01-19 to 2021-07-02", decimal_year("2013-01-19"), CUTOVER),
    ("since 2021-07-02", CUTOVER, np.inf),
    ("2023+", 2023.0, np.inf),
]


def score_rows(axis_names: tuple[str, ...], names: list[str]) -> Table:
    rows = []
    for axis_name in axis_names:
        for name in names:
            row = {"offset": axis_name, "correction": name}
            for window, low, high in WINDOWS:
                chosen = np.abs(
                    VERSIONS[name][axis_name][scored & (years >= low) & (years < high)]
                )
                row[window] = (
                    f"{np.percentile(chosen, 68):.3f} / {np.percentile(chosen, 90):.3f}"
                )
            rows.append(row)
    return Table(rows=rows)


print("dr: r68 / r90 (arcsec)")
score_rows(("dr",), list(VERSIONS)).pprint(max_width=-1)
print()
print("dz and dy, plan: 68th / 90th percentiles of |dz| and |dy| (arcsec)")
score_rows(("dz", "dy"), ["plan: CALALIGN alone", "plan: CALALIGN + term"]).pprint(
    max_width=-1
)
print()


def versus(name: str, reference: str) -> None:
    print(f"dr, {name} minus {reference}, paired 30-day-block bootstraps")
    for window, low, high in WINDOWS:
        both = scored & (years < high)
        verdicts = []
        for statistic, q in (("r68", 68), ("r90", 90)):
            difference, lower, upper = block_bootstrap_difference(
                np.where(both, VERSIONS[name]["dr"], np.nan),
                np.where(both, VERSIONS[reference]["dr"], np.nan),
                years,
                lambda chosen, q=q: np.percentile(np.abs(chosen), q),
                year_min=low,
            )
            verdict = "better" if upper < 0 else ("worse" if lower > 0 else "tie")
            verdicts.append(f"{statistic} {difference:+.3f} {verdict}")
        print(f"    {window}: " + "; ".join(verdicts))


versus("plan: CALALIGN + term", "plan: CALALIGN alone")
versus("plan: CALALIGN + term", "lagging throughout: CALALIGN + term")
'''

markdown_time = """\
## 3. Over time

dr r68 and r90 in 90-day windows. The vertical line is 2021-07-02; the dashed
line is the specification, 90% within 1.0".
"""

code_time = r"""
HALF_WINDOW, STEP = 45 / 365.25, 15 / 365.25
centers = np.arange(years[scored].min() + HALF_WINDOW, years.max() - HALF_WINDOW, STEP)


def running(values: np.ndarray, q: float) -> np.ndarray:
    out = np.full(len(centers), np.nan)
    for index, center in enumerate(centers):
        side = (years < CUTOVER) if center < CUTOVER else (years >= CUTOVER)
        near = scored & side & (np.abs(years - center) < HALF_WINDOW)
        if near.sum() >= 20:
            out[index] = np.percentile(values[near], q)
    return out


STYLES = {
    "plan: CALALIGN alone": ("0.35", 2.0, "-"),
    "plan: CALALIGN + term": ("#1baf7a", 2.4, "-"),
    "lagging throughout: CALALIGN + term": ("0.05", 1.3, (0, (1, 2))),
}
plt.rcParams.update({"font.size": 13})
figure, axes = plt.subplots(2, 1, figsize=(14, 8.5), sharex=True)
for axis, (statistic, q) in zip(axes, (("r68", 68), ("r90", 90)), strict=True):
    for name, (color, width, style) in STYLES.items():
        axis.plot(
            centers,
            running(VERSIONS[name]["dr"], q),
            color=color,
            linewidth=width,
            linestyle=style,
            label=name,
        )
    if statistic == "r90":
        axis.axhline(
            1.0,
            color="black",
            linewidth=1.0,
            linestyle="--",
            label='specification: 90% within 1.0"',
        )
    axis.axvline(CUTOVER, color="0.4", linewidth=1.2)
    axis.set_ylim(bottom=0)
    axis.set_ylabel(f"dr {statistic} (arcsec)")
    axis.set_title(
        f"dr {statistic} in 90-day windows", loc="left", fontsize=13, fontweight="bold"
    )
    axis.grid(color="0.93", linewidth=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.legend(loc="upper left", fontsize=11, frameon=False)
axes[-1].set_xlim(2004.0, years.max() + 0.1)
axes[-1].set_xticks(range(2004, 2027, 2), [str(year) for year in range(2004, 2027, 2)])
figure.suptitle(
    "The matched sources after the CALALIGN values, alone and with the gradient term",
    x=0.01,
    ha="left",
)
figure.tight_layout(rect=(0, 0, 1, 0.96))
figure.savefig("gradient_term_validation.png", dpi=150)
plt.show()
"""

markdown_notes = """\
## Notes

- **In-sample:** the coefficients were fit on these same sources, and the
  candidate N0011 matrices were made from them.
- **A fairer test:** leave each source out of its own quarter's median, along
  with the sources that share an observation or a catalog counterpart with it.
  The plan since 2021-07-02 is then 0.401" / 0.645" with the term, 0.016" /
  0.024" higher. Lagging throughout doesn't change. The plan still beats it in
  r68, by 0.032"; r90 is a tie.
- **2026Q4** was still filling when the calibration set was made, so it lags
  in both.
- **The 2017-09 spike** is five M30 sources about 2.5" off, with or without
  the term.
"""

nb = nbf.v4.new_notebook()
nb.cells = [
    nbf.v4.new_markdown_cell(markdown_intro),
    nbf.v4.new_code_cell(code_setup.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_data),
    nbf.v4.new_code_cell(code_data.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_residuals),
    nbf.v4.new_code_cell(code_residuals.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_time),
    nbf.v4.new_code_cell(code_time.strip("\n")),
    nbf.v4.new_markdown_cell(markdown_notes),
]

out_path = HERE / "gradient_term_validation.ipynb"
nbf.write(nb, out_path)
print(f"wrote {out_path}")
