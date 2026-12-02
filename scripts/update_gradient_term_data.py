"""Write the gradient term's data into astrometry_corr_gradient/gradient_term.py from the calibration set.

The calibration set, gradient_term_calibration_set.ecsv, is made by
gradient_term_calibration.ipynb from the astromon database.

The coefficients (fit within calendar quarters on every matched source), the
reference table (one row per calendar quarter, over its span: the quarter, or
up to an N0009 or N0010 CALALIGN start next to it; one value per observation)
and the test vectors, all made with the module's own functions, replace
everything after the module's data marker. Run it after a new export, from
anywhere:

    python scripts/update_gradient_term_data.py
"""

import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack
from cxotime import CxoTime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # this checkout's package, before any installed copy
from astrometry_corr_gradient import calibration
from astrometry_corr_gradient import gradient_term as module

MODULE_PATH = ROOT / "astrometry_corr_gradient" / "gradient_term.py"
INPUTS_PATH = ROOT / "notebooks" / "gradient_term_calibration_set.ecsv"
DATA_MARKER = "# ---- the data:"
# the first quarter processed with lagging references (the 2026 release); earlier quarters use their own
RELEASE_QUARTER = "2026Q4"
# one matched observation from each; the last one lags
TEST_QUARTERS = ("2008Q2", "2012Q3", "2016Q4", "2022Q4", "2025Q3", "2026Q4")


def significant(value: float) -> float:
    """``value`` kept to 5 significant figures, exactly as the data section writes it.

    >>> significant(0.47496 / 3600)
    0.00013193
    """
    return float(f"{value:.4e}")


def with_early_references(references: Table, early: Table) -> Table:
    """The early rows (basis "dwells") ahead of the calibration's; where both have a quarter, the calibration's.

    Raises
    ------
    ValueError
        If the early rows and the calibration's leave a quarter out, or a
        row's span does not end where the next one's starts.
    """
    first = module.label_index(str(references["quarter"][0]))
    early = Table(
        early[[module.label_index(str(label)) < first for label in early["quarter"]]]
    )
    if len(early) == 0:
        return references
    early = early[
        "quarter",
        "start",
        "stop",
        "from_quarter",
        "observations",
        *module.GRADIENT_MSIDS,
    ]
    early["basis"] = "dwells"
    combined = vstack([early, references], metadata_conflicts="silent")
    indexes = [module.label_index(str(label)) for label in combined["quarter"]]
    for before, after in pairwise(indexes):
        if after != before + 1:
            raise ValueError(
                f"no reference row for {calibration.quarter_label(before + 1)}"
            )
    for before, after in pairwise(combined):
        if CxoTime(str(before["stop"])).secs != CxoTime(str(after["start"])).secs:
            raise ValueError(
                f"{before['quarter']}'s span ends at {before['stop']},"
                f" but {after['quarter']}'s starts at {after['start']}"
            )
    return combined


def handoff_data(
    inputs: Table,
    test_quarters: tuple[str, ...] = TEST_QUARTERS,
    lagging_from: str = RELEASE_QUARTER,
    early_references: Table | None = None,
    epoch_starts=None,
) -> tuple[dict, dict, Table, Table]:
    """The coefficients, the sigmas, the reference table and the test vectors, as the module holds them.

    The coefficients (deg per K) are rounded to 5 significant figures, the
    sigmas and the references to 5 decimals, and the test vectors' terms (deg)
    are computed from those rounded values and kept to 5 significant figures.
    The sigmas are each gradient's standard deviation over the matched sources
    of the last 20 complete quarters (5 years). Quarters before ``lagging_from`` use their own
    median, later ones the previous quarter's; the export's own quarter
    (inputs.meta["made"]) was still filling, so it sets no reference.
    ``early_references`` (telemetry only, ``scripts/make_early_references.py``)
    go ahead of the calibration's rows; each row's ``basis`` says which it is.
    Each row's span comes from ``calibration.reference_spans()`` with
    ``epoch_starts`` (today's N0009 and N0010 CALALIGN starts by default).
    """
    dates = np.asarray(inputs["date"]).astype(str)
    obsids = np.asarray(inputs["obsid"])
    gradients = {
        name: np.asarray(inputs[name], float) for name in module.GRADIENT_MSIDS
    }
    quarters = module.quarter_index(dates)
    export_quarter = int(
        module.quarter_index(inputs.meta["made"].removesuffix(" UTC"))[0]
    )
    fitted, fitted_sigmas, references = calibration.solve(
        inputs,
        last_complete_quarter=export_quarter - 1,
        lagging_from=module.label_index(lagging_from),
        epoch_starts=epoch_starts,
    )
    coefficients = {
        axis_name: {name: significant(k) for name, k in by_gradient.items()}
        for axis_name, by_gradient in fitted.items()
    }
    sigmas = {name: round(sigma, 5) for name, sigma in fitted_sigmas.items()}
    references["basis"] = "matched"
    if early_references is not None:
        references = with_early_references(references, early_references)
    for name in module.GRADIENT_MSIDS:
        references[name] = np.round(references[name], 5)
    both = np.all([np.isfinite(column) for column in gradients.values()], axis=0)

    # one observation from each test quarter, then one without telemetry
    rows = [
        int(np.flatnonzero(both & (quarters == module.label_index(label)))[0])
        for label in test_quarters
    ]
    rows.append(int(np.flatnonzero(~both)[0]))
    vectors = Table(
        {
            "obsid": obsids[rows],
            "date": dates[rows],
            **{
                name: np.round(gradients[name][rows], 5)
                for name in module.GRADIENT_MSIDS
            },
        }
    )
    term = module.gradient_term(
        vectors["date"],
        {name: vectors[name] for name in module.GRADIENT_MSIDS},
        references,
        coefficients,
    )
    for axis_name in module.AXES:
        vectors[axis_name] = [significant(value) for value in term[axis_name]]
    vectors["no_term"] = np.where(
        term["no_telemetry"],
        "no telemetry",
        np.where(term["no_reference"], "no table row", "-"),
    )
    return coefficients, sigmas, references, vectors


def data_block(
    coefficients: dict,
    sigmas: dict,
    references: Table,
    vectors: Table,
    provenance: str,
) -> str:
    """The module's data section, as Python source."""
    coefficient_lines = [
        f'    "{axis_name}": {{'
        + ", ".join(
            f'"{name}": {by_gradient[name]:.4e}' for name in module.GRADIENT_MSIDS
        )
        + "},"
        for axis_name, by_gradient in coefficients.items()
    ]
    reference_lines = [
        f"{row['quarter']},{row['start']},{row['stop']},{row['from_quarter']},{row['observations']},"
        f"{row['OOBAGRD3']:.5f},{row['OOBAGRD6']:.5f},{row['basis']}"
        for row in references
    ]
    vector_lines = [
        f"{row['obsid']},{row['date']},{row['OOBAGRD3']:.5f},{row['OOBAGRD6']:.5f},"
        f"{row['dz']:.4e},{row['dy']:.4e},{row['no_term']}"
        for row in vectors
    ]
    return "\n".join(
        [
            f"{DATA_MARKER} written by scripts/update_gradient_term_data.py, not by hand ----",
            f"# {provenance}",
            "",
            "COEFFICIENTS = {  # deg per K of each gradient, as CALALIGN's PERIFIDCORR",
            *coefficient_lines,
            "}",
            "",
            "SIGMAS = {  # K: each gradient's standard deviation over the last 5 years (20 complete quarters)",
            *[f'    "{name}": {sigmas[name]},' for name in module.GRADIENT_MSIDS],
            "}",
            "",
            "# observations from start to stop (UTC) use the row: each gradient's median (K) over from_quarter's",
            "# span's observations: its own for history, the previous quarter's from the release on. Spans are",
            "# calendar quarters, but for the boundaries moved to N0009 and N0010 CALALIGN starts.",
            "# basis: matched, over observations with matched sources (the calibration, from 2004); dwells,",
            "# over every kadi dwell, from telemetry alone (before the calibration starts)",
            'REFERENCE_CSV = """\\',
            "quarter,start,stop,from_quarter,observations,OOBAGRD3,OOBAGRD6,basis",
            *reference_lines,
            '"""',
            "",
            "# matched observations, their gradients (K) and the dz and dy terms they get (deg); the last",
            "# one gets no term",
            'TEST_VECTOR_CSV = """\\',
            "obsid,date,OOBAGRD3,OOBAGRD6,dz,dy,no_term",
            *vector_lines,
            '"""',
            "",
        ]
    )


def main() -> None:
    inputs = Table.read(INPUTS_PATH, format="ascii.ecsv")
    early = (
        Table.read(calibration.EARLY_REFERENCES_PATH, format="ascii.ecsv")
        if calibration.EARLY_REFERENCES_PATH.exists()
        else None
    )
    coefficients, sigmas, references, vectors = handoff_data(
        inputs, early_references=early
    )
    provenance = (
        f"from gradient_term_calibration_set.ecsv, made {inputs.meta['made']}, astromon database"
        f" {inputs.meta['database'].split('/')[-1]}"
    )
    source = MODULE_PATH.read_text()
    marker = source.index(DATA_MARKER)
    MODULE_PATH.write_text(
        source[:marker]
        + data_block(coefficients, sigmas, references, vectors, provenance)
    )
    print(
        f"wrote {len(references)} quarters ({references['quarter'][0]} to {references['quarter'][-1]})"
    )
    print(f"and {len(vectors)} test vectors into {MODULE_PATH}")
    print("coefficients (deg per K):", coefficients)
    print("sigmas (K):", sigmas)


if __name__ == "__main__":
    main()
