"""CALALIGN files with the gradient term: one file per reference span, the term in PERIFIDCORR.

Made from the shipped CALALIGN files (a folder of them, as in the CALDB) and
this package's numbers:

- **Files and times.** Every shipped file's start (CVSD0001) up to
  ``quarterly_from``, and every reference row's start: the calendar quarters,
  but for the boundaries moved to an N0009 or N0010 start (see
  ``gradient_term``). So each file lies in one reference row's span, and each
  shipped matrix stays in force over exactly the same times as before.
- **CALALIGN.** Before ``quarterly_from``, the shipped matrices, unchanged.
  From it, the quarterly matrices: each detector's ACA_MISALIGN with that
  quarter's dy and dz (``data/calalign_candidate_n0011.ecsv``) and the shipped
  matrix's roll, and FTS_MISALIGN turned the other way so that
  ``ACA_MISALIGN @ ACA_SC_ALIGN @ FTS_MISALIGN`` (the fid alignment asp_solve
  fits with) stays the shipped one (``compensating_fts_misalign()``). So the
  update moves the attitude only, as every shipped update did.
- **PERIFIDCORR.** Still one row (asp_get_calib reads the first): its four
  periscope coefficients unchanged (now with their unit, deg/K, as the ECR
  gives it) and the gradient term in its normalized form, for the file's
  reference row::

      term_y = GRAD_Y_OOBAGRD3 * (G3 - REF_OOBAGRD3) / SIG_OOBAGRD3
               + GRAD_Y_OOBAGRD6 * (G6 - REF_OOBAGRD6) / SIG_OOBAGRD6

  and likewise term_z, in degrees, subtracted from ang_y_sm and ang_z_sm
  (``term_from_perifidcorr()``). GRAD_* (deg per sigma) are k = c x s; SIG_*
  and REF_* are in K; all 4-byte floats, as the periscope columns. Column
  names are placeholders until CXC's conventions settle them. Which row and
  quarter the references come from is in the HISTORY, not in the table.
- **Headers.** CVSD0001 and CVST0001 (wherever the shipped file has them, and
  always on CALALIGN); TSTART and TSTOP as the shipped files count them
  (``header_seconds()``), TSTOP 1 s before the next file's start, or before
  the end of its reference span for the last file; DATE to when it was made,
  HISTORY lines, and checksums computed as each file is written. The CALDB
  lookup goes by CVSD0001; TSTART and TSTOP are for people.

Nothing here writes into a CALDB: ``write_file_set()`` writes the files and a
manifest to a folder of their own. Needs the Quaternion package for the
matrices.
"""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from cxotime import CxoTime

from astrometry_corr_gradient.calalign import LAST_SHIPPED_START
from astrometry_corr_gradient.calibration import quarter_label
from astrometry_corr_gradient.gradient_term import (
    GRADIENT_MSIDS,
    quarter_index,
    reference_rows,
)

VERSION = "N0011"
QUARTERLY_FROM = LAST_SHIPPED_START  # where the quarterly matrices start
# the shipped files' TSTART and TSTOP count seconds from here in whole UTC days
HEADER_TIME_ZERO = datetime(1998, 1, 1, tzinfo=UTC)
AXIS_LETTER = {"dy": "Y", "dz": "Z"}  # dy goes with ang_y_sm, dz with ang_z_sm
GRADIENT_COLUMNS = {
    (axis_name, name): f"GRAD_{AXIS_LETTER[axis_name]}_{name}"
    for axis_name in ("dy", "dz")
    for name in GRADIENT_MSIDS
}
PERISCOPE_COLUMNS = (
    "PERI_Y_OOBAGRD3",
    "PERI_Y_OOBAGRD6",
    "PERI_Z_OOBAGRD3",
    "PERI_Z_OOBAGRD6",
)


def misalign_matrix(dy: float, dz: float, roll: float) -> np.ndarray:
    """An ACA misalignment matrix with yaw ``dy`` and minus pitch ``dz`` (arcsec) and ``roll`` (deg).

    The inverse of ``misalign_offsets()``; dy and dz as astromon's ``get_offsets``
    reads them.
    """
    from Quaternion import Quat

    return np.asarray(Quat(equatorial=[dy / 3600, dz / 3600, roll]).transform)


def misalign_offsets(matrix: np.ndarray) -> tuple[float, float, float]:
    """dy, dz (arcsec: yaw and minus pitch) and roll (deg) of an ACA misalignment matrix."""
    from Quaternion import Quat

    quaternion = Quat(transform=np.asarray(matrix, float))
    return (
        float(quaternion.yaw * 3600),
        float(-quaternion.pitch * 3600),
        float(quaternion.roll),
    )


def compensating_fts_misalign(
    new_aca_misalign: np.ndarray,
    aca_misalign: np.ndarray,
    aca_sc_align: np.ndarray,
    fts_misalign: np.ndarray,
) -> np.ndarray:
    """The FTS_MISALIGN that goes with a new ACA_MISALIGN, keeping the fid alignment as it was.

    asp_solve fits the fid lights with ``ACA_MISALIGN @ ACA_SC_ALIGN @
    FTS_MISALIGN`` (fid frame to ACA frame) and turns the ACA attitude into the
    spacecraft's with ACA_MISALIGN and ACA_SC_ALIGN alone. Keeping that product
    means an alignment update moves the attitude and leaves the fid solution
    (dy, dz, dtheta) alone; every shipped CALALIGN update keeps it, as astromon's
    ``set_calalign_offsets.py`` does. The matrices are rotations, so each
    transpose is its inverse.

    >>> turn = misalign_matrix(0.3, -0.2, 0.0)
    >>> fts = compensating_fts_misalign(turn, np.eye(3), np.eye(3), np.eye(3))
    >>> bool(np.allclose(turn @ fts, np.eye(3), rtol=0, atol=1e-15))
    True
    """
    fid_alignment = aca_misalign @ aca_sc_align @ fts_misalign
    return aca_sc_align.T @ new_aca_misalign.T @ fid_alignment


def shipped_epochs(folder: str | Path) -> Table:
    """The shipped CALALIGN files in ``folder``, in time order: each file's path and start (CVSD0001).

    Raises
    ------
    ValueError
        If the folder has no CALALIGN files, or two share a start.
    """
    rows = []
    for path in sorted(Path(folder).glob("pcadD*align*.fits")):
        with fits.open(path) as hdus:
            rows.append(
                {"path": path, "start": str(hdus["CALALIGN"].header["CVSD0001"])}
            )
    if not rows:
        raise ValueError(f"no CALALIGN files in {folder}")
    rows.sort(key=lambda row: CxoTime(row["start"]).secs)
    starts = [row["start"] for row in rows]
    if len(set(starts)) != len(starts):
        raise ValueError(f"two CALALIGN files in {folder} share a start")
    table = Table({"path": np.array([row["path"] for row in rows], dtype=object)})
    table["start"] = starts
    return table


def file_plan(epochs: Table, spans: Table, quarterly_from: str) -> Table:
    """Every file of the set: its start and stop, reference row, shipped template, and where its matrices come from.

    Starts are the shipped epochs' up to ``quarterly_from`` and every span's
    start after the first epoch, through the last span; ``spans`` is the
    reference table, or any table with its quarter, start and stop. Each file
    takes the row whose span holds its start. The template is the shipped file
    in force at the start; ``matrix`` is ``shipped`` before ``quarterly_from``
    and ``quarterly`` from it. The last file has no stop.

    Raises
    ------
    ValueError
        If a file starts outside every span, or two files would share a name.
    """
    quarterly_secs = CxoTime(quarterly_from).secs
    epoch_secs = np.array([CxoTime(str(start)).secs for start in epochs["start"]])
    by_secs = {  # one start per instant, the shipped spelling first
        float(secs): str(start)
        for start, secs in zip(epochs["start"], epoch_secs, strict=True)
        if secs <= quarterly_secs
    }
    for start in spans["start"]:
        secs = float(CxoTime(str(start)).secs)
        if secs > epoch_secs[0]:
            by_secs.setdefault(secs, str(start))
    ordered = [by_secs[secs] for secs in sorted(by_secs)]
    rows_of = reference_rows(ordered, spans)
    outside = [start for start, row in zip(ordered, rows_of, strict=True) if row < 0]
    if outside:
        raise ValueError(f"files starting {outside} are outside the reference spans")
    rows = []
    for position, start in enumerate(ordered):
        secs = CxoTime(start).secs
        in_force = int(np.flatnonzero(epoch_secs <= secs)[-1])
        rows.append(
            {
                "file": f"pcadD{start[:10]}align{VERSION}.fits",
                "start": start,
                "stop": ordered[position + 1] if position + 1 < len(ordered) else "",
                "quarter": str(spans["quarter"][rows_of[position]]),
                "matrix": "quarterly" if secs >= quarterly_secs else "shipped",
            }
        )
        rows[-1]["template"] = epochs["path"][in_force]
    table = Table(
        rows=[{key: row[key] for key in row if key != "template"} for row in rows]
    )
    table["template"] = np.array([row["template"] for row in rows], dtype=object)
    if len(set(table["file"])) != len(table):
        raise ValueError("two files of the set would share a name")
    return table


def perifidcorr_row(
    periscope: dict, coefficients: dict, sigmas: dict, reference: Table.Row | dict
) -> dict:
    """PERIFIDCORR's one row: the periscope coefficients, then the gradient term for the reference row's quarter.

    ``coefficients`` are c (deg per K) by axis and gradient, ``sigmas`` (K) by
    gradient; the row stores k = c x s. ``reference`` is the file's row of the
    reference table, the one whose span holds the file.
    """
    row = {name: periscope[name] for name in PERISCOPE_COLUMNS}
    for (axis_name, name), column in GRADIENT_COLUMNS.items():
        row[column] = float(coefficients[axis_name][name]) * float(sigmas[name])
    for name in GRADIENT_MSIDS:
        row[f"SIG_{name}"] = float(sigmas[name])
    for name in GRADIENT_MSIDS:
        row[f"REF_{name}"] = float(reference[name])
    return row


def term_from_perifidcorr(row, gradients: dict) -> tuple[float, float]:
    """The gradient term (deg) from a PERIFIDCORR row, as aca_corr_fid would compute it: (term_y, term_z).

    ``gradients``: the observation's mean OOBAGRD3 and OOBAGRD6 (K).
    """
    terms = []
    for axis_name in ("dy", "dz"):
        terms.append(
            sum(
                float(row[GRADIENT_COLUMNS[(axis_name, name)]])
                * (float(gradients[name]) - float(row[f"REF_{name}"]))
                / float(row[f"SIG_{name}"])
                for name in GRADIENT_MSIDS
            )
        )
    return terms[0], terms[1]


def perifidcorr_hdu(template: fits.BinTableHDU, row: dict) -> fits.BinTableHDU:
    """The new PERIFIDCORR extension: the template's keywords, the periscope columns as shipped, then the new ones."""
    columns = [
        fits.Column(
            name=name,
            format=template.columns[name].format,
            unit="deg/K",
            array=np.array([row[name]], template.data[name].dtype),
        )
        for name in PERISCOPE_COLUMNS
    ]
    columns += [
        fits.Column(
            name=column, format="E", unit="deg", array=np.float32([row[column]])
        )
        for column in GRADIENT_COLUMNS.values()
    ]
    columns += [
        fits.Column(
            name=f"{prefix}_{name}",
            format="E",
            unit="K",
            array=np.float32([row[f"{prefix}_{name}"]]),
        )
        for prefix in ("SIG", "REF")
        for name in GRADIENT_MSIDS
    ]
    hdu = fits.BinTableHDU.from_columns(columns, name="PERIFIDCORR")
    structural = (
        "XTENSION",
        "BITPIX",
        "NAXIS",
        "PCOUNT",
        "GCOUNT",
        "TFIELDS",
        "EXTNAME",
        "CHECKSUM",
        "DATASUM",
    )
    for card in template.header.cards:
        keyword = card.keyword
        if (
            keyword.startswith(("TTYPE", "TFORM", "TUNIT", "TDIM", "NAXIS"))
            or keyword in structural
        ):
            continue
        if keyword == "HISTORY":
            hdu.header.add_history(card.value)
        elif keyword == "COMMENT":
            hdu.header.add_comment(card.value)
        else:
            hdu.header[keyword] = (card.value, card.comment)
    return hdu


def header_seconds(date: str) -> float:
    """A UTC date (ISO) as the shipped CALALIGN files' TSTART and TSTOP count it: seconds from 1998-01-01 in whole days.

    No leap seconds and no TT offset, unlike CXC seconds.

    >>> header_seconds("2020-07-02T00:00:00")  # pcadD2020-07-02alignN0010.fits's TSTART
    710035200.0
    """
    moment = datetime.fromisoformat(date).replace(
        tzinfo=UTC
    )  # python counts no leap seconds
    return (moment - HEADER_TIME_ZERO).total_seconds()


def reference_for(references: Table, quarter: str) -> Table.Row:
    """The reference table's row for ``quarter``.

    Raises
    ------
    ValueError
        If the table has no row for it.
    """
    rows = np.flatnonzero(np.asarray(references["quarter"]).astype(str) == quarter)
    if len(rows) == 0:
        raise ValueError(f"the reference table has no row for {quarter}")
    return references[int(rows[0])]


def quarterly_offsets(quarterly: Table, quarter: str) -> dict[str, tuple[float, float]]:
    """Each detector's quarterly dy and dz (arcsec) for ``quarter``, from a table like data/calalign_candidate_n0011.ecsv.

    Raises
    ------
    ValueError
        If the table has no matrices for the quarter.
    """
    quarters = [
        quarter_label(int(quarter_index(str(start))[0])) for start in quarterly["start"]
    ]
    rows = [
        row for row, label in zip(quarterly, quarters, strict=True) if label == quarter
    ]
    if not rows:
        raise ValueError(f"no quarterly matrices for {quarter}")
    return {
        str(row["detector"]).strip(): (float(row["dy"]), float(row["dz"]))
        for row in rows
    }


def build_file(
    plan_row: Table.Row,
    coefficients: dict,
    sigmas: dict,
    references: Table,
    quarterly: Table,
    made: str,
) -> fits.HDUList:
    """One file of the set, from its shipped template: its matrices, its PERIFIDCORR, its headers.

    Returns the template opened from disk and changed in memory; write it, then
    close it. Opened that way, every extension the file set doesn't change is
    written back byte for byte (astropy would otherwise re-pad the shipped
    space-padded strings with nulls), and quarterly matrices go into the raw
    records, so only their own bytes change. ``made`` (ISO) goes into DATE.

    Raises
    ------
    ValueError
        If the quarter has no reference row, or no quarterly matrices where it needs them.
    """
    quarter = str(plan_row["quarter"])
    reference = reference_for(references, quarter)
    start, stop = str(plan_row["start"]), str(plan_row["stop"])
    hdus = fits.open(plan_row["template"])
    basis = reference["basis"] if "basis" in reference.colnames else "matched"
    history = [  # each line short of FITS's 72 characters
        f"{VERSION}: from {start} to {stop or 'later'}",
        f"quarter {quarter}; template {Path(plan_row['template']).name}",
        f"PERIFIDCORR: gradient term; references from {reference['from_quarter']} ({basis})",
    ]
    if plan_row["matrix"] == "quarterly":
        offsets = quarterly_offsets(quarterly, quarter)
        raw = hdus["CALALIGN"].data.view(np.ndarray)  # records as stored
        for position, detector in enumerate(raw["INSTR_ID"]):
            dy, dz = offsets[bytes(detector).decode().strip()]
            shipped_aca = np.asarray(raw["ACA_MISALIGN"][position], float)
            roll = misalign_offsets(shipped_aca)[2]
            new_aca = misalign_matrix(dy, dz, roll)
            raw["FTS_MISALIGN"][position] = compensating_fts_misalign(
                new_aca,
                shipped_aca,
                np.asarray(raw["ACA_SC_ALIGN"][position], float),
                np.asarray(raw["FTS_MISALIGN"][position], float),
            )
            raw["ACA_MISALIGN"][position] = new_aca
        history.append(f"ACA_MISALIGN: quarterly matrices for {quarter}")
        history.append("FTS_MISALIGN: turned back, fid alignment as shipped")
    periscope = {name: hdus["PERIFIDCORR"].data[name][0] for name in PERISCOPE_COLUMNS}
    row = perifidcorr_row(periscope, coefficients, sigmas, reference)
    hdus[hdus.index_of("PERIFIDCORR")] = perifidcorr_hdu(hdus["PERIFIDCORR"], row)
    start_secs = header_seconds(start)
    stop_secs = header_seconds(stop or str(reference["stop"])) - 1.0
    for hdu in hdus:
        header = hdu.header
        if "CVSD0001" in header or hdu.name == "CALALIGN":
            header["CVSD0001"] = start
            header["CVST0001"] = start[11:19]
        if "TSTART" in header:
            header["TSTART"] = start_secs
        if "TSTOP" in header:
            header["TSTOP"] = stop_secs
        if "DATE" in header or hdu.name == "CALALIGN":
            header["DATE"] = made
    for line in history:
        hdus["CALALIGN"].header.add_history(line)
    return hdus


def write_file_set(
    shipped_folder: str | Path,
    out_dir: str | Path,
    coefficients: dict,
    sigmas: dict,
    references: Table,
    quarterly: Table,
    quarterly_from: str = QUARTERLY_FROM,
    made: str | None = None,
) -> Table:
    """Write every file of the set to ``out_dir``, with ``manifest.ecsv``; return the manifest.

    The set runs through the reference table's last row. ``out_dir`` is
    created; files of the plan already there are replaced.

    Raises
    ------
    ValueError
        If ``out_dir`` holds CALALIGN files that are not in the plan (an older
        set's), which would otherwise sit among the new ones.
    """
    made = made or CxoTime.now().isot[:19]
    out_dir = Path(out_dir)
    plan = file_plan(shipped_epochs(shipped_folder), references, quarterly_from)
    others = sorted(
        path.name
        for path in out_dir.glob("pcadD*align*.fits")
        if path.name not in set(plan["file"])
    )
    if others:
        raise ValueError(f"{out_dir} holds CALALIGN files not in this set: {others}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for plan_row in plan:
        with build_file(
            plan_row, coefficients, sigmas, references, quarterly, made
        ) as hdus:
            # checksums as written: astropy may still tidy the shipped headers on the way out
            hdus.writeto(out_dir / plan_row["file"], overwrite=True, checksum=True)
    manifest = Table(plan["file", "start", "stop", "quarter", "matrix"])
    manifest["template"] = [Path(path).name for path in plan["template"]]
    for column in ("from_quarter", *GRADIENT_MSIDS):
        manifest[f"reference {column}"] = [
            reference_for(references, quarter)[column] for quarter in plan["quarter"]
        ]
    manifest.meta.update(
        {
            "description": "CALALIGN files with the gradient term in PERIFIDCORR, one per reference span"
            " (astrometry_corr_gradient.caldb_files)",
            "made": made,
            "shipped": str(shipped_folder),
            "quarterly_from": quarterly_from,
            "version": VERSION,
        }
    )
    manifest.write(out_dir / "manifest.ecsv", format="ascii.ecsv", overwrite=True)
    return manifest
