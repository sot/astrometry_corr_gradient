# astrometry_corr_gradient

The gradient term for Chandra's absolute astrometry: a correction to each
observation's dz and dy from the periscope gradient monitors OOBAGRD3 and
OOBAGRD6, on top of the CALALIGN alignment. The code, its numbers, and the
calibration that makes them from an astromon database.

```
term = c3 * (OOBAGRD3 - OOBAGRD3 reference) + c6 * (OOBAGRD6 - OOBAGRD6 reference)
```

The term is the expected X-ray minus catalog offset, in degrees (the
coefficients are deg per K, as the periscope correction's in CALALIGN's
PERIFIDCORR); subtract it from the X-ray position's dz and dy. The references are one pair per calendar
quarter.

## What is where

- `astrometry_corr_gradient/gradient_term.py`: the term itself, with its
  numbers at the end of the file (coefficients, sigmas, reference table, test
  vectors), and how to apply it: subtract it from the fid centroids in
  `aca_corr_fid` (`fid_centroid_shift()`). Needs only numpy and astropy.
  This is the handoff.
- `astrometry_corr_gradient/calibration.py`: from an astromon database to the
  numbers: matched sources, dwells, calibration set, solve.
- `astrometry_corr_gradient/crossmatch.py`, `calalign.py`, `telemetry.py`,
  `groups.py`: the cross match, the rebase onto each detector's latest
  CALALIGN matrix, the telemetry helpers, and linked groups and bootstraps.
- `astrometry_corr_gradient/data/calalign_matrices.ecsv`: every CALALIGN
  matrix ever shipped, retired ones included, one row per file and detector.
- `astrometry_corr_gradient/candidate_n0011.py` and
  `data/calalign_candidate_n0011.ecsv`: a candidate N0011, the quarterly CALALIGN
  matrices from 2021-07-02 that the plan would ship, with a placeholder CALDB
  release. Kept apart from the shipped matrices; the residual check uses them.
- `scripts/update_gradient_term_data.py`: writes the numbers into
  `gradient_term.py` from the calibration set.
- `scripts/update_calalign_table.py`: rewrites the CALALIGN data file from a
  folder of CALALIGN files, when a new one ships.
- `scripts/make_candidate_n0011.py`: rewrites the candidate N0011 file from the
  calibration set.
- `astrometry_corr_gradient/fid_shift.py`, `scripts/shift_fids.py` and
  `scripts/compare_asol.py`: the term applied to the fid centroids, for a
  test in the aspect pipeline (below).
- `scripts/make_early_references.py` and
  `astrometry_corr_gradient/data/early_references.ecsv`: the reference rows
  for 1999Q3 to 2003Q4, before the calibration's matched sources start, from
  telemetry alone (each row's median over every kadi dwell's mean in its
  span).
  `update_gradient_term_data.py` puts them ahead of the calibration's rows.
- `astrometry_corr_gradient/caldb_files.py` and
  `scripts/make_calalign_files.py`: the full set of CALALIGN files with the
  gradient term, one per reference span, from the shipped files
  (`python scripts/make_calalign_files.py ~/caldb/pcad/align OUT_DIR`). Every
  shipped epoch is split at the reference rows' boundaries; the shipped
  matrices stay in force over the same times, and from 2021-07-02 12:00 the
  quarterly matrices take over. A reference row's span is its calendar
  quarter, except that a boundary moves to an N0009 or N0010 CALALIGN start
  inside a quarter (2003-06-09, 2006-12-10, 2012-09-13, 2013-01-19, each July
  2 from 2013 to 2021), so the days between take the references of the
  quarter whose matrix they share; the N0008 files of 1999 to 2003 keep the
  quarters. PERIFIDCORR keeps one row: its four periscope
  coefficients (now with their unit, deg/K) and the term in normalized form
  (GRAD_* in deg per sigma, SIG_* and REF_* in K, all 4-byte floats).
  TSTART and TSTOP count as the shipped files do (whole UTC days from
  1998-01-01, TSTOP 1 s before the next file). In processing, asp_get_calib
  takes the CALALIGN file valid at the aspect interval's start and copies
  PERIFIDCORR's four periscope columns, by name and from the first row, into
  FIDPROPS for aca_corr_fid (ds15); the new columns are ignored until the
  software reads them.
  Untouched extensions are written back byte for byte. Nothing is written
  into a CALDB.
- `scripts/check_calalign_files.py`: checks a set of those files the way the
  CALDB lookup uses them, without the building code: each matched source's
  matrix and term against what the validation applies, the fid alignment
  (ACA_MISALIGN @ ACA_SC_ALIGN @ FTS_MISALIGN) the same in every file, and
  every file's references (`python scripts/check_calalign_files.py OUT_DIR`).
- `notebooks/`: the calibration, the prototype (the reference for the
  pipeline change), and the
  residual check. Each notebook is built by its `build_*.py` script. The
  prototype reads `notebooks/pcadD2020-10-01alignN0011.fits`, one file of the
  set (obsid 23059's).
- `docs/going_forward.md`: what astromon has to change once the pipeline
  applies the term, and how each quarter's CALALIGN file is made.

## Testing the term in the aspect pipeline

The term goes where `aca_corr_fid` applies the periscope correction: one
constant shift of every good fid centroid (`ang_y_sm`, `ang_z_sm` in ACACENT)
per observation.

`shift_fids.py` needs only Python 3.11+, numpy and astropy; `compare_asol.py`
also needs Ska's Quaternion package.

1. Run the aspect pipeline through `aca_corr_fid` and stop. With runasp:
   `--pipe-stop-before correct_properties` (`aca_corr_fid` is the
   `correct_acis_fids` pipe).
2. `python scripts/shift_fids.py ACACENT FIDPROPS OBCFILE... --in-place`
   (the FIDPROPS and OBC files given to `aca_corr_fid`; `@list` works). Check
   the means it logs against `aca_corr_fid`'s verbose "Mean Gradient 3/6".
3. Run the rest of the pipeline. With runasp: the same command with
   `--pipe-start-at correct_properties` instead.
4. `python scripts/compare_asol.py ASOL_WITHOUT ASOL_WITH --acacent ACACENT`:
   1.0 on each axis means the new aspect solution moves X-ray events by minus
   the term, as intended.

On obsid 23059 (2026-11-25) this gave 0.997 on both axes. After chandra_repro
with each aspect solution and celldetect, the three catalog-matched sources'
offsets went from 0.61" to 0.14" (median). To give chandra_repro a pipeline
aspect solution, take the archive one out of `primary/` first, or chandra_repro
uses it instead.

## Making new numbers

1. In `notebooks/gradient_term_calibration.ipynb`, set `DATABASE` to an
   astromon database and run it. It saves
   `notebooks/gradient_term_calibration_set.ecsv`. Telemetry and safing
   intervals are cached in `cache/`, so a rerun fetches only what is new.
2. `python scripts/update_gradient_term_data.py` writes the numbers into
   `gradient_term.py`.
3. `python scripts/make_candidate_n0011.py` rewrites the candidate N0011 matrices.
4. If the coefficients or sigmas changed, rebuild the CALALIGN files and copy
   `pcadD2020-10-01alignN0011.fits` into `notebooks/`
   (`tests/test_prototype_example_file.py` fails until then).
5. Rerun `gradient_term_prototype.ipynb` and `gradient_term_validation.ipynb`.

The astromon database is the only input from outside this repo. The
calibration also uses the Ska environment's cheta, kadi and cxotime.

## Tests

```
python -m pytest
```

## License

BSD 3-Clause, as the other sot packages; see `LICENSE`.

## Where it came from

Copied from the astrometry repository, where the gradient term was chosen and
checked. On the 2026-11-05 astromon snapshot this repo reproduces astrometry's
calibration set exactly.
