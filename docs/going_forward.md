# Going forward: astromon and the quarterly CALALIGN update

What has to change in astromon once the pipeline applies the gradient term,
and how each quarter's CALALIGN matrices and references are made. Decisions
as of 2026-12-08; open questions are at the end.

## What the pipeline records

The aspect pipeline changes are described for the developers in
`notebooks/gradient_term_prototype.ipynb`. For astromon, what matters is:

- Each aspect interval is its own pipeline run. It picks its own CALALIGN
  file (the one valid at the interval's start), averages its own gradients
  over `aca_corr_fid`'s fid time range (the first to the last good fid
  centroid, as for the periscope correction) and applies its own term. An observation split into intervals gets one term
  per interval.
- The term and the numbers behind it go into the ACACENT header and that
  interval's asol header: `GTRMAPP` (applied, or why not), `GTRM_DY` and
  `GTRM_DZ` (deg), `GTRM_G3` and `GTRM_G6` (mean gradients, K), `GTRM_R3` and
  `GTRM_R6` (references, K). These are the values that change from interval
  to interval (the means) or quarter to quarter (the references). The
  coefficients (k, SIG) do not go in: they stay the same until a refit, and
  `CALDBVER` plus the interval's start time already identify the file they
  came from. Neither does the file name, the reference quarter or a version
  tag, for the same reason. `asp_solve` has to write
  them explicitly: the header library the pipeline copies headers with only
  carries a fixed keyword list, which is why the keywords did not reach the
  asol in the 23059 test.
- The merged asol (`ASPSOLOBI`, what `asp_combine` makes from the intervals)
  carries none of it. `asp_combine` does not change.
- The CALDB with the N0011 CALALIGN files will not be released before this
  software. So a CALDB version that includes N0011 means the term was applied
  (unless `GTRMAPP` says otherwise).

## astromon changes

### Getting the applied term

astromon needs the term the pipeline applied to each observation so that it
can take it back out before fitting the next CALALIGN matrices (below).

1. **arc5gl fetch (production, most work).** It brings each interval's asol.
   Read `GTRMAPP`, `GTRM_DY` and `GTRM_DZ` from each. For a split observation,
   use the duration-weighted mean of the interval terms.
2. **`download_chandra_obsid` (public archive).** It brings only the merged
   asol, so recompute the term:
   - applied or not: from the CALDB version (`CALDBVER` in the asol);
   - k, s and the references: from the PERIFIDCORR table of the CALALIGN file
     the CALDB lookup picks at the observation's start (columns
     `GRAD_Y_OOBAGRD3`, `GRAD_Y_OOBAGRD6`, `GRAD_Z_OOBAGRD3`,
     `GRAD_Z_OOBAGRD6`, `SIG_OOBAGRD3`, `SIG_OOBAGRD6`, `REF_OOBAGRD3`,
     `REF_OOBAGRD6`);
   - mean OOBAGRD3 and OOBAGRD6: from cheta over the observation (the
     `astromon_obs_gti` table's GTI span once something reads it);
   - term on each axis = sum over the two gradients of
     `GRAD × (mean − REF) / SIG`, in deg.

   This comes within about 0.0005″ of what the pipeline applied, which
   averages over the fid-light time range instead.
3. **On the arc5gl path, recompute anyway and compare.** The header value is
   the one used; the recomputed one is a check on the pipeline and on the
   public-data path.
   - Compare each interval separately, recomputing over that asol's TSTART to
     TSTOP. The header's `GTRM_G3`, `GTRM_G6`, `GTRM_R3` and `GTRM_R6` show
     which input differs.
   - Store both values, not just a pass or fail.
   - Flag differences above about 0.005″, ten times the expected spread;
     tighten once the real spread is known.
   - Follow `GTRMAPP`: if the term was not applied there is nothing to
     compare. `GTRMAPP` disagreeing with the CALDB version rule is itself a
     flag.
   - If cheta has no data for an interval, record that the check did not run;
     do not fail the observation.

### Code

- **Read every asol of an observation.** The CALDB-version code in
  `observation.py` uses the first asol it finds (`asol[0]`).
- **`calalign_from_files()`**: read the N0011 files and their PERIFIDCORR
  columns. Only the recompute path needs the columns.
- **Store per observation** (per interval where there are several): the CALDB
  version, the mean gradients, the applied term from the header, the
  recomputed term, and where the used value came from (header, recomputed or
  none). `ASTROMON_OBS_DTYPE` has none of these today.
- **Keep offsets in two forms:**
  - as delivered, what users see, for monitoring;
  - with the term taken out (applied term added back, since processing
    subtracts it from dy and dz), the input to the quarterly update.

### No change needed

- Multi-OBI observations stay out of the CALALIGN calibration: `process()`
  already skips them (`_multi_obi_obsids`).
- Observations split into aspect intervals stay in.

## The quarterly update

From the release on (`RELEASE_QUARTER` in
`scripts/update_gradient_term_data.py`, a placeholder 2026Q4), each quarter Q
gets a new N0011 CALALIGN file. Its matrices and references come from the
latest complete quarter before it, Q−1 (or the latest earlier one with at
least 10 observations), and never change afterwards.

1. **Wait for Q−1 in astromon:** its observations processed and matched.
2. **Make the calibration set** (`notebooks/gradient_term_calibration.ipynb`)
   from the astromon database, with offsets that have the term taken out,
   rebased onto the latest shipped matrix.
3. **Matrices (ACA_MISALIGN):** per axis, the level L is the median offset of
   Q−1's sources (at least 10 observations, `MIN_OBSERVATIONS`); each detector
   has a constant C (none for HRC-I in dy). The matrix is
   `reference − (L + C)`, so observations processed with it have Q−1's median
   offset at zero. This is what `candidate_n0011.candidate_matrices()` does for the
   candidate N0011 matrices today. FTS_MISALIGN turns the other way, so that
   `ACA_MISALIGN @ ACA_SC_ALIGN @ FTS_MISALIGN` stays the same
   (`caldb_files.compensating_fts_misalign()`). `asp_solve` fits the fid
   lights with that product and turns the ACA attitude into the spacecraft's
   with ACA_MISALIGN alone, so the update moves the attitude and leaves the
   fid solution (dy, dz, dtheta) alone. Every shipped CALALIGN update
   (1999–2021) kept the product to 0.0000″, as astromon's
   `scripts/calalign/set_calalign_offsets.py` does. Changing ACA_MISALIGN
   alone would also turn the fid fit, which would put the turn into dy and dz
   and most likely undo it in the X-ray positions.
4. **References:** the medians of OOBAGRD3 and OOBAGRD6 over Q−1's
   observations, one value per observation
   (`calibration.quarter_references()` with `lagging_from`). The matrix and the
   references come from the same quarter.
5. **Coefficients and sigmas stay as they are** until a recalibration.
6. **Write the file** from the latest N0011 file as the template, with
   `caldb_files` (PERIFIDCORR one row; TSTART and TSTOP as the shipped files
   count them), and check it with `scripts/check_calalign_files.py`.
7. **Review:** rerun the validation notebook; look at Q−1's offsets with the
   new matrix and term.
8. **Update this package's data** (`scripts/update_gradient_term_data.py`),
   run the tests and commit.
9. **Deliver** the file to CXC for the CALDB. The index entries are CXC's
   step.

Now and then, refit the coefficients and sigmas: rerun the calibration
notebook and run `scripts/update_gradient_term_data.py`; new numbers go
into the next file, not into shipped ones. The
fit and the sigmas use calendar quarters; the references use the reference
spans.

### Code still to write

Today the repo writes the whole file set at once (`make_calalign_files.py`),
with the candidate matrices. Still to write:

- a quarterly script that makes the one new file for Q from the astromon
  database (steps 2 to 6). Its first run also remakes the candidate matrices
  for 2021Q3 to 2026Q3 from the current database, for review. Those quarters
  need no term-removed offsets: their observations were processed without the
  term;
- reading term-removed offsets from astromon in the calibration set (step 2),
  once astromon stores them, for the quarters processed after the release.

## Open questions

- A pipeline check of the matrix update, like the 23059 fid-shift test: one
  observation with an N0011 file against the shipped one. In the final asol
  `asp_offaxis_corr` has folded dy, dz and dtheta into q_att, so check that
  the X-ray positions move by the matrix change (`scripts/compare_asol.py`)
  and that the fid solution it keeps, `ady` and `adz`, does not change: the
  update goes through the attitude, not the fid fit.
- Timing: Q's file can only be made once Q−1's observations are in astromon,
  so Q's first weeks are processed with the file before (each interval gets
  the file valid at its start among those released by then). Is that
  acceptable, or should Q's file use Q−2?
- How often to refit the coefficients and sigmas.
- Column names in PERIFIDCORR (`GRAD_*`, `SIG_*`, `REF_*`) are placeholders,
  for CXC to confirm.
- CXC: a quarterly CALDB release cadence, and retiring the 70 shipped files
  the N0011 set replaces.
