# Cleanup of 2026-12-11

Second cleanup after `archive/paper_cleanup_2026-11-12/`. Nothing was deleted except zip copies of archived writing packages.

- `retsupp_scripts/`: scripts no current code, figure or writing package uses (attention-field and VSS-talk era:
  AF parameter summaries, AF prediction plots, talk slides, decode movie, voxel-trace orchestration; and two superseded
  analyses: `collect_sigma_tied.py` (m7_full_sigtied comparison), `gain_term_correlations.py` (replaced by
  `retsupp/visualize/paper/gain_correlations.py`)).
- Writing packages of updates 3–19 and the `writing_package_2026-11-*` series: `notes/archive/writing_packages/`
  (their zips were removed; the folders hold the same files).
- Working notes of November: `notes/archive/notes_2026-11/` (references in code updated).
- Loose scripts from `notes/`: `notes/archive/loose_scripts/`.
- Figures not used by current code or by the update 20–22 packages: `notes/figures/_archive/`.
- `notes/data` entries not used by any current script, figure legend or update 20–22 package (422 entries, about 3 GB):
  moved out of the repository to `/data/ds-retsupp/derivatives/notes_data_archive_2026-12-11/` (manifest and restore
  note there; tracked ones remain in git history).
- `notes/docky_vss2026/` and its zip: `/data/ds-retsupp/derivatives/`.
- A tar of all of `notes/` before the cleanup: `/data/ds-retsupp/derivatives/notes_backup_2026-12-11/` (SHA-256 next to it),
  for the department share.
