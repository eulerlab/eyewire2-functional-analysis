# EM <-> 2p registration: open items

State 2026-11-21: the EM-2p mapping sheet is final for now
(`EM-2p-mapping 2026-11-21.csv`, 373 of 380 ROIs matched; `data_config.yaml` points to it).
It holds all decisions from the ROI match review, including the three re-check cards.

## Needs Y mounted

- [x] Rerun `roi-match-check.py` on the final sheet (2026-11-26): 355 confirmed, 16 offset
  (3-5 um off, the alternative nucleus is much farther), 2 conflict (the two split ROIs GCL0 12 and
  GCL4 77, as decided), 7 ROIs without an EM cell.
- [x] Rerun `field-overlays.py` on the final sheet (2026-12-02). Image-only residual (2p image vs
  EM nuclei) 0.3-1.9 um per field; nearest tile slice median 0.7-0.9 um, max 3.9 um off the focal plane.

## Data

- [x] Upload `<data-2p>/em_2p_field_overlays/` (written by the export section of `field-overlays.py`, read by
  eyewire2-figures `plot_em_2p_mapping.ipynb`) to the Hugging Face dataset (2026-12-02).
- [x] Commit or discard the regenerated `em-2p-mapping.py` outputs (rerun with `REFIT = True` on the final sheet):
  `2p_roi_estimated_em_coordinates.csv`, `neuroglancer_link.txt`, `figures/01-09`.
- [x] Upload to the Hugging Face dataset (2026-12-02):
  - `spreadsheets/... EM-2p-mapping 2026-11-21.csv`
  - `data-2p/em_2p_registration.yaml`, re-fit: GCL3's per-field rotation went from 2.1 to 0.0 deg, the rest barely moved
- [x] eyewire2-figures uses the 11-21 mapping sheet (own `version_map_sheet` in its `data_config.yaml`, 2026-12-02);
  it reads the re-fit `em_2p_registration.yaml`.
- [x] Skeleton of GCL3 ROI 1's new cell (720575940556735796, calibrated) added to `swc-examples.zip` on Hugging Face
  (2026-12-02). GCL3 ROI 46's new cell (720575940555111475) is soma-only and has no skeleton to add.
- [ ] The sheet's `Latest NucID` / `Latest SegID` date from 2026-08-07. The cells added in the review use the
  All Cells 2026-11-12 IDs, and the supervoxel columns were dropped. Refresh the IDs from the nucleus and soma
  coordinates (e.g. eyewire2-datajoint `utils/seg_id_from_coord.py`).
- [ ] Optionally delete the soma mesh crops in `<workspace>/data/em-2p-soma-meshes/soma` (~1.1 GB).
  `download-soma-meshes.py` can re-download them.

## Method

- [ ] `em-2p-mapping.py` / `registration.py` fit only rotation and scale, leaving 3-5 um per-field error.
  Every field's 2p -> EM map has ~20% anisotropy and ~10 deg shear, and a per-field affine
  (`roi_match_fields.yaml`) gets ~1 um. Consider switching the stored registration to the affine.
- [ ] The overlays' focal-plane EM uses the nearest of 5 tile depths, up to 3.8 um off the plane.
  Resampling along each field's tilted plane from the cloud volumes would remove that error and the need for Y.
  The image volume is JPEG XL: reading it needs `imagecodecs`, e.g. eyewire2-nuc-finder's venv.
- [ ] Borderline depth cases from `soma-plane-check.py`, where the plane misses the soma by about 1 um:
  GCL0 ROI 2 (D2, 1.05 um) and GCL4 ROI 7 (H2092, 0.85 um). All other misses are below 0.5 um.
