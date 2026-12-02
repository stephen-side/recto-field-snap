# recto-field-snap

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`recto-field-snap` (`HoloField v2`) is an MIT-licensed, CPU-only post-refinement solver for multi-winding `.tifxyz` papyrus meshes produced by `ScrollPrize/villa/spiral-fitting/fit_spiral.py`. It uses NumPy, SciPy, `httpx`, and a clean-room C++20 Dinic max-flow module (`holosnap/csrc/maxflow_mit.cpp`), with no PyTorch dependency and no learned weights.

All results in this repository use one frozen 14-parameter configuration (`--preset v2-holofield`) without per-band or per-scroll retuning across 9 benchmark bands/segments on 4 public Herculaneum scrolls (`PHerc. Paris 4`, `PHerc. 0139`, `PHerc. 0343`, and `PHerc. 0841`).

## Method Overview

Radial profiling of `PHerc. 0139` (`9.6 um` L2) shows that neural `surface-recto` predictions (`L0-th0.5`) drop roughly `33%-35%` of physical papyrus turns in tightly compressed interior regions (`74-75` detected slabs vs `107-112` physical sheets). Surface-only refinement tethered within `+-16 vx` of `fit_spiral` either stalls near `48%-49%` `within_2` (`v1-512x8`) or, in `#2712`'s `matched-only` mode (`PR2712_Cm`), removes `42%-58%` of mesh area as masked holes (`#2712` also provides a `feathered` mode for blending unmatched regions back toward the prior).

`recto-field-snap` refines the windings in three stages while preserving 1:1 `.tifxyz` grid dimensions, `scale = [0.05, 0.05]`, and exact valid-vertex masks (`0` holes carved):

- Multi-modal sheet evidence (`E_clean`) preserves `surface-recto` medial crests inside a `+-4.5 vx` sidelobe-exclusion halo, fills `surface-recto` dropout regions (`CT > 15`) using recto-calibrated (`+0.00 vx` offset bias on `PHerc. 0139`) 1D radial micro-CT DoG and second-derivative (`-d^2I/dr^2`) ridges filtered for 3D tangent-aligned coherence via a 3-slice rolling z-window (`< 150 MB` working RAM), and applies negative barriers (`-0.34`) inside dark CT air gaps.
- Multi-scale cylindrical Ishikawa graph cut and Huber-PAVA run 3 coarse-to-fine C++20 Dinic max-flow stages (`+-27 vx` Stage 1a/1b transport, `max_pitch_frac = 3.0`, `+-35 vx` final vertex cap, `d_perp = 3.55 vx` inter-winding ordering) followed by continuous sub-voxel Huber-TSDF/PAVA refinement.
- Evidence-weighted 3D normal clearance runs 12 iterations of masked-Gaussian 3D Euclidean normal separation (`d_clear = 3.65 vx`) directly on the exported `.tifxyz` windings while pinning vertices seated on strong `E_clean` crests.

## Visual Verification

### 1. `PHerc. Paris 4` (`gen-19`) 4-Band Full-Scroll Ink Recovery (`+39.44 cm^2` Across `5.90 cm` Height)
![PHerc. Paris 4 4-Band Cumulative Ink Recovery](figures/paris4_multiband_cumulative_hero.jpg)

### 2. `PHerc. Paris 4` (`P4-B0`, `z = 9984..11520`) Top-Ink `8192px` Slice (`x = [253952:262144]`) and `z = 10752` Axial CT Cross-Section
![PHerc. Paris 4 P4-B0 Top Ink Slice](figures/paris4_holofield_8192px_top_ink_ab.jpg)

![PHerc. Paris 4 Axial CT Cross-Section](figures/paris4_holofield_ct_cross_section_ab.jpg)

### 3. `PHerc. 0343` (`8.640 um` L0, `w047-w048`, `z = 9500..11000`) Native `9 um` Greek Ink, Woven Papyrus Fibers, and Non-Jumping Cross-Section
![PHerc. 0343 Greek Letter A/B](figures/pherc0343_9um_greek_ab_hero.jpg)

![PHerc. 0343 Papyrus Fibers and Axial Cross-Section](figures/pherc0343_papyrus_fibers_and_cross_section_ab.jpg)

### 4. `PHerc. 0841` (`w00`, `9.366 um` L0) Held-Out Ground-Truth Control
![PHerc. 0841 w00 Control A/B](figures/pherc0841_w00_control_ab.jpg)

## Quantitative Benchmarks

### 1. `PHerc. Paris 4` (`gen-19`, 4 Non-Overlapping `1,536`-Slice Bands, `6,144` L2 Slices = `5.90 cm`)

Evaluated with unmodified `ScrollPrize/villa` `get_ink_metrics.py` (`scrollprize/ink-coverage-32um`, 3-fold 2D nnU-Net at `38.4 um/px` over `student-v12A` 3D ink predictions). Receipts: [`benchmarks/results_paris4_multiband_rollup.json`](benchmarks/results_paris4_multiband_rollup.json), [`benchmarks/results_paris4_holofield_ink_gate.json`](benchmarks/results_paris4_holofield_ink_gate.json), [`benchmarks/results_paris4_P4-B1.json`](benchmarks/results_paris4_P4-B1.json), [`benchmarks/results_paris4_P4-B3.json`](benchmarks/results_paris4_P4-B3.json), [`benchmarks/results_paris4_P4-B4.json`](benchmarks/results_paris4_P4-B4.json), and [`benchmarks/results_holofield_paris4_mesh_integrity.json`](benchmarks/results_holofield_paris4_mesh_integrity.json).

| Band (`z_l2`) | Windings / Valid Verts | Valid Flat Pixels (`Arm A` -> `HoloField v2`) | `Arm A` Ink (`fg_pixels` / `cm^2`) | `HoloField v2` Ink (`fg_pixels` / `cm^2`) | Ink Gain | `overall_column_score` (`A` -> `v2`) | `overall_line_score` (`A` -> `v2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P4-B4` (`6912..8448`) | `126` / `6,046,628` | `112,992,153` -> `112,992,153` | `4,599,089` / `67.82` | `5,007,857` / `73.84` | `+8.89%` (`+6.03 cm^2`) | `0.1237` -> `0.1047` | `0.4743` -> `0.4582` |
| `P4-B1` (`8448..9984`) | `126` / `6,873,039` | `121,333,910` -> `121,333,910` | `4,049,367` / `59.71` | `4,538,957` / `66.93` | `+12.09%` (`+7.22 cm^2`) | `0.1301` -> `0.1352` | `0.4816` -> `0.4405` |
| `P4-B0` (`9984..11520`) | `126` / `7,876,448` | `126,980,321` -> `126,980,390` | `3,789,556` / `55.88` | `4,337,916` / `63.97` | `+14.47%` (`+8.09 cm^2`) | `0.1257` -> `0.1521` | `0.4377` -> `0.4845` |
| `P4-B3` (`13056..14592`) | `126` / `8,332,347` | `120,605,239` -> `120,605,239` | `5,343,760` / `78.80` | `6,571,775` / `96.90` | `+22.98%` (`+18.11 cm^2`) | `0.1644` -> `0.1811` | `0.4082` -> `0.3865` |
| **4-Band Total** | **`29,128,462` verts** | **`481,911,623` -> `481,911,692`** | **`17,781,772` / `262.20`** | **`20,456,505` / `301.64`** | **`+15.04%` (`+39.44 cm^2`)** | **`0.1360` -> `0.1433` (`+0.0073`)** | **`0.4504` -> `0.4424` (`-0.0080`)** |

On reference band `P4-B0` (`z = 9984..11520`), `HoloField v2` (`4,337,916` px / `63.97 cm^2`) also outperforms surface-only `v1-512x8` (`4,079,158` px / `60.15 cm^2`) by `+6.34%` and `#2712` `matched-only` (`PR2712_Cm`, `2,919,156` px / `43.05 cm^2`, `56.28%` retention) by `+48.60%` (`+20.92 cm^2`), while lifting `Arm A`'s top `8192px` slice (`x = [253952:262144]`) from `569,152` to `667,747` fg pixels (`+17.32%`).

### 2. `PHerc. 0139` 3-Band Multi-Winding Benchmark (`1` Locked + `2` Blind Bands)

Evaluated with unmodified upstream `score_band.py` / `score_band_b2.py` (`10,000` patch-bootstrap replicates, `seed=12345`) against `36` human-segmented wraps per band. Receipts: [`benchmarks/results_holofield_novA1.json`](benchmarks/results_holofield_novA1.json), [`benchmarks/results_holofield_blind_novA2.json`](benchmarks/results_holofield_blind_novA2.json), [`benchmarks/results_holofield_blind_b2A1.json`](benchmarks/results_holofield_blind_b2A1.json), and [`benchmarks/results_pherc0139_3band_blind.json`](benchmarks/results_pherc0139_3band_blind.json).

| Band | Method | Windings | Valid Ret% | `within_2` | `within_4` | `prec2` | `prec4` | `adj_exact` | `winding_hops` | `dup_sheet` | Wraps Improved |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `novA1` (`z=3200..4200`) | `Arm A` (`fit_spiral`) | `115` | `100.00%` | `31.34%` | `60.40%` | `28.88%` | `54.48%` | `63.89%` | `169,220` | `3.57%` | Baseline |
| `novA1` (`z=3200..4200`) | `HoloField v2` | `115` | `100.00%` | `53.08%` | `78.05%` | `47.94%` | `69.99%` | `67.75%` | `219,465` | `0.71%` | `36/36` |
| `novA1` (`z=3200..4200`) | `v1-512x8` (surface-only) | `115` | `100.00%` | `48.09%` | `72.84%` | `43.97%` | `66.45%` | `66.17%` | `222,688` | `4.38%` | `36/36` |
| `novA1` (`z=3200..4200`) | `PR2712_C` (unmasked) | `115` | `100.00%` | `61.85%` | `83.39%` | `58.44%` | `79.24%` | `67.41%` | `413,618` | `18.20%` | Collision fail |
| `novA1` (`z=3200..4200`) | `PR2712_Cm` (masked) | `115` | `43.80%` | `44.58%` | `61.53%` | `67.26%` | `86.97%` | `68.01%` | `46,287` | `3.19%` | Hole-carved |
| `novA2` (`z=3200..4200`, blind) | `Arm A` (`fit_spiral`) | `117` | `100.00%` | `31.50%` | `61.05%` | `28.76%` | `54.38%` | `64.03%` | `169,027` | `3.54%` | Baseline |
| `novA2` (`z=3200..4200`, blind) | `HoloField v2` | `117` | `100.00%` | `54.62%` | `79.53%` | `48.80%` | `70.52%` | `68.01%` | `222,818` | `0.73%` | `36/36` |
| `b2A1` (`z=4400..5400`, blind) | `Arm A` (`fit_spiral`) | `120` | `100.00%` | `30.65%` | `60.27%` | `27.71%` | `52.82%` | `67.28%` | `94,586` | `2.29%` | Baseline |
| `b2A1` (`z=4400..5400`, blind) | `HoloField v2` | `120` | `100.00%` | `51.95%` | `78.22%` | `45.67%` | `67.74%` | `67.94%` | `197,392` | `0.21%` | `36/36` |

Truth-free 56-chunk 3D CT normal contrast `I(0) - 0.5*(I(-5) + I(+5))` on shared interior nonzero voxels also rises across all tested scrolls: `novA1` `-0.206 -> +12.692`, `novA2` `-0.109 -> +12.979`, `b2A1` `-0.427 -> +10.058`, and `PHerc. Paris 4` `P4-B0` `+1.030 -> +8.053` (crest centered at `0.0 vx`).

### 3. `PHerc. 0343` (`8.640 um` L0, Oct 2026 First Letters Passage) and `PHerc. 0841` (`w00`, `9.366 um` L0)

Evaluated with public MIT checkpoints `domenicor046/reader-v4` and `Nieuwlaar/ink9um-dense-native` (plus `reader-v3` on `PHerc. 0841`), bidirectional normal passes, `pad=96` anti-phase dual-phase tile merging, and empty-void CT masking (`dark_veto=False`, so dark carbonized papyrus inside nonzero CT is never suppressed). Receipts: [`benchmarks/results_pherc0343_holofield_ab.json`](benchmarks/results_pherc0343_holofield_ab.json) and [`benchmarks/results_pherc0841_w00_control.json`](benchmarks/results_pherc0841_w00_control.json).

- `PHerc. 0343` (`w047-w048`, `z = 9500..11000`, 18 ground-truth character boxes for `pan to ginomenon`): starting from an unsnapped smooth macro-spiral prior, both arms detect `18/18` character boxes, while frozen `HoloField v2` (`cal_off_vx = +2.513 vx`, `46,542` valid cells, `100%` mask parity) lifts ensemble letter-vs-background SNR from `0.6500` to `1.0652` (`+63.9%`), `dense_native` SNR from `0.5218` to `0.9143` (`+75.2%`), `Reader V4` SNR from `1.0883` to `1.4361` (`+32.0%`), and stroke area inside the 18 boxes from `87.39` to `95.46 mm^2` (`+108,097` fg px). Applying `E_clean` normal refinement onto Nieuwlaar's already `m7`-snapped `R5B2` mesh recovers `+10,595` additional stroke pixels (`1,359,753 -> 1,370,348` px) with slightly lower mean box SNR (`1.3249 -> 1.2601`).
- `PHerc. 0841` (`w00`, `9.366 um` held-out `inklabels` GT): `E_clean` normal refinement (`cal_off_vx = +2.0 vx`, `36,829` vertices) increases reading-side (`reverse`) ROC-AUC from `0.91369` to `0.92919` (`+0.01550`), PR-AUC from `0.80677` to `0.82315` (`+0.01638`), and best Dice-F1 from `0.73745` to `0.75558` (`+0.01813`), with blank-papyrus false-positive rate `5.272%` (`< 6%`) at `th = 0.45`.

## Known Limitations and Caveats

- Pinched normal repair on `P4-B0` (`126,980,390` vs `126,980,321` valid flat pixels): native `.tifxyz` valid-vertex masks match 1:1 (`29,128,462` vertices across 4 bands, `0` holes). During `5x` bilinear strip upsampling on `P4-B0`, `69` pinched vertices in raw `gen-19` (`0.000054%` of the strip) had zero-length surface normals (`||du x dv|| <= 1e-9`) that became valid unit normals after 3D clearance (`481,911,692` vs `481,911,623` 4-band valid flat pixels). Each arm is also normalized by its own 95th-percentile strip intensity (`HoloField v2` `p95_strip` is `7%-11%` higher than `Arm A`), making the `+15.04%` ink gain conservative.
- Per-band `overall_line_score` trade-off on `P4-B1`, `P4-B3`, and `P4-B4`: `P4-B0` raises both `overall_column_score` (`0.1257 -> 0.1521`) and `overall_line_score` (`0.4377 -> 0.4845`), whereas higher ink recovery across partial-column regions on `P4-B1`, `P4-B3`, and `P4-B4` shifts the 4-band mean `overall_column_score` up (`0.1360 -> 0.1433`, `+0.0073`, positive on `3/4` bands) while `overall_line_score` moves slightly down (`0.4504 -> 0.4424`, `-0.0080`).
- Upper-scroll `b2A1` `winding_hops` (`94,586 -> 197,392`): extending radial reach to `+-27 vx` in compressed upper-scroll zones of `PHerc. 0139` increases discrete GT-wrap transitions on `b2A1` (still `< 0.47x` `PR2712_C`'s `427,326`), while improving `adj_exact` (`67.28% -> 67.94%`) and lowering `dup_sheet` from `2.29%` to `0.21%`.
- Single-crop `Reader V4` `d=0` check on `w041`: a 21-slice `9.6 um` border crop on `w041_g19` logged `46,865` (`HoloField v2`) vs `48,645` (`Arm A`) fg pixels (`-3.7%` narrower stroke halo); all `PHerc. Paris 4` quantitative claims use full-band 126-winding 3-fold `get_ink_metrics.py`.

## Installation and Usage

```bash
pip install -e .
pytest -q

# Print the frozen 14-parameter v2-holofield configuration:
recto-field-snap --preset v2-holofield --dry-run-config

# Refine a fitted .tifxyz band directly against public AWS S3 OME-Zarr volumes:
recto-field-snap \
  --preset v2-holofield \
  --meshes /path/to/fitted_band \
  --umbilicus /path/to/umbilicus_L2.json \
  --surface-zarr s3://vesuvius-challenge-open-data/PHerc0139/representations/predictions/surfaces/20260102150214-surface-20260203205514-surface-recto-2um-ps192-L0-th0.5.zarr \
  --ct-zarr s3://vesuvius-challenge-open-data/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr \
  --surface-level 2 \
  --z0 3200 --z1 4200 \
  --out /path/to/refined_band
```

See [`villa_integration/VILLA_PR_GUIDE.md`](villa_integration/VILLA_PR_GUIDE.md) for the optional post-refinement hook in `ScrollPrize/villa/spiral-fitting/fit_spiral.py`. Surface-only presets (`--preset v1-512x8` and `--preset fast-384x10`) remain available when micro-CT streaming is omitted.

Operational notes (`v2.0.2`):
- Coordinate frame and Zarr streaming: `--meshes`, `--umbilicus` (after `--umbilicus-scale`), and `--surface-level` must share the same voxel coordinate frame (for example, L2 voxels matching `fit_spiral.py` output). Zarr streaming uses exact ray-annulus footprint pruning without lossy coarse integer-mean pyramid skipping, so thin fine-level sheets are never dropped.
- Spliced windings and atomic output: pass `--spliced` to refine `fit_spiral.py --splice` (`wNNN_spliced`) directories while preserving folder names, `area_cm2` metadata (forwarded in both native and remesh exports), and pre-publish `--run-ct-contrast` diagnostics. `--out` must not be or contain `--meshes` and is published atomically via a private staging directory (restoring any prior band on failure or interrupt); pass `--overwrite` to replace an existing `--out` directory.
- TIFF compatibility and native cache: output `x/y/z.tif` files default to uncompressed Baseline float32 TIFF (`Compression=1`, `Predictor=1`) for direct compatibility with `PIL.Image`, `tifffile` without `imagecodecs`, and `VC3D`. The MIT C++20 Dinic extension (`holosnap/csrc/maxflow_mit.cpp`) compiles on first use into a user-private `0700` SHA-256 content-addressed cache (`~/.cache/recto_field_snap`, configurable via `RECTO_FIELD_SNAP_CACHE_DIR`).

## License and Dataset Attribution

Code in this repository (`holofield/`, `holosnap/`, `holosnap/csrc/maxflow_mit.cpp`, `villa_integration/`, `s3_zarr_streamer.py`, `tifxyz_io.py`, `ct_normal_contrast.py`) is released under the [MIT License](LICENSE), with zero GPL Boykov-Kolmogorov or copyleft dependencies.

Scroll micro-CT volumes, surface predictions, and benchmark labels accessed via S3 are provided by the Vesuvius Challenge Open Data program under `CC BY-NC 4.0` (used strictly for technical benchmarking in accordance with the `25/06/2027` scholarly publication reservation; no raw scroll volumes are redistributed here).
Dataset citation: Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). *EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT*. arXiv:2304.02084.
