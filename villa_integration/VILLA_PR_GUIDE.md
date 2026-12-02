# `ScrollPrize/villa` Integration Note (`spiral-fitting/fit_spiral.py`)

`recto-field-snap` (`HoloField v2`) runs as a CPU-only, MIT-licensed post-refinement step on the per-winding `.tifxyz` directories written by `spiral-fitting/fit_spiral.py`. Output meshes keep identical grid dimensions, `scale = [0.05, 0.05]`, and valid-vertex masks (`0` holes carved), compatible with `VC3D`, `render_ink.py`, `get_ink_metrics.py`, and `koine_machines`.

## Option 1: Standalone CLI (No Changes to `villa`)

```bash
pip install -e .

recto-field-snap \
  --preset v2-holofield \
  --meshes /path/to/fit_spiral_output/fitted_band \
  --umbilicus /path/to/umbilicus_L2.json \
  --surface-zarr s3://vesuvius-challenge-open-data/PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413141734-surface-recto-2um-ps256-L0-th0.45.zarr \
  --ct-zarr s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr \
  --surface-level 2 \
  --z0 9984 --z1 11520 \
  --out /path/to/refined_band
```

Add `--spliced` to refine `fit_spiral.py --splice` (`wNNN_spliced`) directories, and `--overwrite` to atomically replace an existing `--out` directory. `--meshes`, `--umbilicus` (after `--umbilicus-scale`), and `--surface-level` must share the same voxel frame.

## Option 2: Optional Post-Refinement Hook in `spiral-fitting/fit_spiral.py`

Add optional `--holofield-refine`, `--surface-zarr`, and `--ct-zarr` flags after `fit_spiral.py` writes its per-winding `.tifxyz` directories:

```python
# At the end of spiral-fitting/fit_spiral.py after writing `fitted_dir`:
if args.holofield_refine:
    from villa_integration import refine_fit_spiral_band_with_holofield

    holo_report = refine_fit_spiral_band_with_holofield(
        fitted_windings_dir=fitted_dir,
        umbilicus_json_path=args.umbilicus,
        surface_zarr_uri=args.surface_zarr,
        ct_zarr_uri=args.ct_zarr,  # None falls back to surface-only v1-512x8
        out_windings_dir=args.holofield_out or (Path(fitted_dir).parent / f"{Path(fitted_dir).name}_refined"),
        z0=args.z_min,
        z1=args.z_max,
        zarr_level="2",
        spliced=bool(getattr(args, "splice", False)),
        overwrite=False,
    )
```

## Compatibility Contracts (`v2.0.2`)
1. Output `wNNN*/{x.tif,y.tif,z.tif,meta.json}` preserves exact `(rows, cols)` dimensions, `scale = [0.05, 0.05]`, `grid_rows`/`grid_cols` and `area_cm2` metadata (even when `voxel_size_um` is omitted, forwarded across both native and remesh exports), valid `z = 0` first-slice vertices, and `(-1, -1, -1)` invalid-vertex sentinels of `fit_spiral.py`. Passing `--spliced` (`spliced=True`) selects `wNNN_spliced` inputs across both refinement and pre-publish `--run-ct-contrast` diagnostics, and preserves `wNNN_spliced` output folder names.
2. Default export uses standard uncompressed Baseline float32 TIFF (`Compression=1`, `Predictor=1`) so outputs open directly in `PIL.Image`, `tifffile` without `imagecodecs`, and `VC3D`. The built-in reader also decodes Deflate, LZW, and IEEE `Predictor=3` inputs cleanly in pure NumPy when `imagecodecs` is unavailable.
3. `holosnap/csrc/maxflow_mit.cpp` compiles on first use into a user-private `0700` SHA-256 content-addressed cache (`~/.cache/recto_field_snap`, configurable via `RECTO_FIELD_SNAP_CACHE_DIR`, falling back to a private `mkdtemp`) via system `g++`, `clang++`, or `cl.exe`, verifying ownership and permissions before loading.
4. Band outputs are staged into a private sibling directory and committed atomically (restoring the prior band on any `BaseException` or interrupt); an `--out` directory that is or contains `--meshes` is refused, replacing an existing `--out` requires `--overwrite`, and Zarr streaming uses exact ray-annulus footprint pruning without lossy coarse-pyramid skipping.
