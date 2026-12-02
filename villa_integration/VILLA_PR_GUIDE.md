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
    )
```

## Compatibility Contracts
1. Output `wNNN*/{x.tif,y.tif,z.tif,meta.json}` preserves exact `(rows, cols)` dimensions, `scale = [0.05, 0.05]`, `grid_rows`/`grid_cols` metadata, and `(-1, -1, -1)` invalid-vertex positions of `fit_spiral.py`.
2. Default export uses lossless IEEE float32 `Predictor=3` TIFF compression (~45% smaller on disk, readable directly by `tifffile` and `VC3D`).
3. `holosnap/csrc/maxflow_mit.cpp` compiles on first use into the OS temp directory (`$TMPDIR` / `%TEMP%`) via system `g++`, `clang++`, or `cl.exe`, keeping the source repository free of pre-compiled binaries.
