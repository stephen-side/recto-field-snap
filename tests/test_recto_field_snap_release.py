# SPDX-License-Identifier: MIT
# Copyright (c) 2026 stephen-side
"""Verification suite for recto-field-snap."""

from __future__ import annotations

import ast
import inspect
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import httpx  # noqa: F401
import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from holofield import (  # noqa: E402
    HoloFieldBandConfig,  # noqa: F401
    HoloFieldSolverConfig,
    build_seam_free_macro_chart,
    build_zero_sidelobe_multimodal_evidence,
    compute_mesh_integrity_stats,
    export_cylindrical_windings_tifxyz,
    make_holofield_v2_config,  # noqa: F401
    project_exact_3d_normal_clearance,
    run_holofield_solver,
)
from holosnap import (  # noqa: E402,F401
    CoupledSheetSnap,
    CoupledSnapConfig,
    UmbilicusCurve,
    apply_cylindrical_snap_to_windings,
    audit_sheet_topology,
    load_band_windings,
)
from holosnap import maxflow_bridge  # noqa: E402
from holosnap.real_scroll_adapter import stream_cylindrical_ray_profiles_zarr  # noqa: E402
from s3_zarr_streamer import OMEZarrStreamer  # noqa: E402,F401
from tifxyz_io import (  # noqa: E402,F401
    TifxyzSurface,
    atomic_band_publish,
    load_tifxyz,
    read_float32_tiff,
    read_raw_valid_mask,
    refuse_inplace_band_dir,
    save_tifxyz,
    write_float32_tiff,
)
from villa_integration import refine_fit_spiral_band_with_holofield  # noqa: E402


class TestRectoFieldSnapStandaloneRelease(unittest.TestCase):
    def test_package_hygiene_and_mit_headers(self) -> None:
        skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "build", "dist"}
        checked = 0
        for fp in sorted(REPO_ROOT.rglob("*")):
            if not fp.is_file() or any(p in skip_dirs or p.endswith(".egg-info") for p in fp.parts):
                continue
            self.assertNotIn(
                fp.suffix.lower(),
                (".dll", ".so", ".dylib", ".pyd", ".obj", ".lib", ".exp"),
                f"Compiled binary artifact {fp.relative_to(REPO_ROOT)} should not be committed.",
            )
            if fp.suffix.lower() in (".jpg", ".png") or fp.resolve() == Path(__file__).resolve():
                continue
            txt = fp.read_text(encoding="utf-8")
            self.assertNotIn("API_KEY=", txt, f"Secret token found in {fp.relative_to(REPO_ROOT)}")
            checked += 1
        self.assertGreaterEqual(checked, 30)
        self.assertIn("MIT License", (REPO_ROOT / "LICENSE").read_text(encoding="utf-8"))

        for src in [
            *REPO_ROOT.glob("*.py"),
            *(REPO_ROOT / "holosnap").rglob("*.py"),
            *(REPO_ROOT / "holosnap").rglob("*.cpp"),
            *(REPO_ROOT / "holofield").rglob("*.py"),
            *(REPO_ROOT / "villa_integration").rglob("*.py"),
        ]:
            self.assertIn("MIT", src.read_text(encoding="utf-8"), f"Missing MIT header in {src}")

    def test_isolated_subprocess_imports_and_cli_frozen_14_params(self) -> None:
        clean_env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
        clean_env["PYTHONPATH"] = str(REPO_ROOT)
        clean_env["CUDA_VISIBLE_DEVICES"] = ""

        cp_v2 = subprocess.run(
            [sys.executable, "-m", "holosnap", "--preset", "v2-holofield", "--dry-run-config"],
            cwd=tempfile.gettempdir(),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        p2 = json.loads(cp_v2.stdout)
        self.assertEqual(p2["preset"], "v2-holofield")
        self.assertEqual(p2["version"], "2.0.3")
        c = p2["config"]
        self.assertAlmostEqual(float(c["dz"]), 8.0)
        self.assertEqual(int(c["n_theta"]), 512)
        self.assertAlmostEqual(float(c["profile_dr"]), 0.5)
        self.assertFalse(bool(c["density_warp"]))
        self.assertIsNone(c["w_star"])
        self.assertAlmostEqual(float(c["d_perp"]), 3.55)
        self.assertAlmostEqual(float(c["d_clear"]), 3.65)
        self.assertEqual(int(c["clear_iters"]), 12)
        self.assertEqual(c["pre_smooth"], [0.55, 0.75])
        self.assertAlmostEqual(float(c["pre_smooth_cap"]), 6.0)
        self.assertAlmostEqual(float(c["lam_scale"]), 1.0)
        self.assertAlmostEqual(float(c["max_vertex_move"]), 35.0)
        self.assertEqual(c["export_mode"], "native")
        self.assertAlmostEqual(float(c["umbilicus_scale"]), 1.0)

        cp_v1 = subprocess.run(
            [sys.executable, "-m", "holosnap", "--preset", "v1-512x8", "--dry-run-config"],
            cwd=tempfile.gettempdir(),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        p1 = json.loads(cp_v1.stdout)
        self.assertEqual(p1["preset"], "v1-512x8")
        self.assertAlmostEqual(float(p1["config"]["d_min_vx"]), 4.12)

    def test_holofield_e_clean_memmap_bit_exact_solver_and_3d_clearance(self) -> None:
        rng = np.random.default_rng(42)
        W, Nt, Nz, S = 3, 32, 6, 120
        r_min, dr = 10.0, 0.5
        r_init = np.zeros((W, Nt, Nz), dtype=np.float64)
        surf_u8 = np.zeros((Nt, Nz, S), dtype=np.uint8)
        ct_u8 = rng.integers(25, 45, size=(Nt, Nz, S), dtype=np.uint8)
        for w in range(W):
            r_true = 20.0 + 10.0 * w + 1.5 * np.sin(np.linspace(0, 2 * math.pi, Nt, endpoint=False))[:, None]
            r_init[w] = 20.0 + 10.0 * w
            bins = np.clip(np.rint((np.broadcast_to(r_true, (Nt, Nz)) - r_min) / dr).astype(int), 2, S - 3)
            for ti in range(Nt):
                for zi in range(Nz):
                    b = bins[ti, zi]
                    ct_u8[ti, zi, b - 1 : b + 2] = 190
                    if w != 1:
                        surf_u8[ti, zi, b - 1 : b + 2] = 240

        r_chart = build_seam_free_macro_chart(r_init, n_harmonics=6, min_gap_vx=3.5)
        e_ram, _ = build_zero_sidelobe_multimodal_evidence(surf_u8, ct_u8, r_chart, r_min, dr)
        with tempfile.TemporaryDirectory() as tmp:
            mm_p = Path(tmp) / "eclean.npy"
            e_mm, _ = build_zero_sidelobe_multimodal_evidence(surf_u8, ct_u8, r_chart, r_min, dr, out_memmap_path=mm_p)
            self.assertLessEqual(float(np.max(np.abs(np.asarray(e_mm) - e_ram))), 1e-6)
            del e_mm

        umb = UmbilicusCurve(np.array([0.0, 50.0]), np.array([100.0, 100.0]), np.array([100.0, 100.0]))
        z_grid = np.linspace(0.0, 40.0, Nz)
        r_fin, _, e_clean, rep = run_holofield_solver(
            r_init_raw=r_init,
            surf_u8=surf_u8,
            ct_u8=ct_u8,
            umb=umb,
            z_grid=z_grid,
            r_min=r_min,
            profile_dr=dr,
            cfg=HoloFieldSolverConfig(pava_iters=6, tile_theta=16, tile_z=6, max_workers=2),
            verbose=False,
        )
        self.assertGreaterEqual(float(np.min(np.diff(r_fin, axis=0))), 3.55 - 1e-4)
        self.assertEqual(rep["end_cap_repair"]["post_repair_inversions"], 0)

        windings = []
        th = np.linspace(0.0, 1.5 * math.pi, 14)
        zz = np.linspace(0.0, 40.0, 8)
        for w in range(2):
            rr = 25.0 + 2.2 * w
            zg, tg = np.meshgrid(zz, th, indexing="ij")
            zyx = np.stack([zg, 100.0 + rr * np.sin(tg), 100.0 + rr * np.cos(tg)], axis=-1).astype(np.float32)
            zyx[0, :, :] = -1.0
            windings.append((10 + w, f"w{10+w:03d}", TifxyzSurface(zyxs=zyx, scale_yx=(0.05, 0.05))))

        cleared, c_rep = project_exact_3d_normal_clearance(
            windings,
            umb,
            E_clean=e_clean,
            z_grid=z_grid,
            r_min=r_min,
            profile_dr=dr,
            d_clear_vx=3.65,
            n_iters=6,
            pre_smooth_radial_sigma=(0.55, 0.75),
            fix_end_caps=False,
            verbose=False,
        )
        self.assertGreaterEqual(c_rep["iters_run"], 1)
        for (_, _, orig_s), (_, _, clr_s) in zip(windings, cleared):
            np.testing.assert_array_equal(orig_s.valid_vertex_mask, clr_s.valid_vertex_mask)
            np.testing.assert_array_equal(clr_s.zyxs[0], -1.0)

        skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "build", "dist"}
        leaked_bins = [
            p
            for p in REPO_ROOT.rglob("*")
            if p.is_file()
            and not any(part in skip_dirs or part.endswith(".egg-info") for part in p.parts)
            and p.suffix.lower() in (".dll", ".so", ".dylib", ".pyd")
        ]
        self.assertEqual(leaked_bins, [])

    def test_4scroll_benchmark_jsons_and_docs_parity(self) -> None:
        b_dir = REPO_ROOT / "benchmarks"
        hf_a1 = json.loads((b_dir / "results_holofield_novA1.json").read_text(encoding="utf-8"))
        hf_a2 = json.loads((b_dir / "results_holofield_blind_novA2.json").read_text(encoding="utf-8"))
        hf_b2 = json.loads((b_dir / "results_holofield_blind_b2A1.json").read_text(encoding="utf-8"))
        p4_hf = json.loads((b_dir / "results_paris4_holofield_ink_gate.json").read_text(encoding="utf-8"))
        p4_roll = json.loads((b_dir / "results_paris4_multiband_rollup.json").read_text(encoding="utf-8"))
        p343 = json.loads((b_dir / "results_pherc0343_holofield_ab.json").read_text(encoding="utf-8"))
        p841 = json.loads((b_dir / "results_pherc0841_w00_control.json").read_text(encoding="utf-8"))

        self.assertEqual(p4_roll["num_bands_evaluated"], 4)
        self.assertAlmostEqual(float(p4_roll["cumulative_newly_recovered_ink_cm2"]), 39.4405, places=3)
        self.assertEqual(int(p4_roll["total_valid_flat_pixels_holofield_v2"]), 481_911_692)
        self.assertEqual(int(p343["arms"]["holofield_v2_from_raw_spiral"]["ensemble_v4_densenative_18_boxes"]["letters_detected"]), 18)
        self.assertAlmostEqual(float(p841["eclean_scores_by_polarity"]["reverse"]["ensemble_roc_auc_val"]), 0.92919, places=4)

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        docs_to_check: list[tuple[str, str]] = [("README.md", readme)]

        for doc_name, doc in docs_to_check:
            for j, skey in [(hf_a1, "score_band_novA1"), (hf_a2, "score_band_novA2"), (hf_b2, "score_band_b2A1")]:
                self.assertTrue(j[skey]["GO"])
                w2_s = f"{j[skey]['arms']['B']['within_2'] * 100.0:.2f}%"
                dup_s = f"{j[skey]['arms']['B']['dup_sheet'] * 100.0:.2f}%"
                self.assertIn(w2_s, doc, f"Missing {w2_s} in {doc_name}")
                self.assertIn(dup_s, doc, f"Missing {dup_s} in {doc_name}")

            self.assertIn(f"{p4_hf['holofield_v2']['total_fg_pixels']:,}", doc)
            self.assertIn(f"{p4_hf['holofield_v2']['valid_flat_pixels']:,}", doc)
            self.assertIn("481,911,692", doc)
            self.assertIn("197,392", doc)
            self.assertIn("46,865", doc)

        self.assertIn("CC BY-NC 4.0", readme)
        self.assertIn("arXiv:2304.02084", readme)
        self.assertTrue(callable(refine_fit_spiral_band_with_holofield))

        from ct_normal_contrast import evaluate_ct_normal_contrast

        sig_ct = inspect.signature(evaluate_ct_normal_contrast)
        rhb_src = (REPO_ROOT / "holofield" / "run_holofield_band.py").read_text(encoding="utf-8")
        ct_calls = [
            node
            for node in ast.walk(ast.parse(rhb_src))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "evaluate_ct_normal_contrast"
        ]
        self.assertEqual(len(ct_calls), 1)
        sig_ct.bind(
            {"Arm_A": REPO_ROOT, "HoloField_v2": REPO_ROOT},
            ct_zarr_uri="s3://example/ct.zarr",
            ct_level=2,
            umbilicus_l2_path=REPO_ROOT / "umb.json",
            z0=3200.0,
            z1=4200.0,
            edge=20.0,
            spliced=False,
        )

        expected_figs = (
            "paris4_multiband_cumulative_hero.jpg",
            "paris4_holofield_8192px_top_ink_ab.jpg",
            "paris4_holofield_ct_cross_section_ab.jpg",
            "pherc0343_9um_greek_ab_hero.jpg",
            "pherc0343_papyrus_fibers_and_cross_section_ab.jpg",
            "pherc0841_w00_control_ab.jpg",
        )
        for fn in expected_figs:
            fp = REPO_ROOT / "figures" / fn
            self.assertTrue(fp.is_file() and fp.stat().st_size > 80_000, f"Missing/empty hero figure {fn}")
        skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "build", "dist"}
        tot_bytes = sum(
            f.stat().st_size
            for f in REPO_ROOT.rglob("*")
            if f.is_file() and not any(part in skip_dirs or part.endswith(".egg-info") for part in f.parts)
        )
        self.assertLess(tot_bytes, 10 * 1024 * 1024)

    def test_fix1_uncompressed_tiff_default_and_imagecodecs_free_fallback(self) -> None:
        """Default TIFF export is uncompressed Baseline float32 (PIL/tifffile-safe) with pure-NumPy fallback."""
        rng = np.random.default_rng(7)
        zyx = np.stack(
            [
                np.linspace(10.0, 20.0, 6)[:, None] * np.ones((1, 8)),
                100.0 + rng.normal(0.0, 2.0, size=(6, 8)),
                200.0 + rng.normal(0.0, 2.0, size=(6, 8)),
            ],
            axis=-1,
        ).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            surf = TifxyzSurface(zyxs=zyx, scale_yx=(0.05, 0.05), voxel_size_um=9.6)
            save_tifxyz(surf, root / "w010")

            # Verify classic Baseline TIFF IFD tags directly (Compression=1, no Predictor=3, IEEE float32)
            raw = (root / "w010" / "x.tif").read_bytes()
            bom, magic, ifd_off = struct.unpack_from("<2sHI", raw, 0)
            self.assertEqual(bom, b"II")
            self.assertEqual(magic, 42)
            (ntags,) = struct.unpack_from("<H", raw, ifd_off)
            ifd_tags: dict[int, int] = {}
            for i in range(ntags):
                tag_id, ttype, count, raw_val = struct.unpack_from("<HHI4s", raw, ifd_off + 2 + i * 12)
                if count == 1 and ttype == 3:
                    (val,) = struct.unpack("<H", raw_val[:2])
                else:
                    (val,) = struct.unpack("<I", raw_val)
                ifd_tags[tag_id] = val
            self.assertEqual(ifd_tags[259], 1)   # Compression=None
            self.assertNotIn(317, ifd_tags)      # No Predictor=3 tag
            self.assertEqual(ifd_tags[258], 32)  # BitsPerSample=32
            self.assertEqual(ifd_tags[339], 3)   # SampleFormat=IEEE float32

            # Opportunistically check PIL.Image reopen if Pillow is installed in this environment
            try:
                from PIL import Image  # type: ignore[import-not-found]

                with Image.open(root / "w010" / "x.tif") as im:
                    np.testing.assert_allclose(np.asarray(im, dtype=np.float32), zyx[..., 2], atol=0.0)
            except ImportError:
                pass

            # Write a Deflate+Predictor=3 TIFF and mock tifffile raising ValueError (missing imagecodecs)
            p3_path = root / "pred3.tif"
            write_float32_tiff(p3_path, zyx[..., 2], compress=True, predictor3=True)
            fake_tifffile = types.ModuleType("tifffile")

            def _failing_imread(_bio):
                raise ValueError("Deflate/Predictor=3 requires the 'imagecodecs' package")

            fake_tifffile.imread = _failing_imread  # type: ignore[attr-defined]
            with mock.patch.dict(sys.modules, {"tifffile": fake_tifffile}):
                dec_uncomp = read_float32_tiff(root / "w010" / "x.tif")
                dec_pred3 = read_float32_tiff(p3_path)
            np.testing.assert_array_equal(dec_uncomp, zyx[..., 2])
            np.testing.assert_array_equal(dec_pred3, zyx[..., 2])

    def test_fix2_spliced_selection_and_area_cm2_without_voxel_size_um(self) -> None:
        """Select wNNN_spliced cleanly, preserve folder names/sidecars, and retain area_cm2 without voxel_size_um."""
        th = np.linspace(0.0, 1.5 * math.pi, 10)
        zz = np.linspace(100.0, 140.0, 6)
        zg, tg = np.meshgrid(zz, th, indexing="ij")
        umb = UmbilicusCurve(np.array([0.0, 200.0]), np.array([150.0, 150.0]), np.array([150.0, 150.0]))

        with tempfile.TemporaryDirectory() as tmp:
            band_in = Path(tmp) / "band_in"
            band_out = Path(tmp) / "band_out"
            band_in.mkdir()
            for wid, r0 in ((10, 30.0), (11, 45.0)):
                zyx = np.stack([zg, 150.0 + r0 * np.sin(tg), 150.0 + r0 * np.cos(tg)], axis=-1).astype(np.float32)
                for suffix, cm2 in (("", 2.50), ("_spliced", 4.75)):
                    name = f"w{wid:03d}{suffix}"
                    surf = TifxyzSurface(
                        zyxs=zyx,
                        scale_yx=(0.05, 0.05),
                        uuid=name,
                        voxel_size_um=None,
                        snap_conf=np.full(zyx.shape[:2], 0.9, dtype=np.float32),
                        winding=np.full(zyx.shape[:2], float(wid), dtype=np.float32),
                        extra_meta={"grid_rows": 6, "grid_cols": 10, "custom_tag": "villa_splice"},
                    )
                    save_tifxyz(surf, band_in / name)
                    # Strip voxel_size_um & area_vx2 and inject area_cm2 only (matching fit_spiral.py meta.json)
                    meta_p = band_in / name / "meta.json"
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    meta.pop("voxel_size_um", None)
                    meta.pop("area_vx2", None)
                    meta["area_cm2"] = cm2
                    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

            unspliced = load_band_windings(band_in, include_spliced=False)
            self.assertEqual([n for _, n, _ in unspliced], ["w010", "w011"])

            spliced_only = load_band_windings(band_in, spliced_only=True)
            self.assertEqual([n for _, n, _ in spliced_only], ["w010_spliced", "w011_spliced"])

            dedup_inc = load_band_windings(band_in, include_spliced=True, spliced_only=False)
            self.assertEqual([n for _, n, _ in dedup_inc], ["w010_spliced", "w011_spliced"])

            # Round-trip through snap + 3D normal clearance + save_tifxyz preserving names, sidecars, and area_cm2
            r_cyl = np.stack(
                [np.full((16, 4), 30.0, dtype=np.float64), np.full((16, 4), 45.0, dtype=np.float64)],
                axis=0,
            )
            apply_cylindrical_snap_to_windings(
                windings=spliced_only,
                umb=umb,
                z_grid=np.linspace(100.0, 140.0, 4),
                r_init_cyl=r_cyl,
                r_final_cyl=r_cyl + 1.0,
                out_dir=band_out,
            )
            snapped = load_band_windings(band_out, spliced_only=True)
            cleared, _ = project_exact_3d_normal_clearance(snapped, umb, n_iters=2, verbose=False)
            band_final = Path(tmp) / "band_final"
            for _, name, s_out in cleared:
                save_tifxyz(s_out, band_final / name)

            self.assertEqual(sorted(p.name for p in band_final.iterdir()), ["w010_spliced", "w011_spliced"])
            for name in ("w010_spliced", "w011_spliced"):
                meta_out = json.loads((band_final / name / "meta.json").read_text(encoding="utf-8"))
                self.assertAlmostEqual(float(meta_out["area_cm2"]), 4.75, places=4)
                self.assertNotIn("voxel_size_um", meta_out)
                self.assertEqual(meta_out["custom_tag"], "villa_splice")
                self.assertEqual(meta_out["grid_rows"], 6)
                self.assertTrue((band_final / name / "snap_conf.tif").is_file())
                self.assertTrue((band_final / name / "winding.tif").is_file())

    def test_fix3_preserve_valid_z0_first_slice_vertices(self) -> None:
        """Valid z=0.0 first-slice vertices survive load/snap/3D-clearance/save and pass raw mask parity."""
        th = np.linspace(0.0, 1.5 * math.pi, 12)
        zz = np.linspace(0.0, 30.0, 6)  # Row 0 has exact z == 0.0!
        zg, tg = np.meshgrid(zz, th, indexing="ij")
        umb = UmbilicusCurve(np.array([0.0, 50.0]), np.array([100.0, 100.0]), np.array([100.0, 100.0]))

        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "in_z0"
            mid_dir = Path(tmp) / "mid_z0"
            out_dir = Path(tmp) / "out_z0"
            in_dir.mkdir()
            for wid, r0 in ((10, 28.0), (11, 30.5)):
                zyx = np.stack([zg, 100.0 + r0 * np.sin(tg), 100.0 + r0 * np.cos(tg)], axis=-1).astype(np.float32)
                zyx[0, 0] = np.array([0.0, 0.0, 0.0], dtype=np.float32)    # Valid origin vertex (not -1,-1,-1)
                zyx[2, 3] = np.array([-1.0, -1.0, -1.0], dtype=np.float32) # Genuine invalid sentinel
                save_tifxyz(TifxyzSurface(zyxs=zyx, scale_yx=(0.05, 0.05)), in_dir / f"w{wid:03d}")

            ws_in = load_band_windings(in_dir)
            raw_masks = [read_raw_valid_mask(in_dir / name) for _, name, _ in ws_in]
            for (_, _, s), rm in zip(ws_in, raw_masks, strict=True):
                self.assertTrue(bool(np.all(rm[0, :])))  # Entire z==0 row is valid!
                self.assertFalse(bool(rm[2, 3]))
                np.testing.assert_array_equal(s.valid_vertex_mask, rm)
                self.assertAlmostEqual(s.bbox_xyz()[0][2], 0.0, places=5)

            r_cyl = np.stack(
                [np.full((16, 4), 28.0, dtype=np.float64), np.full((16, 4), 30.5, dtype=np.float64)],
                axis=0,
            )
            apply_cylindrical_snap_to_windings(
                windings=ws_in,
                umb=umb,
                z_grid=np.linspace(0.0, 30.0, 4),
                r_init_cyl=r_cyl,
                r_final_cyl=r_cyl + np.array([[[0.0]], [[1.5]]]),
                out_dir=mid_dir,
            )
            ws_mid = load_band_windings(mid_dir)
            ws_clr, _ = project_exact_3d_normal_clearance(ws_mid, umb, d_clear_vx=3.65, n_iters=4, verbose=False)
            for _, name, s_out in ws_clr:
                save_tifxyz(s_out, out_dir / name)

            ws_out = load_band_windings(out_dir)
            integrity = compute_mesh_integrity_stats(ws_out, windings_ref=ws_in, raw_ref_masks=raw_masks)
            self.assertTrue(integrity["exact_native_grid_parity"])
            self.assertTrue(integrity["exact_native_valid_mask_parity"])
            for (_, name, s_out), rm in zip(ws_out, raw_masks, strict=True):
                np.testing.assert_array_equal(read_raw_valid_mask(out_dir / name), rm)
                self.assertAlmostEqual(float(np.min(s_out.z[rm])), 0.0, places=5)

    def test_fix4_retains_fine_zarr_chunks_without_lossy_coarse_pruning(self) -> None:
        """Fine-level Zarr chunks with thin bright sheets are retained even when coarse mean-pyramid is zero."""
        fine_chunk = np.zeros((8, 16, 16), dtype=np.uint8)
        fine_chunk[4, 8, 12] = 255  # Thin 1-vx sheet whose integer-mean coarse level is 0!
        coarse_zero = np.zeros((1, 2, 2), dtype=np.uint8)

        fake_zattrs = json.dumps(
            {
                "multiscales": [
                    {
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [1.0, 1.0, 1.0]},
                                    {"type": "translation", "translation": [0.0, 0.0, 0.0]},
                                ],
                            },
                            {
                                "path": "4",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [8.0, 8.0, 8.0]},
                                    {"type": "translation", "translation": [0.0, 0.0, 0.0]},
                                ],
                            },
                        ]
                    }
                ]
            }
        ).encode("utf-8")
        fake_http = {
            ".zgroup": b'{"zarr_format": 2}',
            ".zattrs": fake_zattrs,
            "0/.zarray": json.dumps(
                {
                    "zarr_format": 2,
                    "shape": [8, 16, 16],
                    "chunks": [8, 16, 16],
                    "dtype": "|u1",
                    "fill_value": 0,
                    "order": "C",
                    "compressor": None,
                }
            ).encode("utf-8"),
            "4/.zarray": json.dumps(
                {
                    "zarr_format": 2,
                    "shape": [1, 2, 2],
                    "chunks": [1, 2, 2],
                    "dtype": "|u1",
                    "fill_value": 0,
                    "order": "C",
                    "compressor": None,
                }
            ).encode("utf-8"),
            "0/0.0.0": fine_chunk.tobytes(),
            "4/0.0.0": coarse_zero.tobytes(),
        }
        requested: list[str] = []

        def _fake_get(self_st, rel: str, allow_404: bool = False):
            requested.append(rel)
            return fake_http.get(rel), rel in fake_http

        with mock.patch.object(OMEZarrStreamer, "_http_get_bytes", autospec=True, side_effect=_fake_get):
            # Verify inspect_root caches both level_scales and level_translations consistently
            with OMEZarrStreamer("https://example.invalid/mock.zarr") as st:
                r1 = st.inspect_root()
                r2 = st.inspect_root()
                self.assertIn("level_translations", r1)
                self.assertIn("level_translations", r2)
                self.assertEqual(r1["level_translations"], r2["level_translations"])

            umb = UmbilicusCurve(np.array([0.0, 8.0]), np.array([8.0, 8.0]), np.array([8.0, 8.0]))
            _, profs = stream_cylindrical_ray_profiles_zarr(
                zarr_uri="https://example.invalid/mock.zarr",
                level="0",
                umb=umb,
                z_grid=np.array([4.0], dtype=np.float64),
                thetas=np.array([0.0], dtype=np.float64),
                r_min=0.0,
                r_max=6.0,
                profile_dr=1.0,
            )

        self.assertNotIn("4/0.0.0", requested)
        self.assertIn("0/0.0.0", requested)
        self.assertAlmostEqual(float(profs[0, 0, 4]), 255.0, places=3)

    def test_fix5_atomic_band_publish_refuses_inplace_and_rolls_back_on_error(self) -> None:
        """Band publishing refuses identical/ancestor overwrite, guards overwrite=False, and restores on BaseException."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "meshes" / "fitted_band"
            dest = root / "refined_band"
            src.mkdir(parents=True)
            (src / "sentinel.txt").write_text("input-original", encoding="utf-8")

            # Refuse both exact in-place and any ancestor directory containing meshes_dir
            with self.assertRaises(ValueError):
                refuse_inplace_band_dir(src, src)
            with self.assertRaises(ValueError):
                refuse_inplace_band_dir(src, src.parent)
            with self.assertRaises(ValueError):
                refuse_inplace_band_dir(src, root)
            with self.assertRaises(ValueError):
                refine_fit_spiral_band_with_holofield(
                    fitted_windings_dir=src,
                    umbilicus_json_path=root / "umb.json",
                    surface_zarr_uri="s3://unused/surf.zarr",
                    ct_zarr_uri="s3://unused/ct.zarr",
                    out_windings_dir=src.parent,
                    z0=100.0,
                    z1=200.0,
                )

            # Initial clean atomic publish
            with atomic_band_publish(dest, meshes_dir=src, overwrite=False) as st:
                (st / "w010_old.txt").write_text("v1", encoding="utf-8")
            self.assertTrue((dest / "w010_old.txt").is_file())

            # Refuse overwrite when overwrite=False
            with self.assertRaises(FileExistsError):
                with atomic_band_publish(dest, meshes_dir=src, overwrite=False):
                    pass

            # Simulate KeyboardInterrupt (BaseException) on 2nd os.replace (staging -> dest) and verify rollback!
            real_replace = os.replace
            calls = {"n": 0}

            def _flaky_replace(s_p, d_p):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise KeyboardInterrupt
                return real_replace(s_p, d_p)

            with mock.patch("tifxyz_io.os.replace", side_effect=_flaky_replace):
                with self.assertRaises(KeyboardInterrupt):
                    with atomic_band_publish(dest, meshes_dir=src, overwrite=True) as st:
                        (st / "w010_new.txt").write_text("v2", encoding="utf-8")

            self.assertEqual((dest / "w010_old.txt").read_text(encoding="utf-8"), "v1")
            self.assertFalse((dest / "w010_new.txt").exists())
            leftovers = [p.name for p in root.iterdir() if ".staging." in p.name or ".backup." in p.name]
            self.assertEqual(leftovers, [])

            # Clean overwrite=True replaces atomically without mixing old+new
            with atomic_band_publish(dest, meshes_dir=src, overwrite=True) as st:
                (st / "w010_new.txt").write_text("v2", encoding="utf-8")
            self.assertFalse((dest / "w010_old.txt").exists())
            self.assertEqual((dest / "w010_new.txt").read_text(encoding="utf-8"), "v2")

    def test_fix7_spliced_ct_contrast_prepublish_and_remesh_area_cm2_handoff(self) -> None:
        """Spliced CT contrast runs on _spliced folders before commit, and remesh forwards inferred area_cm2."""
        from ct_normal_contrast import _load_winding_grids

        th = np.linspace(0.0, 1.5 * math.pi, 10)
        zz = np.linspace(100.0, 140.0, 6)
        zg, tg = np.meshgrid(zz, th, indexing="ij")
        umb = UmbilicusCurve(np.array([0.0, 200.0]), np.array([150.0, 150.0]), np.array([150.0, 150.0]))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            band_in = root / "band_in"
            band_in.mkdir()
            zyx = np.stack([zg, 150.0 + 30.0 * np.sin(tg), 150.0 + 30.0 * np.cos(tg)], axis=-1).astype(np.float32)
            for suffix, cm2 in (("", 1.25), ("_spliced", 4.75)):
                name = f"w010{suffix}"
                save_tifxyz(TifxyzSurface(zyxs=zyx, scale_yx=(0.05, 0.05), uuid=name), band_in / name)
                meta_p = band_in / name / "meta.json"
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                meta.pop("voxel_size_um", None)
                meta.pop("area_vx2", None)
                meta["area_cm2"] = cm2
                meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

            # 1. ct_normal_contrast._load_winding_grids honors spliced=True vs spliced=False strictly
            unspl = _load_winding_grids(band_in, spliced=False)
            spl = _load_winding_grids(band_in, spliced=True)
            self.assertEqual([v[0] for v in unspl.values()], ["w010"])
            self.assertEqual([v[0] for v in spl.values()], ["w010_spliced"])

            # 2. Verify run_holofield_on_real_band invokes evaluate_ct_normal_contrast inside atomic_band_publish
            rhb_tree = ast.parse((REPO_ROOT / "holofield" / "run_holofield_band.py").read_text(encoding="utf-8"))
            found_inside_atomic = False
            for node in ast.walk(rhb_tree):
                if isinstance(node, ast.With):
                    is_atomic = any(
                        isinstance(item.context_expr, ast.Call)
                        and isinstance(item.context_expr.func, ast.Name)
                        and item.context_expr.func.id == "atomic_band_publish"
                        for item in node.items
                    )
                    if is_atomic:
                        for sub in ast.walk(node):
                            if (
                                isinstance(sub, ast.Call)
                                and isinstance(sub.func, ast.Name)
                                and sub.func.id == "evaluate_ct_normal_contrast"
                            ):
                                kw_names = {kw.arg for kw in sub.keywords}
                                self.assertIn("spliced", kw_names)
                                found_inside_atomic = True
            self.assertTrue(found_inside_atomic, "evaluate_ct_normal_contrast must run inside atomic_band_publish")

            # 3. Verify remesh export with forwarded inferred_cm2_per_vx2 emits valid area_cm2 for render_ink.py
            ws_spl = load_band_windings(band_in, include_spliced=True, spliced_only=True)
            src = ws_spl[0][2]
            self.assertIsNone(src.voxel_size_um)
            self.assertIsNotNone(src.inferred_cm2_per_vx2)
            assert src.inferred_cm2_per_vx2 is not None
            inferred_um = math.sqrt(src.inferred_cm2_per_vx2 * 1.0e8)

            r_grid = np.full((1, 32, 4), 30.0, dtype=np.float64)
            remesh_out = root / "remesh_out"
            export_cylindrical_windings_tifxyz(
                r_grid=r_grid,
                umb=umb,
                z_grid=np.linspace(100.0, 140.0, 4),
                out_dir=remesh_out,
                z_out_min=100.0,
                z_out_max=140.0,
                wid_offset=10,
                tag="holofield",
                spliced=True,
                voxel_size_um=inferred_um,
            )
            remesh_meta = json.loads((remesh_out / "w010_spliced_holofield" / "meta.json").read_text(encoding="utf-8"))
            self.assertIn("area_cm2", remesh_meta)
            self.assertGreater(float(remesh_meta["area_cm2"]), 0.0)

    def test_fix6_private_0700_sha256_native_lib_cache_security(self) -> None:
        """Native C++ cache uses user-private 0700 SHA-256 paths and rejects unsafe ownership/mode on POSIX."""
        with tempfile.TemporaryDirectory() as tmp:
            priv_dir = Path(tmp) / "priv_cache"
            with mock.patch.dict(os.environ, {"RECTO_FIELD_SNAP_CACHE_DIR": str(priv_dir)}):
                chosen = maxflow_bridge._build_cache_dir()
                self.assertEqual(chosen.resolve(), priv_dir.resolve())
                lib_p = maxflow_bridge._shared_lib_path(cache_dir=chosen)
                self.assertEqual(lib_p.parent.resolve(), priv_dir.resolve())
                self.assertRegex(lib_p.name, r"^maxflow_mit_[a-z0-9_]+_[0-9a-f]{16}\.(dll|so|dylib)$")
                self.assertNotIn("holosnap_mit_ext_", str(lib_p))

            # Verify POSIX safety checks reject world-writable dirs, wrong UIDs, and symlinks
            fake_dir_ok = types.SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_uid=1000)
            fake_dir_777 = types.SimpleNamespace(st_mode=stat.S_IFDIR | 0o777, st_uid=1000)
            fake_dir_uid = types.SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_uid=9999)
            fake_lnk = types.SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_uid=1000)
            fake_file_ok = types.SimpleNamespace(st_mode=stat.S_IFREG | 0o700, st_uid=1000)
            fake_file_gw = types.SimpleNamespace(st_mode=stat.S_IFREG | 0o720, st_uid=1000)

            dummy_dir = Path(tmp) / "d"
            dummy_lib = dummy_dir / "lib.so"
            with mock.patch.object(maxflow_bridge.os, "name", "posix"):
                with mock.patch.object(maxflow_bridge.os, "getuid", return_value=1000, create=True):
                    with mock.patch.object(maxflow_bridge.os, "lstat", return_value=fake_dir_ok):
                        self.assertTrue(maxflow_bridge._is_safe_private_dir(dummy_dir))
                    with mock.patch.object(maxflow_bridge.os, "lstat", return_value=fake_dir_777):
                        self.assertFalse(maxflow_bridge._is_safe_private_dir(dummy_dir))
                    with mock.patch.object(maxflow_bridge.os, "lstat", return_value=fake_dir_uid):
                        self.assertFalse(maxflow_bridge._is_safe_private_dir(dummy_dir))
                    with mock.patch.object(maxflow_bridge.os, "lstat", return_value=fake_lnk):
                        self.assertFalse(maxflow_bridge._is_safe_private_dir(dummy_dir))
                    with mock.patch.object(maxflow_bridge.os, "lstat", side_effect=[fake_dir_ok, fake_file_ok]):
                        self.assertTrue(maxflow_bridge._is_safe_shared_lib(dummy_lib))
                    with mock.patch.object(maxflow_bridge.os, "lstat", side_effect=[fake_dir_ok, fake_file_gw]):
                        self.assertFalse(maxflow_bridge._is_safe_shared_lib(dummy_lib))


    def test_fix8_console_script_entrypoint_exits_zero_cleanly(self) -> None:
        """Setuptools sys.exit(cli_main()) wrapper exits 0 with empty stderr (no dict printed to stderr)."""
        clean_env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
        clean_env["PYTHONPATH"] = str(REPO_ROOT)
        clean_env["CUDA_VISIBLE_DEVICES"] = ""
        cp = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from holosnap.__main__ import cli_main; "
                "sys.exit(cli_main(['--preset', 'v2-holofield', '--dry-run-config']))",
            ],
            cwd=tempfile.gettempdir(),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(cp.returncode, 0, f"Expected exit 0, got {cp.returncode}; stderr={cp.stderr!r}")
        self.assertEqual(cp.stderr.strip(), "")
        payload = json.loads(cp.stdout)
        self.assertEqual(payload["version"], "2.0.3")
        self.assertEqual(payload["preset"], "v2-holofield")


if __name__ == "__main__":
    unittest.main()
