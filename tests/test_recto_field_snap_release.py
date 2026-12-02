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
import subprocess
import sys
import tempfile
import unittest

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
    make_holofield_v2_config,  # noqa: F401
    project_exact_3d_normal_clearance,
    run_holofield_solver,
)
from holosnap import CoupledSheetSnap, CoupledSnapConfig, UmbilicusCurve, audit_sheet_topology  # noqa: E402,F401
from s3_zarr_streamer import OMEZarrStreamer  # noqa: E402,F401
from tifxyz_io import TifxyzSurface, load_tifxyz, save_tifxyz  # noqa: E402,F401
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
        self.assertEqual(p2["version"], "2.0.0")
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


if __name__ == "__main__":
    unittest.main()
