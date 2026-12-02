// SPDX-License-Identifier: MIT
// Exact 3D AABB-Grid Point-to-Triangle Query matching `score_ab.point_triangle_distance` (float64).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _WIN32
#define EXPORT_API extern "C" __declspec(dllexport)
#else
#define EXPORT_API extern "C"
#endif

namespace {

inline double point_tri_dist_sq(
    const double* p,
    const double* a,
    const double* b,
    const double* c
) {
    const double ab0 = b[0] - a[0], ab1 = b[1] - a[1], ab2 = b[2] - a[2];
    const double ac0 = c[0] - a[0], ac1 = c[1] - a[1], ac2 = c[2] - a[2];
    const double ap0 = p[0] - a[0], ap1 = p[1] - a[1], ap2 = p[2] - a[2];
    const double d1 = ab0 * ap0 + ab1 * ap1 + ab2 * ap2;
    const double d2 = ac0 * ap0 + ac1 * ap1 + ac2 * ap2;
    if (d1 <= 0.0 && d2 <= 0.0) {
        return ap0 * ap0 + ap1 * ap1 + ap2 * ap2;
    }

    const double bp0 = p[0] - b[0], bp1 = p[1] - b[1], bp2 = p[2] - b[2];
    const double d3 = ab0 * bp0 + ab1 * bp1 + ab2 * bp2;
    const double d4 = ac0 * bp0 + ac1 * bp1 + ac2 * bp2;
    if (d3 >= 0.0 && d4 <= d3) {
        return bp0 * bp0 + bp1 * bp1 + bp2 * bp2;
    }

    const double cp0 = p[0] - c[0], cp1 = p[1] - c[1], cp2 = p[2] - c[2];
    const double d5 = ab0 * cp0 + ab1 * cp1 + ab2 * cp2;
    const double d6 = ac0 * cp0 + ac1 * cp1 + ac2 * cp2;
    if (d6 >= 0.0 && d5 <= d6) {
        return cp0 * cp0 + cp1 * cp1 + cp2 * cp2;
    }

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 && (d1 - d3) != 0.0) {
        const double t = d1 / (d1 - d3);
        const double q0 = a[0] + t * ab0 - p[0];
        const double q1 = a[1] + t * ab1 - p[1];
        const double q2 = a[2] + t * ab2 - p[2];
        return q0 * q0 + q1 * q1 + q2 * q2;
    }

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 && (d2 - d6) != 0.0) {
        const double t = d2 / (d2 - d6);
        const double q0 = a[0] + t * ac0 - p[0];
        const double q1 = a[1] + t * ac1 - p[1];
        const double q2 = a[2] + t * ac2 - p[2];
        return q0 * q0 + q1 * q1 + q2 * q2;
    }

    const double va = d3 * d6 - d5 * d4;
    const double denom_bc = (d4 - d3) + (d5 - d6);
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 && denom_bc != 0.0) {
        const double t = (d4 - d3) / denom_bc;
        const double q0 = b[0] + t * (c[0] - b[0]) - p[0];
        const double q1 = b[1] + t * (c[1] - b[1]) - p[1];
        const double q2 = b[2] + t * (c[2] - b[2]) - p[2];
        return q0 * q0 + q1 * q1 + q2 * q2;
    }

    const double denom = va + vb + vc;
    if (denom != 0.0 && std::isfinite(denom)) {
        const double v = vb / denom;
        const double w = vc / denom;
        const double q0 = a[0] + v * ab0 + w * ac0 - p[0];
        const double q1 = a[1] + v * ab1 + w * ac1 - p[1];
        const double q2 = a[2] + v * ab2 + w * ac2 - p[2];
        if (std::isfinite(q0) && std::isfinite(q1) && std::isfinite(q2)) {
            return q0 * q0 + q1 * q1 + q2 * q2;
        }
    }

    const double da = ap0 * ap0 + ap1 * ap1 + ap2 * ap2;
    const double db = bp0 * bp0 + bp1 * bp1 + bp2 * bp2;
    const double dc = cp0 * cp0 + cp1 * cp1 + cp2 * cp2;
    return std::min({da, db, dc});
}

}  // namespace

struct SpatialTriGrid {
    double origin[3];
    double inv_cell;
    int64_t dims[3];
    double max_dist;
    int64_t n_tris;
    std::vector<double> tris;     // n_tris * 9
    std::vector<int64_t> wids;    // n_tris
    std::vector<int64_t> offsets; // n_cells + 1
    std::vector<int32_t> items;   // CSR triangle indices
};

EXPORT_API void* fast_mesh_build(
    const double* tris_zyx,  // (T, 3, 3) contiguous float64
    const int64_t* wids,     // (T,) contiguous int64
    int64_t n_tris,
    double max_dist,
    double cell_size
) {
    auto* g = new SpatialTriGrid();
    g->n_tris = n_tris;
    g->max_dist = max_dist;
    g->inv_cell = 1.0 / cell_size;
    g->tris.assign(tris_zyx, tris_zyx + n_tris * 9);
    g->wids.assign(wids, wids + n_tris);

    if (n_tris == 0) {
        g->dims[0] = g->dims[1] = g->dims[2] = 0;
        return g;
    }

    double bmin[3] = {1e30, 1e30, 1e30};
    double bmax[3] = {-1e30, -1e30, -1e30};
    for (int64_t t = 0; t < n_tris; ++t) {
        const double* tri = tris_zyx + t * 9;
        for (int v = 0; v < 3; ++v) {
            for (int k = 0; k < 3; ++k) {
                bmin[k] = std::min(bmin[k], tri[v * 3 + k]);
                bmax[k] = std::max(bmax[k], tri[v * 3 + k]);
            }
        }
    }
    const double pad = max_dist + 1e-6;
    for (int k = 0; k < 3; ++k) {
        g->origin[k] = bmin[k] - pad;
        g->dims[k] = std::max<int64_t>(1, static_cast<int64_t>(std::floor((bmax[k] + pad - g->origin[k]) * g->inv_cell)) + 1);
    }

    const int64_t n_cells = g->dims[0] * g->dims[1] * g->dims[2];
    g->offsets.assign(n_cells + 1, 0);

    auto tri_cell_bounds = [&](int64_t t, int64_t c0[3], int64_t c1[3]) {
        const double* tri = tris_zyx + t * 9;
        for (int k = 0; k < 3; ++k) {
            const double lo = std::min({tri[k], tri[3 + k], tri[6 + k]}) - pad;
            const double hi = std::max({tri[k], tri[3 + k], tri[6 + k]}) + pad;
            c0[k] = std::clamp<int64_t>(static_cast<int64_t>(std::floor((lo - g->origin[k]) * g->inv_cell)), 0, g->dims[k] - 1);
            c1[k] = std::clamp<int64_t>(static_cast<int64_t>(std::floor((hi - g->origin[k]) * g->inv_cell)), 0, g->dims[k] - 1);
        }
    };

    for (int64_t t = 0; t < n_tris; ++t) {
        int64_t c0[3], c1[3];
        tri_cell_bounds(t, c0, c1);
        for (int64_t iz = c0[0]; iz <= c1[0]; ++iz) {
            for (int64_t iy = c0[1]; iy <= c1[1]; ++iy) {
                const int64_t base = (iz * g->dims[1] + iy) * g->dims[2];
                for (int64_t ix = c0[2]; ix <= c1[2]; ++ix) {
                    g->offsets[base + ix + 1]++;
                }
            }
        }
    }

    for (int64_t i = 0; i < n_cells; ++i) {
        g->offsets[i + 1] += g->offsets[i];
    }
    g->items.resize(g->offsets[n_cells]);
    std::vector<int64_t> cursor(g->offsets.begin(), g->offsets.end() - 1);

    for (int64_t t = 0; t < n_tris; ++t) {
        int64_t c0[3], c1[3];
        tri_cell_bounds(t, c0, c1);
        for (int64_t iz = c0[0]; iz <= c1[0]; ++iz) {
            for (int64_t iy = c0[1]; iy <= c1[1]; ++iy) {
                const int64_t base = (iz * g->dims[1] + iy) * g->dims[2];
                for (int64_t ix = c0[2]; ix <= c1[2]; ++ix) {
                    g->items[cursor[base + ix]++] = static_cast<int32_t>(t);
                }
            }
        }
    }
    return g;
}

EXPORT_API void fast_mesh_free(void* handle) {
    delete static_cast<SpatialTriGrid*>(handle);
}

EXPORT_API void fast_mesh_query(
    const void* handle,
    const double* pts_zyx,  // (N, 3) float64
    int64_t n_pts,
    double* out_dist,       // (N,) float64
    int64_t* out_win        // (N,) int64
) {
    const auto* g = static_cast<const SpatialTriGrid*>(handle);
    const double inf = std::numeric_limits<double>::infinity();
    if (g->n_tris == 0) {
        for (int64_t i = 0; i < n_pts; ++i) {
            out_dist[i] = inf;
            out_win[i] = -1;
        }
        return;
    }
    const double max_d2 = g->max_dist * g->max_dist;

#pragma omp parallel for schedule(dynamic, 4096)
    for (int64_t i = 0; i < n_pts; ++i) {
        const double* p = pts_zyx + i * 3;
        const int64_t iz = static_cast<int64_t>(std::floor((p[0] - g->origin[0]) * g->inv_cell));
        const int64_t iy = static_cast<int64_t>(std::floor((p[1] - g->origin[1]) * g->inv_cell));
        const int64_t ix = static_cast<int64_t>(std::floor((p[2] - g->origin[2]) * g->inv_cell));
        if (iz < 0 || iz >= g->dims[0] || iy < 0 || iy >= g->dims[1] || ix < 0 || ix >= g->dims[2]) {
            out_dist[i] = inf;
            out_win[i] = -1;
            continue;
        }
        const int64_t cid = (iz * g->dims[1] + iy) * g->dims[2] + ix;
        const int64_t beg = g->offsets[cid];
        const int64_t end = g->offsets[cid + 1];

        double best_d2 = max_d2;
        int32_t best_t = -1;
        for (int64_t k = beg; k < end; ++k) {
            const int32_t t = g->items[k];
            const double* tri = g->tris.data() + static_cast<int64_t>(t) * 9;
            // Fast per-triangle AABB pre-reject before full Ericson test
            const double min_z = std::min({tri[0], tri[3], tri[6]}) - g->max_dist;
            if (p[0] < min_z) continue;
            const double max_z = std::max({tri[0], tri[3], tri[6]}) + g->max_dist;
            if (p[0] > max_z) continue;
            const double min_y = std::min({tri[1], tri[4], tri[7]}) - g->max_dist;
            if (p[1] < min_y) continue;
            const double max_y = std::max({tri[1], tri[4], tri[7]}) + g->max_dist;
            if (p[1] > max_y) continue;
            const double min_x = std::min({tri[2], tri[5], tri[8]}) - g->max_dist;
            if (p[2] < min_x) continue;
            const double max_x = std::max({tri[2], tri[5], tri[8]}) + g->max_dist;
            if (p[2] > max_x) continue;

            const double d2 = point_tri_dist_sq(p, tri, tri + 3, tri + 6);
            if (d2 < best_d2 || (d2 == best_d2 && (best_t < 0 || t < best_t))) {
                best_d2 = d2;
                best_t = t;
            }
        }
        if (best_t >= 0) {
            out_dist[i] = std::sqrt(best_d2);
            out_win[i] = g->wids[best_t];
        } else {
            out_dist[i] = inf;
            out_win[i] = -1;
        }
    }
}
