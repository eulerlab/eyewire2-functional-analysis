# %% [markdown]
# # Does each field's 2p focal plane cut through every matched soma?
#
# Per field: robust plane z = a*x + b*y + c through the matched nucleus centres, refit leaving the tested cell
# out. Per matched ROI, with the meshes from `download-soma-meshes.py`:
#
# - **Soma / nucleus extent along the plane normal.** Lines along the normal through the nucleus centre (the
#   nucleus mesh's vertex centroid; the sheet coordinate can sit in a gap of a fragmented nucleus segment) and
#   4 parallel lines 1.5 um off it are intersected with the cell + nucleus mesh. Inside intervals follow from
#   the parity of the crossings: the cell segment wraps the nucleus segment, so their shared boundary is
#   crossed twice and cancels, giving the union. The extent is the widest interval containing the centre.
#   The plane cuts the soma if offset 0 lies inside; margin = distance to the nearer end (negative: misses).
# - **ROI inside the soma section.** The ROI's predicted position (`roi_match_check.csv`, leave-one-out affine)
#   vs the soma's section polygon at the plane. The cell meshes are stitched from chunks and not watertight,
#   so section outlines sometimes fail to close (tiny `soma_section_um2`); treat those rows with care.
#
# Writes `<workspace>/data/em-2p-soma-meshes/soma_plane_check.csv`. ~15 min.
#
# Result (2026-11-21 sheet): the plane cuts 365/373 somata (median soma thickness along the normal 7.9 um);
# the one clear miss is D80 (GCL0 ROI 81, 2.8 um), the others miss by <= 1.05 um.

# %%
import os

import numpy as np
import pandas as pd
import trimesh
from shapely.geometry import Point, Polygon

from eyewire2_functional_analysis.paths import PROJECT_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.abspath(os.path.join(PROJECT_ROOT, ".."))
SHEET = os.path.join(WORKSPACE, "data", "morphologies-ew2", "csv", "main_em_2p_mapping",
                     "Eyewire II Proofread Cells Main List - EM-2p-mapping 2026-11-21.csv")
MESH = os.path.join(WORKSPACE, "data", "em-2p-soma-meshes")
CHECK = os.path.join(HERE, "roi_match_check.csv")
OUT = os.path.join(MESH, "soma_plane_check.csv")
VOX_UM = np.array([0.016, 0.016, 0.040])
LINE_OFFSET_UM = 1.5  # parallel lines around the nucleus axis
AXIS_RADIUS_UM = 3.0  # faces farther from the axis are dropped before intersecting (speed)
GAP_UM = 0.3  # inside intervals closer than this are merged (mesh seams)

# %%
df = pd.read_csv(SHEET, dtype=str).dropna(subset=["Nuc Coords"])
df["xyz"] = [np.array([float(v) for v in s.split(",")]) * VOX_UM for s in df["Nuc Coords"]]
chk = pd.read_csv(CHECK).set_index(["field", "roi_id"])


def robust_plane(P, k=3.0):
    """z ~= a*x + b*y + c with iterative k-sigma trimming. Returns (coef, sigma)."""
    X = np.c_[P[:, :2], np.ones(len(P))]
    inl = np.ones(len(P), bool)
    for _ in range(20):
        c, *_ = np.linalg.lstsq(X[inl], P[inl, 2], rcond=None)
        r = P[:, 2] - X @ c
        s = np.sqrt(np.mean(r[inl] ** 2))
        new = np.abs(r) < k * s
        if (new == inl).all():
            break
        inl = new
    return c, s


def load(kind, sid):
    p = os.path.join(MESH, kind, f"{sid}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return trimesh.Trimesh(z["vertices"] / 1000.0, z["faces"], process=False)  # um


class Tri:
    """Triangles near an axis, for repeated line intersections (Moller-Trumbore, vectorized)."""

    def __init__(self, mesh, centre, n, radius=AXIS_RADIUS_UM):
        tri = mesh.vertices[mesh.faces]
        w = tri.mean(1) - centre
        tri = tri[np.linalg.norm(w - np.outer(w @ n, n), axis=1) < radius]
        self.v0, self.e1, self.e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]

    def hits(self, o, d):
        """Sorted parameters t where the line o + t*d crosses a triangle."""
        p = np.cross(d, self.e2)
        det = (self.e1 * p).sum(1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        s = o - self.v0
        u = (s * p).sum(1) * inv
        q = np.cross(s, self.e1)
        v = (q @ d) * inv
        t = (q * self.e2).sum(1) * inv
        return np.sort(t[ok & (u >= 0) & (v >= 0) & (u + v <= 1)])


def inside_intervals(th, gap=GAP_UM):
    """Parity intervals along a line from its sorted hits (outside at both far ends), merging small gaps."""
    out = []
    for lo, hi in ([th[i], th[i + 1]] for i in range(0, len(th) - 1, 2)):
        if out and lo - out[-1][1] < gap:
            out[-1][1] = hi
        else:
            out.append([lo, hi])
    return out


def extent(mesh, centre, n):
    """Widest inside interval containing t=0 over the axis and 4 parallel lines.
    Returns (lo, hi, n_lines_used, parity_ok); parity_ok is False if a line had an odd number of crossings."""
    u1 = np.cross(n, [1.0, 0, 0])
    u1 /= np.linalg.norm(u1)
    u2 = np.cross(n, u1)
    r = LINE_OFFSET_UM
    tri = Tri(mesh, centre, n)
    los, his, ok = [], [], True
    for o in [np.zeros(3), r * u1, -r * u1, r * u2, -r * u2]:
        th = tri.hits(centre + o, n)
        if len(th) % 2:  # open mesh (crop boundary / seam) on this line
            ok = False
            continue
        for lo, hi in inside_intervals(th):
            if lo <= 0 <= hi:
                los.append(lo)
                his.append(hi)
    if not los:
        return np.nan, np.nan, 0, ok
    return min(los), max(his), len(los), ok


def loops(path2d):
    """Filled polygons of a section's closed loops (polygons_full can fail on non-watertight meshes; the outer
    soma outline filled, ignoring holes, is what is needed)."""
    out = []
    for d in path2d.discrete:
        if len(d) < 4 or np.linalg.norm(d[0] - d[-1]) > 1e-3:
            continue
        try:
            p = Polygon(d).buffer(0)
        except Exception:
            continue
        if not p.is_empty:
            out.append(p if p.geom_type == "Polygon" else max(p.geoms, key=lambda q: q.area))
    return out


def section_polygon(mesh, origin, n, axis_pt):
    """Largest closed section loop of `mesh` in the plane (origin, n) that contains axis_pt, + its 3D->2D map."""
    s = mesh.section(plane_origin=origin, plane_normal=n)
    if s is None:
        return None, None
    s2, to3d = s.to_2D()
    to2d = np.linalg.inv(to3d)
    p2 = Point((to2d @ np.r_[axis_pt, 1])[:2])
    cand = [p for p in loops(s2) if p.contains(p2)]
    return (max(cand, key=lambda p: p.area) if cand else None), to2d


# %%
rows = []
for field, g in df.groupby("2p-Field"):
    cells = g.drop_duplicates("Index")
    P_all, idx_all = np.vstack(cells["xyz"].to_numpy()), cells["Index"].to_numpy()
    for _, r in g.iterrows():
        (a, b, c0), s_z = robust_plane(P_all[idx_all != r["Index"]])  # leave this cell out
        n = np.array([-a, -b, 1.0]) / np.sqrt(1 + a * a + b * b)

        def sd(p):  # signed distance to the plane, + = deeper
            return float((p - np.array([p[0], p[1], a * p[0] + b * p[1] + c0])) @ n)

        soma, nuc = load("soma", r["Latest SegID"]), load("nuc", r["Latest NucID"])
        xs = r["xyz"]
        x = nuc.vertices.mean(0) if nuc is not None else xs
        nuc_d = sd(x)
        axis_origin = x - nuc_d * n  # where the nucleus axis meets the focal plane
        rec = {"field": field, "roi": int(r["2p-ROI"]), "index": r["Index"], "plane_sigma_um": round(s_z, 2),
               "nuc_sheet_dz_um": round(sd(xs), 2), "nuc_centre_dz_um": round(nuc_d, 2),
               "centre_shift_um": round(float(np.linalg.norm(x - xs)), 2),
               "soma_status": "ok" if soma is not None else "no mesh",
               "nuc_status": "ok" if nuc is not None else "no mesh"}
        both = None if soma is None else (soma if nuc is None else trimesh.util.concatenate([soma, nuc]))
        for kind, mesh in [("nuc", nuc), ("soma", both)]:
            if mesh is None:
                continue
            lo, hi, nl, par = extent(mesh, x, n)
            rec[f"{kind}_lines"], rec[f"{kind}_parity_ok"] = nl, par
            if nl:
                lo, hi = nuc_d + lo, nuc_d + hi  # offsets from the focal plane
                rec.update({f"{kind}_lo_um": round(lo, 2), f"{kind}_hi_um": round(hi, 2),
                            f"{kind}_cut": bool(lo < 0 < hi), f"{kind}_margin_um": round(min(-lo, hi), 2)})
            else:
                rec[f"{kind}_status"] = "axis misses"
        if both is not None:
            poly, to2d = section_polygon(both, axis_origin, n, axis_origin)
            if poly is not None:
                rec["soma_section_um2"] = round(poly.area, 1)
                key = (field, int(r["2p-ROI"]))
                if key in chk.index and isinstance(chk.loc[key, "pred_em"], str):
                    pr = np.array([float(v) for v in chk.loc[key, "pred_em"].split(",")]) * VOX_UM
                    p2 = Point((to2d @ np.r_[pr[0], pr[1], a * pr[0] + b * pr[1] + c0, 1])[:2])
                    rec["roi_to_section_um"] = 0.0 if poly.contains(p2) else round(float(poly.exterior.distance(p2)), 2)
        rows.append(rec)
    print(field, "done", flush=True)

res = pd.DataFrame(rows)
res.to_csv(OUT, index=False)
print("wrote", OUT)

# %% [markdown]
# ## Summary

# %%
pd.set_option("display.width", 250)
ok = res[res["soma_lo_um"].notna()]
print(f"ROIs {len(res)}, soma extent found {len(ok)}; statuses {res['soma_status'].value_counts().to_dict()}")
print(f"lines with odd crossings (open mesh): {(~res['soma_parity_ok'].fillna(True).astype(bool)).sum()} ROIs")
th = ok["soma_hi_um"] - ok["soma_lo_um"]
print(f"soma thickness along the plane normal: median {th.median():.1f} um, "
      f"5-95% {th.quantile(.05):.1f}-{th.quantile(.95):.1f}")
print("\nper field: plane cuts soma / nucleus, median margin")
print(res.groupby("field").agg(n=("roi", "size"), soma_cut=("soma_cut", "sum"), nuc_cut=("nuc_cut", "sum"),
                               margin_med=("soma_margin_um", "median"),
                               roi_in_section=("roi_to_section_um", lambda v: f"{(v == 0).sum()}/{v.notna().sum()}")))
cols = ["field", "roi", "index", "nuc_centre_dz_um", "nuc_lo_um", "nuc_hi_um", "soma_lo_um", "soma_hi_um",
        "soma_margin_um", "soma_parity_ok", "soma_section_um2", "roi_to_section_um"]
print("\nplane misses the soma or within 1 um of its surface:")
print(res[(res["soma_margin_um"] < 1) | res["soma_lo_um"].isna()].sort_values("soma_margin_um")[cols]
      .to_string(index=False))
print("\nROI predicted centre > 1 um outside the soma section at the plane:")
print(res[res["roi_to_section_um"] > 1][cols].to_string(index=False))
