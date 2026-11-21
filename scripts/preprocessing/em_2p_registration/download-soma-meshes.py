# %% [markdown]
# # Soma meshes of the matched EM cells
#
# For every matched cell of the EM-2p mapping sheet: the full nucleus mesh (`Latest NucID`) and the cell mesh
# (`Latest SegID`) cropped to +-10 um (xy) / +-12 um (z) around the nucleus centre -- enough for the soma
# without downloading whole neurons. Used by `soma-plane-check.py`.
#
# Saved as npz (vertices in nm, float32; faces int32) under `<workspace>/data/em-2p-soma-meshes/{nuc,soma}/<id>.npz`
# (~1.2 GB for 367 cells). Resumable: existing files are skipped; failures go to `failures.json`.
#
# Needs `cloudvolume`, which this repo's environment does not include: run it with an environment that has it
# (e.g. eyewire2-datajoint's `.venv`). It imports nothing from this repo. ~40 min with 2 threads; more threads
# make the meshing server return 500s.

# %%
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from cloudvolume import Bbox, CloudVolume

HERE = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SHEET = os.path.join(WORKSPACE, "data", "morphologies-ew2", "csv", "main_em_2p_mapping",
                     "Eyewire II Proofread Cells Main List - EM-2p-mapping 2026-11-21.csv")
OUT = os.path.join(WORKSPACE, "data", "em-2p-soma-meshes")
SEG = "graphene://middleauth+https://minnie.microns-daf.com/segmentation/table/stroeh_mouse_retina/"
VOX_NM = np.array([16, 16, 40])
HALF_NM = np.array([10000, 10000, 12000])
N_THREADS = 2

# %%
for d in ("nuc", "soma"):
    os.makedirs(os.path.join(OUT, d), exist_ok=True)

df = pd.read_csv(SHEET, dtype=str).dropna(subset=["Nuc Coords"]).drop_duplicates("Index")
jobs = []
for _, r in df.iterrows():
    c = np.array([float(v) for v in r["Nuc Coords"].split(",")])
    jobs.append(("nuc", int(r["Latest NucID"]), None))
    jobs.append(("soma", int(r["Latest SegID"]), c))
jobs = [j for j in jobs if not os.path.exists(os.path.join(OUT, j[0], f"{j[1]}.npz"))]
print(f"{len(df)} cells, {len(jobs)} meshes to download", flush=True)

cv = CloudVolume(SEG, use_https=True, progress=False)
assert tuple(cv.resolution) == tuple(VOX_NM), cv.resolution


# %%
def fetch(kind, sid, c):
    err = None
    for attempt in range(3):
        try:
            if kind == "nuc":
                m = cv.mesh.get(sid, remove_duplicate_vertices=True)[sid]
            else:
                half = HALF_NM / VOX_NM
                # clip to the volume: GCL2 sits at its z=0 edge, and an out-of-bounds box makes the server fail
                bb = Bbox.intersection(Bbox(np.floor(c - half).astype(int), np.ceil(c + half).astype(int)),
                                       cv.bounds)
                m = cv.mesh.get(sid, bounding_box=bb, remove_duplicate_vertices=True)[sid]
            if m is None or len(m.vertices) == 0:
                return kind, sid, "empty"
            np.savez_compressed(os.path.join(OUT, kind, f"{sid}.npz"), vertices=m.vertices.astype(np.float32),
                                faces=m.faces.astype(np.int32),
                                **({"centre_vox": c, "half_nm": HALF_NM} if c is not None else {}))
            return kind, sid, "ok"
        except Exception as exc:
            err = repr(exc)
            time.sleep(2 + 3 * attempt)
    return kind, sid, err


fails = {}
t0 = time.time()
with ThreadPoolExecutor(N_THREADS) as ex:
    futs = [ex.submit(fetch, *j) for j in jobs]
    for k, f in enumerate(as_completed(futs), 1):
        kind, sid, st = f.result()
        if st != "ok":
            fails[f"{kind}/{sid}"] = st
            print("FAIL", kind, sid, st[:200], flush=True)
        if k % 25 == 0:
            print(f"{k}/{len(jobs)} done, {time.time() - t0:.0f}s", flush=True)
with open(os.path.join(OUT, "failures.json"), "w") as fh:
    json.dump(fails, fh, indent=1)
print(f"done in {time.time() - t0:.0f}s, {len(fails)} failures", flush=True)
