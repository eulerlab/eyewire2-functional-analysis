# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: ew2-func
#     language: python
#     name: ew2-func
# ---

# %% [markdown]
# # Mouse-cam RFs: v1 vs v2
#
# v1 (`df_eyewire2_roi_level_mc_rf.parquet`): one linear filter per color channel, movie binned to 28 x 28 pixels of
# 25 um, 14 spatial B-splines per axis, penalty selected on the test data, Gaussian DoG center prior (SD 100 um).
# v2 (`fit_mc_rfs.py`): ON and OFF filters on the rectified temporal derivative of the movie, 56 x 56 pixels of 12.5 um,
# 28 spatial B-splines per axis, penalty selected on a validation split and refitted, DoG center prior flat within
# 100 um and Gaussian (SD 50 um) beyond.
#
# v2 is read from its parquet if it exists, else from the per-ROI cache of `fit_mc_rfs.py` (e.g. a partial test run;
# `V2_CACHE_KEY`: settings key, None = the most recent one).
#
# Figures (`figures/`):
# - `compare_examples`: per ROI the v1 sRFs (green, UV) and tRFs, and the v2 sRFs (green / UV, ON / OFF) and tRFs, all
#   on the same 700 um stimulus window (movie coordinates, zoomed to +-`VIEW_UM`), with the 2-sigma DoG ellipses.
# - `compare_summary`: test correlation v1 vs v2, RF center diameter v1 vs v2 with the resolution limits, the effect of
#   the new center prior on the v1 sRFs, and the linear fraction of the v2 RFs by functional supergroup.

# %%
import glob
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eyewire2_functional_analysis import data_loader, receptive_fields as rf, style
from eyewire2_functional_analysis.stimulus import mouse_cam as mc

style.set_rc_params()

HERE = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
FIG_DIR = os.path.join(HERE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
CACHE_ROOT = os.path.join(HERE, 'results', 'cache_v2')
V2_CACHE_KEY = None
KEY_COLS = ['experimenter', 'date', 'exp_num', 'field', 'roi_id']
CH_COLORS = {'green': 'forestgreen', 'uv': 'darkviolet'}
FILTERS_V2 = [f'{ch}_{pol}' for pol in ('on', 'off') for ch in mc.MC_CHANNELS]
VIEW_UM = 250.  # half-width of the sRF panels
R2_MIN = 0.5  # DoG r2 of the chosen channel / filter for the size comparison
N_EXAMPLES = 12

# %%
df_rois = data_loader.load_df_rois().reset_index(drop=True)
roi_cols = KEY_COLS + ['qfilt', 'supergroup']
v1 = data_loader.load_df_mc_rfs().merge(df_rois[roi_cols], on=KEY_COLS, validate='one_to_one')


def load_v2():
    path = os.path.join(data_loader.DATA_2P, data_loader.MC_RF_V2_FILE)
    if os.path.exists(path):
        print(f'v2 from {path}')
        return data_loader.load_df_mc_rfs(file=data_loader.MC_RF_V2_FILE)
    key_dirs = [d for d in glob.glob(os.path.join(CACHE_ROOT, '*')) if os.path.isdir(d)]
    key_dir = (os.path.join(CACHE_ROOT, V2_CACHE_KEY) if V2_CACHE_KEY
               else max(key_dirs, key=lambda d: max(os.path.getmtime(f) for f in glob.glob(os.path.join(d, '*.pkl')))))
    rows = []
    for f in glob.glob(os.path.join(key_dir, '*.pkl')):
        with open(f, 'rb') as fh:
            d = pickle.load(fh)
        if 'key' in d:
            rows.append(dict(d['key'], **d['row']))
    print(f'v2 from the cache {key_dir}: {len(rows)} ROIs')
    return pd.DataFrame(rows)


v2 = load_v2().merge(df_rois[roi_cols], on=KEY_COLS, validate='one_to_one')
both = v1[roi_cols + ['mc_rf_best_cc']].merge(v2[KEY_COLS + ['mc_rf_test_cc']], on=KEY_COLS, validate='one_to_one')
v1i, v2i = v1.set_index(KEY_COLS, drop=False), v2.set_index(KEY_COLS, drop=False)
print(f'{len(v1)} ROIs in v1, {len(v2)} in v2, {len(both)} in both')


# %%
def window_coords(srf, px_um):
    """Pixel centers (um, relative to the window center) and the imshow extent of a movie-coordinate image."""
    n = srf.shape[0]
    c = (np.arange(n) - (n - 1) / 2) * px_um
    h = n * px_um / 2
    return c, (-h, h, h, -h)


def dog_params(row, name):
    return {k.removeprefix(f'mc_rf_{name}_dog_'): v for k, v in row.items() if k.startswith(f'mc_rf_{name}_dog_')}


def center_diam_um(row, name, px_um):
    """Equivalent diameter of the 2-sigma ellipse of the DoG center."""
    return 4 * np.sqrt(row[f'mc_rf_{name}_dog_sx'] * row[f'mc_rf_{name}_dog_sy']) * px_um


def best_filter(row, names):
    r2 = [row[f'mc_rf_{n}_dog_r2'] for n in names]
    r2 = [x if np.isfinite(x) else -np.inf for x in r2]
    return names[int(np.argmax(r2))], max(r2)


def draw_srfs(axs, row, names, px_um, vabsmax=None):
    srfs = [row[f'mc_rf_{n}_srf'] for n in names]
    finite = [np.nanmax(np.abs(s)) for s in srfs if np.any(np.isfinite(s))]
    vabsmax = vabsmax or (max(finite) if finite else 1.)
    for ax, n, s in zip(axs, names, srfs):
        ax.set(xticks=[], yticks=[], xlim=(-VIEW_UM, VIEW_UM), ylim=(VIEW_UM, -VIEW_UM))
        ax.set_title(n.replace('_', ' '), fontsize=5, pad=1)
        if not np.any(np.isfinite(s)):
            continue
        c, extent = window_coords(s, px_um)
        ax.imshow(s, cmap='RdBu_r', vmin=-vabsmax, vmax=vabsmax, extent=extent, interpolation='none')
        rf.draw_srf_fit(ax, dog_params(row, n), s.shape, CH_COLORS[n.split('_')[0]], xs=c, ys=c)


def draw_trfs(ax, row, names, styles):
    rf_time = row.mc_rf_trf_t0 + np.arange(row[f'mc_rf_{names[0]}_trf'].size) * row.mc_rf_trf_dt
    ax.axhline(0, c='lightgray', lw=0.5)
    ax.axvline(0, c='lightgray', lw=0.5)
    for n, ls in zip(names, styles):
        s = row[f'mc_rf_{n}_srf']
        if np.any(np.isfinite(s)):
            ax.plot(rf_time, row[f'mc_rf_{n}_trf'] * np.nanmax(np.abs(s)), c=CH_COLORS[n.split('_')[0]], lw=0.8, ls=ls)
    ax.set(yticks=[], xticks=[-1, 0])
    ax.tick_params(labelsize=5)


# %% [markdown]
# ## Example ROIs

# %%
ex = both.sort_values('mc_rf_best_cc', ascending=False).head(N_EXAMPLES)
fig = plt.figure(figsize=(11, 1.25 * len(ex)))
gs = fig.add_gridspec(len(ex), 9, width_ratios=[1, 1, 1.5, 0.35, 1, 1, 1, 1, 1.5], wspace=0.06, hspace=0.9)
for i, (_, row) in enumerate(ex.iterrows()):
    a1 = [fig.add_subplot(gs[i, j]) for j in range(3)]
    a2 = [fig.add_subplot(gs[i, j]) for j in range(4, 9)]
    rv1, rv2 = v1i.loc[tuple(row[KEY_COLS])], v2i.loc[tuple(row[KEY_COLS])]
    draw_srfs(a1[:2], rv1, list(mc.MC_CHANNELS), rv1.mc_rf_pixel_size_um)
    draw_trfs(a1[2], rv1, list(mc.MC_CHANNELS), ['-', '-'])
    draw_srfs(a2[:4], rv2, FILTERS_V2, rv2.mc_rf_pixel_size_um)
    draw_trfs(a2[4], rv2, FILTERS_V2, ['-', '-', '--', '--'])
    lin = np.nanmean([rv2[f'mc_rf_{ch}_lin_frac'] for ch in mc.MC_CHANNELS])
    a1[0].text(0, 1.38, f'{row.field} ROI {row.roi_id} ({row.supergroup})   v1: test cc {rv1.mc_rf_best_cc:.2f} '
               f'(penalty chosen on test)', transform=a1[0].transAxes, fontsize=6)
    a2[0].text(0, 1.38, f'v2: test cc {rv2.mc_rf_test_cc:.2f}, norm. {rv2.mc_rf_test_cc_norm:.2f}, '
               f'lin. frac. {lin:.2f}', transform=a2[0].transAxes, fontsize=6)
fig.suptitle(f'v1 (left: green, UV, tRFs) vs v2 (right: ON green, ON UV, OFF green, OFF UV, tRFs ON solid / OFF '
             f'dashed); sRF panels +-{VIEW_UM:.0f} um around the stimulus center, movie coordinates', y=1.0, fontsize=8)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(FIG_DIR, f'compare_examples.{ext}'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## Summary
#
# Center prior: the v1 sRFs (green + UV jointly, as in v1) refitted with the old prior (Gaussian, SD 100 um) and the
# new one (flat within 100 um, SD 50 um beyond); distance of the center of the better-fitted channel from the window
# center. ROIs with `qfilt` and v1 test cc >= 0.1.

# %%
px1 = float(v1.mc_rf_pixel_size_um.iloc[0])
prior_rows = []
for _, row in v1[v1.qfilt & (v1.mc_rf_best_cc >= 0.1)].iterrows():
    srfs = np.stack([row[f'mc_rf_{ch}_srf'] for ch in mc.MC_CHANNELS])
    if not np.all(np.isfinite(srfs)):
        continue
    rec = dict(zip(KEY_COLS, row[KEY_COLS]))
    for name, kw in [('old', dict(center_prior_sd=100. / px1)),
                     ('new', dict(center_prior_sd=50. / px1, center_prior_radius=100. / px1))]:
        _, ps = rf.fit_srfs(srfs, center_prior_weight=0.05, coupling_weight=0.05, **kw)
        k = int(np.argmax([p['r2'] if np.isfinite(p['r2']) else -np.inf for p in ps]))
        n = srfs.shape[1]
        rec[f'{name}_dist_um'] = np.hypot(ps[k]['x0'] - (n - 1) / 2, ps[k]['y0'] - (n - 1) / 2) * px1
        rec[f'{name}_r2'] = ps[k]['r2']
    prior_rows.append(rec)
df_prior = pd.DataFrame(prior_rows)
print(f'center prior: {len(df_prior)} ROIs; median distance old {df_prior.old_dist_um.median():.0f} um, '
      f'new {df_prior.new_dist_um.median():.0f} um')

# %%
floors = {}
for name, (n_px, px, df_s) in {'v1': (28, 25., 14), 'v2': (56, 12.5, 28)}.items():
    b = rf.bspline_basis(n_px, df_s)[:, df_s // 2]
    _, p = rf.fit_srfs(np.stack([np.outer(b, b)] * 2), center_prior_weight=0.)
    floors[name] = 4 * np.sqrt(p[0]['sx'] * p[0]['sy']) * px

sizes = []
for _, row in both.iterrows():
    rv1, rv2 = v1i.loc[tuple(row[KEY_COLS])], v2i.loc[tuple(row[KEY_COLS])]
    f1, r21 = best_filter(rv1, list(mc.MC_CHANNELS))
    f2, r22 = best_filter(rv2, FILTERS_V2)
    sizes.append(dict(roi_id=row.roi_id, field=row.field, d1=center_diam_um(rv1, f1, rv1.mc_rf_pixel_size_um),
                      d2=center_diam_um(rv2, f2, rv2.mc_rf_pixel_size_um), ok=(r21 >= R2_MIN) & (r22 >= R2_MIN)))
df_size = pd.DataFrame(sizes)

fig, axs = plt.subplots(1, 4, figsize=(15, 3.4))
ax = axs[0]
ax.scatter(both.mc_rf_best_cc, both.mc_rf_test_cc, s=10,
           c=['C1' if 'ON-OFF' in str(s) else 'k' for s in both.supergroup])
lim = (min(-0.1, ax.get_xlim()[0]), 0.8)
ax.plot(lim, lim, 'k:', lw=0.8)
ax.set(xlim=lim, ylim=lim, xlabel='v1 test cc (penalty chosen on test)', ylabel='v2 test cc (unbiased)',
       title='Prediction (orange: ON-OFF supergroup)')
ax = axs[1]
d = df_size[df_size.ok]
ax.scatter(d.d1, d.d2, s=10, c='k')
m = max(400, np.nanmax(df_size[['d1', 'd2']].to_numpy()) * 1.05) if len(df_size) else 400
ax.plot([0, m], [0, m], 'k:', lw=0.8)
ax.axvline(floors['v1'], c='C0', lw=0.8, ls='--', label=f'v1 limit {floors["v1"]:.0f} um')
ax.axhline(floors['v2'], c='C3', lw=0.8, ls='--', label=f'v2 limit {floors["v2"]:.0f} um')
ax.set(xlim=(0, m), ylim=(0, m), xlabel='v1 RF center diameter (um)', ylabel='v2 RF center diameter (um)',
       title=f'RF center size (DoG r2 >= {R2_MIN} in both, n = {len(d)})')
ax.legend(fontsize=6, frameon=False)
ax = axs[2]
ax.scatter(df_prior.old_dist_um, df_prior.new_dist_um, s=6, c='k', alpha=0.6)
m = np.nanmax(df_prior[['old_dist_um', 'new_dist_um']].to_numpy()) * 1.05
ax.plot([0, m], [0, m], 'k:', lw=0.8)
ax.axhline(100, c='C3', lw=0.8, ls='--')
ax.axvline(100, c='C3', lw=0.8, ls='--')
ax.set(xlim=(0, m), ylim=(0, m), xlabel='old prior: center distance (um)', ylabel='new prior: center distance (um)',
       title=f'Center prior on the v1 sRFs (n = {len(df_prior)})')
ax = axs[3]
v2['lin_frac'] = v2[[f'mc_rf_{ch}_lin_frac' for ch in mc.MC_CHANNELS]].mean(axis=1)
for grp, c in [('ON-OFF', 'C1'), ('other', 'k')]:
    sel = v2.supergroup.astype(str).str.contains('ON-OFF') == (grp == 'ON-OFF')
    ax.hist(v2.loc[sel, 'lin_frac'].dropna(), bins=np.linspace(0, 1, 21), color=c, alpha=0.6, label=grp)
ax.set(xlabel='v2 linear fraction (mean green / UV)\n0: ON-OFF, 0.5: one polarity, 1: linear', ylabel='# ROIs',
       title='ON / OFF filters')
ax.legend(fontsize=6, frameon=False)
plt.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(FIG_DIR, f'compare_summary.{ext}'), dpi=150, bbox_inches='tight')
plt.show()
