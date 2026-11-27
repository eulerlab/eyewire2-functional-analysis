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
# # QC of the mouse-cam RFs (`fit_mc_rfs.py`, v2: ON / OFF filters)
#
# Reads `df_eyewire2_roi_level_mc_rf_v2.parquet` and plots
# - `mc_rf_summary`: validation correlation and fraction of non-zero weights vs. the penalty (thin lines = ROIs,
#   thick = median, split by `qfilt`), the selected penalty, the test correlation, the test correlation vs. the
#   response reliability, and the linear fraction of the ON / OFF filters;
# - `mc_rf_examples`: sRFs of the four filters (green / UV, ON / OFF) with the 2-sigma ellipses of the DoG center (solid)
#   and surround (dotted), and their tRFs (ON solid, OFF dashed), for example ROIs, the best ROIs and ON-OFF candidates.
# Figures go to `figures/` next to this script.

# %%
import os

import matplotlib.pyplot as plt
import numpy as np

from eyewire2_functional_analysis import data_loader, receptive_fields as rf, style
from eyewire2_functional_analysis.stimulus import mouse_cam as mc

style.set_rc_params()

HERE = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
FIG_DIR = os.path.join(HERE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
CH_COLORS = {'green': 'forestgreen', 'uv': 'darkviolet'}
POLARITIES = ('on', 'off')
FILTERS = [f'{ch}_{pol}' for pol in POLARITIES for ch in mc.MC_CHANNELS]
MIN_SURROUND_VOL = 0.1  # draw the surround ellipse only if its volume relative to the center (w k^2) is at least this
EXAMPLES = [('GCL0', 5), ('GCL0', 68), ('GCL0', 10), ('GCL1', 46), ('GCL2', 54), ('GCL3', 26), ('GCL4', 63),
            ('GCL0', 9)]
N_BEST = 8  # additionally plot the ROIs with the best test correlation
N_ONOFF = 4  # and, among the top quarter by test correlation, those with the lowest linear fraction (ON-OFF candidates)

# %%
df_rois = data_loader.load_df_rois().reset_index(drop=True)
df = data_loader.load_df_mc_rfs(file=data_loader.MC_RF_V2_FILE).merge(
    df_rois[['experimenter', 'date', 'exp_num', 'field', 'roi_id', 'qfilt', 'supergroup']],
    on=['experimenter', 'date', 'exp_num', 'field', 'roi_id'], validate='one_to_one')
alphas = df.mc_rf_alphas.iloc[0]
df['lin_frac'] = df[[f'mc_rf_{ch}_lin_frac' for ch in mc.MC_CHANNELS]].mean(axis=1)
print(f'{len(df)} ROIs, {df.qfilt.sum()} pass qfilt, {(df.mc_rf_best_alpha_idx < 0).sum()} without a valid RF')
print(f'Not converged: {np.mean(np.stack(df.mc_rf_converged) == 0):.1%} of the path fits, '
      f'{np.mean(~df.mc_rf_refit_converged.astype(bool)):.1%} of the refits')
df.groupby('qfilt')[['mc_rf_test_cc', 'mc_rf_test_cc_norm', 'mc_test_reliability']].median().round(3)

# %%
fig, axs = plt.subplots(1, 6, figsize=(20, 3))
for ax, col, ylabel in zip(axs[:2], ['mc_rf_val_cc', 'mc_rf_frac_nonzero'],
                           ['validation correlation', 'fraction non-zero weights']):
    for qfilt, c in ((True, 'C3'), (False, 'gray')):
        if not (df.qfilt == qfilt).any():
            continue
        vals = np.stack(df.loc[df.qfilt == qfilt, col])
        ax.plot(alphas, vals.T, c=c, lw=0.3, alpha=0.15)
        ax.plot(alphas, np.nanmedian(vals, axis=0), c=c, lw=2, marker='o', ms=3, label=f'qfilt={qfilt}')
    ax.set(xscale='log', xlabel='alpha / alpha_max', ylabel=ylabel)
axs[0].legend(fontsize=7)
for qfilt, c in ((True, 'C3'), (False, 'gray')):
    d = df[df.qfilt == qfilt]
    axs[2].hist(d.mc_rf_best_alpha_idx, bins=np.arange(-1.5, len(alphas)), color=c, alpha=0.6)
    axs[3].hist(d.mc_rf_test_cc.dropna(), bins=np.linspace(-0.2, 1, 25), color=c, alpha=0.6)
    axs[4].scatter(d.mc_test_reliability, d.mc_rf_test_cc, s=4, color=c, alpha=0.6)
    axs[5].hist(d.lin_frac.dropna(), bins=np.linspace(0, 1, 21), color=c, alpha=0.6)
r_max = float(np.nanmax(df.mc_test_reliability.clip(lower=0))) if df.mc_test_reliability.notna().any() else 1.
r = np.linspace(0, r_max, 50)
axs[4].plot(r, np.sqrt(r), c='k', lw=0.8, ls=':', label='cc_norm = 1')
axs[4].legend(fontsize=7)
axs[2].set(xlabel='selected alpha idx (-1: none)', ylabel='# ROIs')
axs[3].set(xlabel='test correlation (refit)', ylabel='# ROIs')
axs[4].set(xlabel='test repeat reliability', ylabel='test correlation')
axs[5].set(xlabel='linear fraction (mean green / UV)\n0: ON-OFF, 0.5: one polarity, 1: linear', ylabel='# ROIs')
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'mc_rf_summary.pdf'))
plt.savefig(os.path.join(FIG_DIR, 'mc_rf_summary.png'), dpi=120)
plt.show()


# %%
def dog_params(row, f):
    return {k.removeprefix(f'mc_rf_{f}_dog_'): v for k, v in row.items() if k.startswith(f'mc_rf_{f}_dog_')}


def plot_rf(row, axs):
    """sRFs (green ON, UV ON, green OFF, UV OFF) on a common color scale, and the tRFs of all filters scaled by their
    sRF amplitude (ON solid, OFF dashed)."""
    srfs = {f: row[f'mc_rf_{f}_srf'] for f in FILTERS}
    finite = [np.nanmax(np.abs(s)) for s in srfs.values() if np.any(np.isfinite(s))]
    vabsmax = max(finite) if finite else 1.
    for ax, f in zip(axs[:4], FILTERS):
        ch = f.split('_')[0]
        if np.any(np.isfinite(srfs[f])):
            ax.imshow(srfs[f], cmap='RdBu_r', vmin=-vabsmax, vmax=vabsmax)
            rf.draw_srf_fit(ax, dog_params(row, f), srfs[f].shape, CH_COLORS[ch], min_surround_vol=MIN_SURROUND_VOL)
        ax.set(xticks=[], yticks=[])
        ax.set_title(f.replace('_', ' '), fontsize=5, pad=1)
    ax = axs[4]
    rf_time = row.mc_rf_trf_t0 + np.arange(row[f'mc_rf_{FILTERS[0]}_trf'].size) * row.mc_rf_trf_dt
    ax.axhline(0, c='lightgray', lw=0.5)
    ax.axvline(0, c='lightgray', lw=0.5)
    for f in FILTERS:
        ch, pol = f.split('_')
        if np.any(np.isfinite(srfs[f])):
            ax.plot(rf_time, row[f'mc_rf_{f}_trf'] * np.nanmax(np.abs(srfs[f])), c=CH_COLORS[ch], lw=0.8,
                    ls='-' if pol == 'on' else '--')
    ax.set(yticks=[], xticks=[-1, 0])


ex_idx = [df.index[(df.field == f) & (df.roi_id == r)][0] for f, r in EXAMPLES
          if ((df.field == f) & (df.roi_id == r)).any()]
best_idx = [i for i in df.sort_values('mc_rf_test_cc', ascending=False).index if i not in ex_idx][:N_BEST]
good = df[(df.mc_rf_test_cc >= df.mc_rf_test_cc.quantile(0.75)) & ~df.index.isin(ex_idx + best_idx)]
onoff_idx = list(good.sort_values('lin_frac').index[:N_ONOFF])
rows = df.loc[ex_idx + best_idx + onoff_idx]
n_cols = 3
n_rows = int(np.ceil(len(rows) / n_cols))
fig = plt.figure(figsize=(4.8 * n_cols, 1.3 * n_rows))
outer = fig.add_gridspec(n_rows, n_cols, hspace=0.8, wspace=0.12)
for k, (_, row) in enumerate(rows.iterrows()):
    inner = outer[k // n_cols, k % n_cols].subgridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.6], wspace=0.06)
    axs = [fig.add_subplot(inner[0, j]) for j in range(5)]
    plot_rf(row, axs)
    axs[0].text(0, 1.35, f'{row.field} {row.roi_id} {row.supergroup}: test cc {row.mc_rf_test_cc:.2f} '
                f'(norm {row.mc_rf_test_cc_norm:.2f}), alpha {row.mc_rf_best_alpha:.2g}, lin. frac. {row.lin_frac:.2f}',
                transform=axs[0].transAxes, fontsize=6)
plt.savefig(os.path.join(FIG_DIR, 'mc_rf_examples.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(FIG_DIR, 'mc_rf_examples.png'), dpi=120, bbox_inches='tight')
plt.show()
