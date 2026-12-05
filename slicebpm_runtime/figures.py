"""Figures for the notebook: a step (what the scan shows against the reference and what the move table should do) and
a pair (the measured column against c x the model's). Each returns a matplotlib Figure, which a notebook cell shows."""
import numpy as np

from .config import CH

LABEL = {"x1": "x at 3156", "y1": "y at 3156", "x2": "x at 3218", "y2": "y at 3218"}


def _slices(r):
    """Slice centres (GeV) and the per-slice quantity names of each channel."""
    e = np.asarray(r["slice_edges_GeV"])
    return 0.5 * (e[:-1] + e[1:]), {ch: [f"{ch}[{i}]" for i in range(len(e) - 1)] for ch in CH}


def _figure():
    """A 2 x 2 figure, closed in pyplot so that a notebook cell shows the returned figure once (pyplot's import is
    what sets up a Jupyter kernel's figure display)."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, sharex=True, figsize=(11, 7), layout="constrained")
    plt.close(fig)
    return fig, axs


def step(r):
    """Per channel, x or y in each energy slice: this scan (with its noise), the reference, and this scan plus the
    move table's predicted change; drive - witness in each panel's title. The dotted line is the drive / witness cut
    (witness below it)."""
    centres, names = _slices(r)
    fig, axs = _figure()
    for ax, ch in zip(axs.flat, ("x1", "y1", "x2", "y2")):
        n = names[ch]
        now = np.array([r["measured"][k] for k in n])
        sig = np.array([r["sigma"][k] for k in n])
        ax.plot(centres, [r["reference"][k] for k in n], "s-", color="0.6", label="reference")
        ax.errorbar(centres, now, sig, fmt="o", color="k", capsize=2, label="this scan")
        ax.plot(centres, now + np.array([r["predicted_change"][k] for k in n]), "o--", mfc="none", color="tab:blue",
                label="after the move table (model)")
        ax.axvline(r["cut_GeV"], color="0.4", ls=":", lw=1, label="drive / witness cut")
        a = f"{ch}_align"
        target = "0" if r["objective"] == "overlap" else f"{r['reference'][a]:+.0f}"
        ax.set_title(f"{LABEL[ch]}: drive - witness {r['measured'][a]:+.0f} +- {r['sigma'][a]:.0f} um -> "
                     f"{r['measured'][a] + r['predicted_change'][a]:+.0f} (target {target})"
                     + ("" if a in r["selected"] else ", held"), fontsize=10)
        ax.set_ylabel("um")
    for ax in axs[1]:
        ax.set_xlabel("energy slice centre (GeV)")
    axs[0, 0].legend(fontsize=8)
    moved = "  ".join(f"{x} {v:+.0f}" for x, v in r["move_um"].items() if v) or "no move"
    fig.suptitle(f"{r['objective']}: {r['scan'].split('/')[-1]}\nmove table (um): {moved}", fontsize=11)
    return fig


def pair(r):
    """Per channel, the measured column in each energy slice (change per 100 um of GUI move, with its noise) against
    c x the model's column; c, its error and the shape's chi2 in the title."""
    centres, names = _slices(r)
    fig, axs = _figure()
    for ax, ch in zip(axs.flat, ("x1", "y1", "x2", "y2")):
        n = names[ch]
        ax.errorbar(centres, [100 * r["column"][k] for k in n], [100 * r["sigma"][k] for k in n], fmt="o", color="k",
                    capsize=2, label="measured (pair)")
        ax.plot(centres, [100 * r["model_column"][k] for k in n], "-", color="tab:blue", label=f"model x {r['c']:+.2f}")
        ax.axhline(0, color="0.8", lw=1)
        ax.axvline(r["cut_GeV"], color="0.4", ls=":", lw=1, label="drive / witness cut")
        a = f"{ch}_align"
        ax.set_title(f"{LABEL[ch]}: drive - witness {100 * r['column'][a]:+.1f} +- {100 * r['sigma'][a]:.1f} "
                     f"(model {100 * r['model_column'][a]:+.1f})", fontsize=10)
        ax.set_ylabel("um per 100 um")
    for ax in axs[1]:
        ax.set_xlabel("energy slice centre (GeV)")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(f"pair {r['axis']} (+-{r['h_um']:g} um): c {r['c']:+.2f} +- {r['c_err']:.2f}, shape chi2 "
                 f"{r['chi2_shape']:.1f}; {'counts' if r['counts'] else 'does NOT count'}: {r['source']}", fontsize=11)
    return fig
