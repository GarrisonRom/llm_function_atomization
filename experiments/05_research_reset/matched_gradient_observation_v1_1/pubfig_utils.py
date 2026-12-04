"""Reusable NumPy/Matplotlib helpers for the pubfig skill."""

from __future__ import annotations

import glob
import math
import os
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np


PALETTE_10 = [
    "#4C72B0",
    "#DD8452",
    "#55A868",
    "#C44E52",
    "#8172B3",
    "#937860",
    "#DA8BC3",
    "#7F7F7F",
    "#CCB974",
    "#64B5CD",
]


def apply_pubfig_style() -> None:
    """Apply the default compact, publication-oriented Matplotlib style."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.titlesize": 13,
            "axes.linewidth": 0.9,
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.8,
            "patch.linewidth": 0.8,
            "xtick.major.width": 0.9,
            "ytick.major.width": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": "white",
        }
    )


def get_colors(n: int) -> list:
    """Return a colorblind-friendly palette with deterministic expansion."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if n <= len(PALETTE_10):
        return PALETTE_10[:n]
    cmap = plt.get_cmap("tab20", n)
    return [cmap(i) for i in range(n)]


def save_figure(fig, name: str, out_dir: str | os.PathLike = ".", dpi: int = 300) -> list[Path]:
    """Save matching PDF, PNG, and SVG outputs and close the figure."""
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / name
    outputs = [base.with_suffix(ext) for ext in (".pdf", ".png", ".svg")]
    fig.savefig(outputs[0], bbox_inches="tight")
    fig.savefig(outputs[1], dpi=dpi, bbox_inches="tight")
    fig.savefig(outputs[2], bbox_inches="tight")
    plt.close(fig)
    return outputs


def gaussian_kde(data: np.ndarray, x: np.ndarray, bandwidth: float | None = None) -> np.ndarray:
    """Evaluate a one-dimensional Gaussian KDE using Silverman's bandwidth."""
    values = np.asarray(data, dtype=float)
    grid = np.asarray(x, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        raise ValueError("KDE requires at least two finite observations")
    if bandwidth is None:
        std = values.std(ddof=1)
        if not np.isfinite(std) or std <= 0:
            raise ValueError("KDE requires non-zero variance or an explicit bandwidth")
        bandwidth = 1.06 * std * values.size ** (-0.2)
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive")
    scaled = (grid[:, None] - values[None, :]) / bandwidth
    return np.mean(np.exp(-0.5 * scaled**2), axis=1) / (bandwidth * np.sqrt(2 * np.pi))


def welch_t_statistic(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return Welch's t statistic and Satterthwaite degrees of freedom."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if x.size < 2 or y.size < 2:
        raise ValueError("Welch's t statistic requires at least two values per group")
    v1, v2 = x.var(ddof=1), y.var(ddof=1)
    term1, term2 = v1 / x.size, v2 / y.size
    se2 = term1 + term2
    if se2 <= 0:
        raise ValueError("Welch's t statistic is undefined for zero pooled standard error")
    t_stat = (x.mean() - y.mean()) / math.sqrt(se2)
    df = se2**2 / (term1**2 / (x.size - 1) + term2**2 / (y.size - 1))
    return float(t_stat), float(df)


def welch_ttest(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float | None]:
    """Return t, df, and a SciPy p-value when SciPy is installed."""
    t_stat, df = welch_t_statistic(a, b)
    try:
        from scipy.stats import t as student_t
    except ImportError:
        return t_stat, df, None
    p_value = 2.0 * student_t.sf(abs(t_stat), df)
    return t_stat, df, float(p_value)


def pvalue_label(p_value: float | None) -> str:
    """Convert a p-value to a compact label without inventing missing values."""
    if p_value is None or not np.isfinite(p_value):
        return "p unavailable"
    if p_value < 0.001:
        return "p < 0.001"
    return f"p = {p_value:.3f}"


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return the coefficient of determination for paired finite values."""
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(truth) & np.isfinite(pred)
    truth, pred = truth[mask], pred[mask]
    if truth.size < 2:
        raise ValueError("R-squared requires at least two paired finite observations")
    ss_total = np.sum((truth - truth.mean()) ** 2)
    if ss_total <= 0:
        raise ValueError("R-squared is undefined for a constant target")
    return float(1.0 - np.sum((truth - pred) ** 2) / ss_total)


def significance_bracket(ax, x1: float, x2: float, y: float, label: str, height: float = 0.15) -> None:
    """Draw a labeled comparison bracket; compute the label before calling."""
    ax.plot([x1, x1, x2, x2], [y, y + height, y + height, y], color="#333333", lw=1.0)
    ax.text((x1 + x2) / 2, y + height, label, ha="center", va="bottom", color="#333333", fontsize=8.5)


def smart_annotate(ax, x: np.ndarray, y: np.ndarray, mode: str = "max", label: str | None = None,
                   color: str = "#C44E52", offset: tuple[float, float] = (5, 15)) -> int:
    """Annotate the finite global maximum or minimum and return its index."""
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    if mode not in {"max", "min"}:
        raise ValueError("mode must be 'max' or 'min'")
    if not np.any(np.isfinite(y_values)):
        raise ValueError("y contains no finite values")
    idx = int(np.nanargmax(y_values) if mode == "max" else np.nanargmin(y_values))
    text = label if label is not None else f"{y_values[idx]:.2f}"
    ax.annotate(
        text,
        xy=(x_values[idx], y_values[idx]),
        xytext=offset,
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": color, "lw": 1.2},
        fontsize=8.5,
        color=color,
    )
    return idx


def kaplan_meier(times: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calculate an unadjusted Kaplan-Meier step function."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    mask = np.isfinite(t) & np.isin(e, [0, 1])
    t, e = t[mask], e[mask]
    if t.size == 0 or np.any(t < 0):
        raise ValueError("times must contain non-negative finite observations")
    event_times = np.unique(t[e == 1])
    survival = 1.0
    step_t, step_s = [0.0], [1.0]
    for current in event_times:
        at_risk = int(np.sum(t >= current))
        events_at_time = int(np.sum((t == current) & (e == 1)))
        survival *= 1.0 - events_at_time / at_risk
        step_t.append(float(current))
        step_s.append(float(survival))
    return np.asarray(step_t), np.asarray(step_s)


def inverse_normal_cdf(probabilities: np.ndarray) -> np.ndarray:
    """Approximate standard-normal quantiles for plotting positions."""
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1 - 1e-12)
    a = np.asarray([2.515517, 0.802853, 0.010328])
    b = np.asarray([1.432788, 0.189269, 0.001308])
    tail = np.where(p < 0.5, p, 1 - p)
    z = np.sqrt(-2 * np.log(tail))
    correction = (a[0] + a[1] * z + a[2] * z**2) / (1 + b[0] * z + b[1] * z**2 + b[2] * z**3)
    quantiles = z - correction
    return np.where(p < 0.5, -quantiles, quantiles)


def qq_coordinates(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return theoretical normal quantiles and sorted finite observations."""
    observed = np.sort(np.asarray(data, dtype=float))
    observed = observed[np.isfinite(observed)]
    if observed.size < 2:
        raise ValueError("QQ coordinates require at least two finite observations")
    plotting_positions = (np.arange(1, observed.size + 1) - 0.5) / observed.size
    return inverse_normal_cdf(plotting_positions), observed


def force_layout(adjacency: np.ndarray, iterations: int = 200, seed: int = 42) -> np.ndarray:
    """Return deterministic Fruchterman-Reingold positions for a symmetric graph."""
    adj = np.asarray(adjacency, dtype=float)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1] or not np.allclose(adj, adj.T):
        raise ValueError("adjacency must be a square symmetric matrix")
    n = adj.shape[0]
    if n == 0:
        return np.empty((0, 2))
    rng = np.random.default_rng(seed)
    positions = rng.uniform(-1, 1, size=(n, 2))
    k = math.sqrt(1.0 / n)
    temperature = 1.0
    for _ in range(iterations):
        delta = positions[:, None, :] - positions[None, :, :]
        distance = np.linalg.norm(delta, axis=2) + np.eye(n) + 1e-8
        repulsion = (k**2 / distance**2)[..., None] * delta
        attraction = (distance / k)[..., None] * (-delta) * adj[..., None]
        force = repulsion.sum(axis=1) + attraction.sum(axis=1)
        force_norm = np.linalg.norm(force, axis=1, keepdims=True) + 1e-8
        positions += force / force_norm * np.minimum(force_norm, temperature)
        temperature *= 0.95
    return positions


def make_figure_index(fig_paths: Sequence[str | os.PathLike], out_path: str | os.PathLike,
                      title: str = "Figure Index", ncols: int = 3) -> Path:
    """Create a PDF index page from raster previews."""
    paths = [Path(path) for path in fig_paths]
    if not paths:
        raise ValueError("fig_paths must not be empty")
    nrows = math.ceil(len(paths) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.2), dpi=150, squeeze=False)
    flat_axes = axes.ravel()
    for axis, path in zip(flat_axes, paths):
        axis.imshow(mpimg.imread(path))
        axis.set_title(path.stem, fontsize=8, pad=4)
        axis.axis("off")
    for axis in flat_axes[len(paths):]:
        axis.axis("off")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)
    return destination


def discover_pngs(directory: str | os.PathLike, pattern: str = "fig*.png") -> list[Path]:
    """Return naturally sorted PNG paths for an index page."""
    return [Path(path) for path in sorted(glob.glob(str(Path(directory) / pattern)))]


apply_pubfig_style()
