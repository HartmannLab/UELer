"""Batch correction of cell-table marker columns with ComBat.

ComBat (Johnson, Li and Rabinovic, *Biostatistics* 2007) models each marker in
each batch as a shift and a scale of a common distribution, and estimates the
shift and scale with empirical Bayes: every batch's estimates are pulled
towards the average over markers, so a small batch is not over-corrected. This
is the parametric version without covariates, with the estimators of
``scanpy.pp.combat``.

There is no ground truth for batch correction. ComBat assumes that every batch
holds roughly the same mix of cell types; when the mix differs, part of the
real difference is removed with the batch effect. The corrected values are
therefore written as new columns beside the raw ones, so both can be compared.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = ["combat", "correct_batches", "DEFAULT_SUFFIX"]

#: Appended to a marker's name for its corrected column.
DEFAULT_SUFFIX = "_combat"
#: Stop the empirical-Bayes iteration when no estimate moves by more than this, relatively.
_CONVERGENCE = 1e-4
_MAX_ITERATIONS = 1000


def _inverse_gamma_priors(delta_hat: np.ndarray):
    """Method-of-moments ``(a, b)`` of the inverse-gamma prior on one batch's variances."""
    mean = float(np.mean(delta_hat))
    var = float(np.var(delta_hat, ddof=1)) if delta_hat.size > 1 else 0.0
    if not np.isfinite(var) or var <= 0:
        return None
    return (2 * var + mean ** 2) / var, (mean * var + mean ** 3) / var


def _shrink(values, g_hat, d_hat, g_bar, t2, a, b):
    """Iterate the posterior means of one batch's shift (gamma) and scale (delta)."""
    n = values.shape[0]
    g_old, d_old = g_hat.copy(), d_hat.copy()
    for _ in range(_MAX_ITERATIONS):
        g_new = (t2 * n * g_hat + d_old * g_bar) / (t2 * n + d_old)
        sum2 = ((values - g_new) ** 2).sum(axis=0)
        d_new = (0.5 * sum2 + b) / (n / 2.0 + a - 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            change = max(
                np.nanmax(np.abs(g_new - g_old) / np.abs(g_old)),
                np.nanmax(np.abs(d_new - d_old) / d_old),
            )
        g_old, d_old = g_new, d_new
        if not change > _CONVERGENCE:
            break
    return g_old, d_old


def combat(values, batches, *, parametric_prior: bool = True) -> np.ndarray:
    """ComBat-corrected copy of ``values`` (cells × markers), batches given per cell.

    Every batch needs at least two cells. Markers that do not vary are returned
    unchanged. With ``parametric_prior=False`` the batch estimates are used as
    they are, without empirical-Bayes shrinkage (also the fallback for a batch
    whose estimates cannot define a prior, such as a single marker).
    """
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("values must be a 2-D array of cells × markers")
    labels = pd.Series(np.asarray(batches)).astype(str).to_numpy()
    if labels.shape[0] != data.shape[0]:
        raise ValueError("there must be one batch label per cell")
    if not np.isfinite(data).all():
        raise ValueError("values must be finite; drop or fill missing values first")

    names, codes = np.unique(labels, return_inverse=True)
    if names.size < 2:
        raise ValueError("ComBat needs at least two batches")
    counts = np.bincount(codes)
    if counts.min() < 2:
        small = ", ".join(str(n) for n, c in zip(names, counts) if c < 2)
        raise ValueError(f"every batch needs at least two cells; too few in: {small}")

    corrected = data.copy()
    n_cells = data.shape[0]
    batch_means = np.vstack([data[codes == k].mean(axis=0) for k in range(names.size)])
    grand_mean = (counts / n_cells) @ batch_means
    var_pooled = ((data - batch_means[codes]) ** 2).mean(axis=0)
    varying = var_pooled > 0
    if not varying.any():
        return corrected

    scale = np.sqrt(var_pooled[varying])
    standard = (data[:, varying] - grand_mean[varying]) / scale

    gamma_hat = np.vstack([standard[codes == k].mean(axis=0) for k in range(names.size)])
    delta_hat = np.vstack([standard[codes == k].var(axis=0, ddof=1) for k in range(names.size)])
    gamma_star, delta_star = gamma_hat.copy(), delta_hat.copy()

    if parametric_prior and standard.shape[1] > 1:
        gamma_bar = gamma_hat.mean(axis=1)
        t2 = gamma_hat.var(axis=1)
        for k in range(names.size):
            priors = _inverse_gamma_priors(delta_hat[k])
            if priors is None:
                continue
            gamma_star[k], delta_star[k] = _shrink(
                standard[codes == k], gamma_hat[k], delta_hat[k], gamma_bar[k], t2[k], *priors
            )

    with np.errstate(divide="ignore", invalid="ignore"):
        adjusted = (standard - gamma_star[codes]) / np.sqrt(delta_star[codes])
    # A batch in which a marker is constant has no scale to divide by: shift it only.
    flat = ~np.isfinite(adjusted)
    adjusted[flat] = (standard - gamma_star[codes])[flat]
    corrected[:, varying] = adjusted * scale + grand_mean[varying]
    return corrected


def _transform(values: np.ndarray, cofactor: Optional[float]) -> np.ndarray:
    if cofactor is None:
        return values
    if cofactor <= 0:
        raise ValueError("the arcsinh cofactor must be positive")
    return np.arcsinh(values / float(cofactor))


def correct_batches(
    viewer,
    markers: Sequence[str],
    batch_column: str,
    *,
    arcsinh_cofactor: Optional[float] = None,
    suffix: str = DEFAULT_SUFFIX,
    overwrite: bool = False,
) -> List[str]:
    """Write ComBat-corrected copies of ``markers`` into the viewer's cell table.

    Cells are grouped by ``batch_column`` (a slide, a run, a patient). Each
    marker ``m`` gets a new column ``m + suffix``; the raw columns are kept.
    With ``arcsinh_cofactor``, values are transformed with ``arcsinh(x / c)``
    first and the corrected columns stay on that scale. Rows with a missing
    batch or marker value get no corrected value (NaN). An existing column of
    the same name is refused unless ``overwrite``. Returns the new column names.
    """
    from ueler.cell_table import ensure_table_columns

    markers = [str(m) for m in markers]
    if not markers:
        raise ValueError("choose at least one marker to correct")
    if batch_column in markers:
        raise ValueError("the batch column cannot also be a marker")
    targets = [m + suffix for m in markers]
    if not suffix:
        raise ValueError("the suffix must not be empty, or the raw columns would be replaced")

    table = ensure_table_columns(viewer, [batch_column, *markers])
    if table is None:
        raise ValueError("the viewer has no cell table")
    missing = [c for c in [batch_column, *markers] if c not in table.columns]
    if missing:
        raise ValueError(f"not in the cell table: {', '.join(missing)}")
    existing = [t for t in targets if t in table.columns]
    if existing and not overwrite:
        raise ValueError(f"already in the cell table: {', '.join(existing)}; pass overwrite=True to replace")

    numeric = table[markers].apply(pd.to_numeric, errors="coerce")
    usable = numeric.notna().all(axis=1).to_numpy() & table[batch_column].notna().to_numpy()
    values = _transform(numeric.to_numpy(dtype=np.float64)[usable], arcsinh_cofactor)
    corrected = combat(values, table[batch_column].to_numpy()[usable])

    table = table.copy()
    for column, target in enumerate(targets):
        out = np.full(len(table), np.nan)
        out[usable] = corrected[:, column]
        table[target] = out
    viewer.cell_table = table
    inform = getattr(viewer, "inform_plugins", None)
    if callable(inform):
        inform("on_cell_table_change")
    return targets
