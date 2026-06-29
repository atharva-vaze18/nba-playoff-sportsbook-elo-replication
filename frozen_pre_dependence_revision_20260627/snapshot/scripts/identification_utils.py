#!/usr/bin/env python3
"""Shared utilities for the prespecified within-franchise extension."""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# NumPy 2.2 on Apple Accelerate can emit stale matmul floating-status warnings
# even when the resulting matrices are finite. Every estimator below performs
# explicit finite-value checks, so suppress only this known warning text.
warnings.filterwarnings("ignore", category=RuntimeWarning, message=r".*encountered in matmul")


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "identification_extension"
BASELINE_OUT = ROOT / "outputs" / "generated"
MANUAL = ROOT / "data" / "manual"
SEED = 20260626
WILD_BOOTSTRAPS = 999

FRANCHISE_ALIASES = {
    "BRK": "BKN",
    "NJN": "BKN",
    "CHO": "CHA",
    "PHO": "PHX",
    "WAS": "WSH",
}


@dataclass
class RegressionResult:
    names: list[str]
    beta: np.ndarray
    vcov: np.ndarray
    se: np.ndarray
    t: np.ndarray
    p: np.ndarray
    residuals: np.ndarray
    fitted: np.ndarray
    n: int
    k: int
    cluster_counts: tuple[int, ...]
    x: np.ndarray
    y: np.ndarray


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def franchise_code(team: str) -> str:
    text = str(team).strip()
    return FRANCHISE_ALIASES.get(text, text)


def load_extension_dataset() -> pd.DataFrame:
    path = OUT / "analysis_dataset_with_transitions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run scripts/02_dynasty_transitions.py first: {path}")
    data = pd.read_csv(path, parse_dates=["date"])
    for col in [
        "is_playoff",
        "is_home",
        "neutral_or_unknown_home",
        "dynasty_mechanical",
        "dynasty_published_map",
        "ever_dynasty_mechanical",
    ]:
        if col in data:
            data[col] = data[col].astype(bool)
    return data


def add_model_fields(data: pd.DataFrame, dynasty_col: str) -> pd.DataFrame:
    df = data.copy()
    df["gap_pct"] = 100.0 * df["gap"].astype(float)
    df["dynasty"] = df[dynasty_col].astype(float)
    df["playoff"] = df["is_playoff"].astype(float)
    df["dynasty_x_playoff"] = df["dynasty"] * df["playoff"]
    df["home"] = df["is_home"].astype(float)
    df["unknown_home"] = df["neutral_or_unknown_home"].astype(float)
    df["elo_prob_sq"] = df["elo_prob"].astype(float) ** 2
    edges = np.linspace(0.0, 1.0, 11)
    df["elo_bin"] = pd.cut(
        df["elo_prob"].clip(0.0, 1.0), edges, include_lowest=True, right=True,
        labels=[f"{i:02d}" for i in range(1, 11)],
    ).astype(str)
    return df


def design_matrix(
    df: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
) -> tuple[np.ndarray, list[str]]:
    pieces = [pd.Series(1.0, index=df.index, name="Intercept")]
    pieces.extend(df[col].astype(float).rename(col) for col in numeric)
    for col in categorical:
        dummies = pd.get_dummies(df[col].astype(str), prefix=col, drop_first=True, dtype=float)
        if not dummies.empty:
            pieces.append(dummies)
    xdf = pd.concat(pieces, axis=1)
    constant = xdf.nunique(dropna=False) <= 1
    keep = ["Intercept"] + [col for col in xdf.columns if col != "Intercept" and not constant[col]]
    xdf = xdf.loc[:, keep]
    if xdf.columns.duplicated().any():
        raise AssertionError("Duplicate design-matrix columns")
    return xdf.to_numpy(float), list(xdf.columns)


def _cluster_meat(x: np.ndarray, residuals: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, int]:
    unique, inverse = np.unique(clusters.astype(str), return_inverse=True)
    scores = np.zeros((len(unique), x.shape[1]))
    np.add.at(scores, inverse, x * residuals[:, None])
    meat = scores.T @ scores
    if not np.isfinite(meat).all():
        raise FloatingPointError("Non-finite clustered score matrix")
    return meat, len(unique)


def _cluster_component(
    x: np.ndarray,
    residuals: np.ndarray,
    clusters: np.ndarray,
    xtx_inv: np.ndarray,
) -> tuple[np.ndarray, int]:
    meat, g = _cluster_meat(x, residuals, clusters)
    n, k = x.shape
    correction = (g / (g - 1.0)) * ((n - 1.0) / (n - k)) if g > 1 and n > k else 1.0
    return correction * xtx_inv @ meat @ xtx_inv, g


def fit_ols(
    y,
    x,
    names: list[str],
    cluster_a,
    cluster_b=None,
) -> RegressionResult:
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    cluster_a = np.asarray(cluster_a)
    keep = np.isfinite(y) & np.isfinite(x).all(axis=1)
    if cluster_b is not None:
        cluster_b = np.asarray(cluster_b)
    y, x, cluster_a = y[keep], x[keep], cluster_a[keep]
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise FloatingPointError("Non-finite values remain in regression inputs")
    if cluster_b is not None:
        cluster_b = cluster_b[keep]
    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    fitted = x @ beta
    residuals = y - fitted
    vcov_a, g_a = _cluster_component(x, residuals, cluster_a, xtx_inv)
    if cluster_b is None:
        vcov = vcov_a
        counts = (g_a,)
        dof = max(g_a - 1, 1)
    else:
        vcov_b, g_b = _cluster_component(x, residuals, cluster_b, xtx_inv)
        joint = np.array([f"{a}|{b}" for a, b in zip(cluster_a, cluster_b)])
        vcov_ab, _ = _cluster_component(x, residuals, joint, xtx_inv)
        vcov = vcov_a + vcov_b - vcov_ab
        counts = (g_a, g_b)
        dof = max(min(g_a, g_b) - 1, 1)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    if not all(np.isfinite(value).all() for value in [beta, vcov, se, residuals, fitted]):
        raise FloatingPointError("Non-finite regression result")
    t_stat = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    p_value = 2.0 * stats.t.sf(np.abs(t_stat), df=dof)
    return RegressionResult(
        names=names,
        beta=beta,
        vcov=vcov,
        se=se,
        t=t_stat,
        p=p_value,
        residuals=residuals,
        fitted=fitted,
        n=len(y),
        k=x.shape[1],
        cluster_counts=counts,
        x=x,
        y=y,
    )


def coefficient_record(
    result: RegressionResult,
    coefficient: str,
    **metadata,
) -> dict:
    idx = result.names.index(coefficient)
    estimate = float(result.beta[idx])
    se = float(result.se[idx])
    record = {
        **metadata,
        "coefficient": coefficient,
        "estimate_pct": estimate,
        "SE_pct": se,
        "ci_low_pct": estimate - 1.96 * se,
        "ci_high_pct": estimate + 1.96 * se,
        "t_stat": float(result.t[idx]),
        "p_value_cluster_t": float(result.p[idx]),
        "N": result.n,
        "parameters": result.k,
        "cluster_count_1": result.cluster_counts[0],
        "cluster_count_2": result.cluster_counts[1] if len(result.cluster_counts) > 1 else np.nan,
    }
    return record


def wild_cluster_pvalue(
    result: RegressionResult,
    clusters,
    tested_name: str,
    reps: int = WILD_BOOTSTRAPS,
    seed_offset: int = 0,
) -> float:
    """Restricted Rademacher wild-cluster bootstrap-t, batched for speed."""
    y, x = result.y, result.x
    clusters = np.asarray(clusters).astype(str)
    idx = result.names.index(tested_name)
    observed_t = abs(float(result.t[idx]))
    x_restricted = np.delete(x, idx, axis=1)
    xtx_r_inv = np.linalg.pinv(x_restricted.T @ x_restricted)
    beta_r = xtx_r_inv @ x_restricted.T @ y
    fitted_r = x_restricted @ beta_r
    residual_r = y - fitted_r

    xtx_inv = np.linalg.pinv(x.T @ x)
    leverage = x @ xtx_inv[:, idx]
    unique, inverse = np.unique(clusters, return_inverse=True)
    g = len(unique)
    correction = (g / (g - 1.0)) * ((len(y) - 1.0) / (len(y) - x.shape[1]))
    rng = np.random.default_rng(SEED + seed_offset + idx + len(y))
    hits = 0
    completed = 0
    batch_size = 50
    while completed < reps:
        batch = min(batch_size, reps - completed)
        weights_g = rng.choice([-1.0, 1.0], size=(g, batch))
        q = residual_r[:, None] * weights_g[inverse]
        beta_noise = xtx_inv @ (x.T @ q)
        beta_star = np.zeros((x.shape[1], batch))
        beta_star[:idx] = beta_r[:idx, None]
        beta_star[idx + 1 :] = beta_r[idx:, None]
        beta_star += beta_noise
        residual_star = q - x @ beta_noise
        cluster_scores = np.zeros((g, batch))
        np.add.at(cluster_scores, inverse, leverage[:, None] * residual_star)
        se_star = np.sqrt(correction * np.sum(cluster_scores**2, axis=0))
        t_star = np.divide(
            beta_star[idx], se_star, out=np.full(batch, np.nan), where=se_star > 0
        )
        if not np.isfinite(t_star).all():
            raise FloatingPointError("Non-finite wild-bootstrap statistic")
        hits += int(np.sum(np.abs(t_star) >= observed_t))
        completed += batch
    return (hits + 1.0) / (reps + 1.0)


def joint_wald(result: RegressionResult, coefficients: list[str], label: str) -> dict:
    indices = [result.names.index(name) for name in coefficients]
    beta = result.beta[indices]
    vcov = result.vcov[np.ix_(indices, indices)]
    statistic = float(beta.T @ np.linalg.pinv(vcov) @ beta)
    q = len(indices)
    f_stat = statistic / q
    dof_denom = max(result.cluster_counts[0] - 1, 1)
    return {
        "test": label,
        "coefficients": ";".join(coefficients),
        "restrictions": q,
        "wald_chi2": statistic,
        "F_stat": f_stat,
        "df_num": q,
        "df_denom": dof_denom,
        "p_value_F": float(stats.f.sf(f_stat, q, dof_denom)),
        "N": result.n,
        "clusters": result.cluster_counts[0],
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    values = np.asarray(p_values, float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    m = len(values)
    for rank, original_idx in enumerate(order):
        running = max(running, (m - rank) * values[original_idx])
        adjusted[original_idx] = min(running, 1.0)
    return adjusted.tolist()


def model_spec(model: str) -> tuple[list[str], list[str]]:
    common_cat = ["franchise", "season_end"]
    if model == "A_quadratic":
        return ["dynasty", "elo_prob", "elo_prob_sq", "home", "unknown_home", "playoff"], common_cat
    if model == "B_elo_bins":
        return ["dynasty", "home", "unknown_home", "playoff"], common_cat + ["elo_bin"]
    if model == "C_bins_interaction":
        return ["dynasty", "dynasty_x_playoff", "home", "unknown_home", "playoff"], common_cat + ["elo_bin"]
    raise ValueError(model)


def finite_number(value) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None
