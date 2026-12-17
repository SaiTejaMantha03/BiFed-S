"""Rényi Differential Privacy (RDP) Moments Accountant for BiFed-S FL.

Implements exact analytical RDP composition for the Gaussian mechanism under
full participation (q = 1.0) and Poisson subsampling (0 < q < 1, Wang et al. /
Mironov et al. numerical binomial bound for integer orders), plus Balle et al.
(2020) optimal conversion from (alpha, RDP)-DP to (epsilon, delta)-DP.

Wait-free pure NumPy/SciPy implementation (no external Opacus dependency).
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List

import numpy as np
from scipy import special


def rdp_gaussian_full(alpha: float, sigma: float) -> float:
    """Exact RDP of order alpha > 1 for Gaussian mechanism (q = 1.0)."""
    if sigma <= 0.0:
        return float("inf")
    return alpha / (2.0 * (sigma ** 2))


def rdp_gaussian_subsampled(alpha: int, q: float, sigma: float) -> float:
    """Upper bound on subsampled Gaussian RDP for integer alpha >= 2 (Mironov 2019).

    Uses log-space binomial expansion:
      A_alpha = sum_{k=0}^alpha C(alpha, k) (1-q)^(alpha-k) q^k exp(k(k-1)/(2*sigma^2))
      RDP = log(A_alpha) / (alpha - 1)
    """
    if sigma <= 0.0:
        return float("inf")
    if q >= 1.0:
        return rdp_gaussian_full(float(alpha), sigma)
    if q <= 0.0:
        return 0.0

    log_terms = []
    log_q = math.log(q)
    log_1mq = math.log(1.0 - q)
    for k in range(alpha + 1):
        log_comb = float(special.gammaln(alpha + 1) - special.gammaln(k + 1) - special.gammaln(alpha - k + 1))
        log_pk = log_comb + (alpha - k) * log_1mq + k * log_q
        log_ek = (k * (k - 1)) / (2.0 * (sigma ** 2))
        log_terms.append(log_pk + log_ek)

    log_sum = float(special.logsumexp(log_terms))
    return max(0.0, log_sum / (alpha - 1))


def rdp_to_dp(orders: Iterable[float], rdp_values: Iterable[float], delta: float) -> Dict[str, float]:
    """Convert (alpha, rdp) curve to tight (epsilon, delta)-DP (Balle et al. 2020)."""
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    log_1_delta = math.log(1.0 / delta)
    best_eps = float("inf")
    best_alpha = float("nan")
    for alpha, rdp in zip(orders, rdp_values):
        if alpha <= 1.0 or math.isinf(rdp):
            continue
        # Balle et al. (2020) Theorem 21 tightening over Mironov (2017)
        eps_balle = rdp + (
            log_1_delta + (alpha - 1.0) * math.log(1.0 - 1.0 / alpha) - math.log(alpha)
        ) / (alpha - 1.0)
        eps_mironov = rdp + log_1_delta / (alpha - 1.0)
        eps = max(0.0, min(eps_balle, eps_mironov))
        if eps < best_eps:
            best_eps = eps
            best_alpha = float(alpha)
    return {"epsilon": float(best_eps), "delta": float(delta), "opt_alpha": best_alpha}


def compute_fl_epsilon(
    sigma: float,
    steps: int,
    sample_rate: float = 1.0,
    delta: float = 1e-5,
) -> Dict[str, float]:
    """Compute (epsilon, delta)-DP guarantee for T FL rounds with noise multiplier sigma."""
    if sigma <= 0.0:
        return {"epsilon": float("inf"), "delta": float(delta), "opt_alpha": float("nan")}
    if sample_rate >= 1.0:
        # Continuous grid of orders for tight optimization under full participation
        orders = np.concatenate([
            np.linspace(1.01, 2.0, 50),
            np.linspace(2.05, 64.0, 200),
            np.linspace(65.0, 512.0, 100),
        ])
        rdps = [steps * rdp_gaussian_full(float(a), sigma) for a in orders]
    else:
        orders = list(range(2, 129))
        rdps = [steps * rdp_gaussian_subsampled(int(a), sample_rate, sigma) for a in orders]
    res = rdp_to_dp(orders, rdps, delta=delta)
    res["sigma"] = float(sigma)
    res["steps"] = int(steps)
    res["sample_rate"] = float(sample_rate)
    return res


def format_privacy_table(sigmas: List[float], steps: int, sample_rate: float = 1.0, delta: float = 1e-5) -> List[Dict[str, float]]:
    return [compute_fl_epsilon(s, steps=steps, sample_rate=sample_rate, delta=delta) for s in sigmas]
