"""Byzantine-robust server aggregation strategies for BiFed-S Flower FL.

Implements pure NumPy aggregation primitives and a Flower Strategy subclass
(inheriting FedProx) supporting plug-and-play server defenses:
  - ``fedavg`` / ``fedprox``: standard sample-weighted averaging
  - ``norm_clip``: server-side L2 update-delta norm clipping before averaging
  - ``centered_clipping``: stateful Centered Clipping (Karimireddy et al., 2021)
  - ``rfa``: Robust Federated Aggregation via Weiszfeld Geometric Median (Pillutla et al., 2022)
  - ``trimmed_mean``: coordinate-wise Trimmed Mean (Yin et al., 2018)
  - ``krum``: single-client Krum selection (Blanchard et al., 2017)
  - ``multi_krum``: top-m Krum selection + weighted averaging
  - ``fltrust``: server-root directional trust + magnitude normalization (Cao et al., 2021)

All methods operate on client update deltas (w_k - w_global) relative to the
round's broadcast global parameters so pre-existing parameter scales never
distort clipping, distances, or cosine trust calculations.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from flwr.common import (
    FitIns,
    FitRes,
    NDArrays,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedProx


def flatten_ndarrays(arrays: Sequence[np.ndarray]) -> np.ndarray:
    if not arrays:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in arrays])


def unflatten_like(vec: np.ndarray, template: Sequence[np.ndarray]) -> NDArrays:
    out: NDArrays = []
    offset = 0
    for ref in template:
        size = int(np.prod(ref.shape))
        part = vec[offset : offset + size].reshape(ref.shape).astype(ref.dtype, copy=False)
        out.append(part)
        offset += size
    return out


def _norm_weights(sample_counts: Sequence[int], n: int) -> np.ndarray:
    w = np.asarray(sample_counts, dtype=np.float64)
    if len(w) != n or w.sum() <= 0:
        w = np.ones(n, dtype=np.float64)
    return w / w.sum()


def aggregate_norm_clip(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    sample_counts: Sequence[int],
    clip_norm: float = 2.0,
) -> Tuple[NDArrays, Dict[str, Any]]:
    """Clip each client's update delta L2 norm to ``clip_norm`` before weighted averaging.

    If ``clip_norm <= 0``, uses adaptive median-norm clipping across the round's clients.
    """
    n = len(client_weights)
    if n == 0:
        raise ValueError("No client weights provided")

    g_vec = flatten_ndarrays(global_weights)
    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)
    norms = np.linalg.norm(deltas, axis=1)

    tau = float(np.median(norms)) if clip_norm <= 0.0 else float(clip_norm)
    scales = np.minimum(1.0, tau / np.maximum(norms, 1e-12))
    clipped_deltas = deltas * scales[:, None]

    weights = _norm_weights(sample_counts, n)
    agg_delta = np.sum(clipped_deltas * weights[:, None], axis=0)
    agg_vec = g_vec + agg_delta
    stats = {
        "method": "norm_clip",
        "clip_threshold": float(tau),
        "num_clipped": int(np.sum(norms > tau + 1e-12)),
        "max_norm": float(norms.max()),
        "median_norm": float(np.median(norms)),
        "selected_indices": list(range(n)),
    }
    return unflatten_like(agg_vec, global_weights), stats


def aggregate_centered_clipping(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    sample_counts: Sequence[int],
    prev_momentum: Optional[np.ndarray] = None,
    clip_norm: float = 2.0,
    cc_iters: int = 3,
) -> Tuple[NDArrays, np.ndarray, Dict[str, Any]]:
    """Stateful Centered Clipping (Karimireddy et al., ICML 2021).

    Refines aggregate update v around previous momentum state:
        v <- v + sum_k alpha_k * clip(delta_k - v, tau)
    If ``clip_norm <= 0``, uses adaptive median distance ||delta_k - v||_2 per step.
    """
    n = len(client_weights)
    if n == 0:
        raise ValueError("No client weights provided")

    g_vec = flatten_ndarrays(global_weights)
    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)
    weights = _norm_weights(sample_counts, n)

    v = (
        np.zeros_like(g_vec, dtype=np.float64)
        if prev_momentum is None
        else np.asarray(prev_momentum, dtype=np.float64).copy()
    )
    tau = float(clip_norm)
    last_clipped = 0
    for _ in range(max(1, int(cc_iters))):
        diffs = deltas - v[None, :]
        norms = np.linalg.norm(diffs, axis=1)
        cur_tau = max(float(np.median(norms)), 1e-6) if clip_norm <= 0.0 else float(clip_norm)
        tau = cur_tau
        scales = np.minimum(1.0, cur_tau / np.maximum(norms, 1e-12))
        last_clipped = int(np.sum(norms > cur_tau + 1e-12))
        v = v + np.sum((diffs * scales[:, None]) * weights[:, None], axis=0)

    agg_vec = g_vec + v
    stats = {
        "method": "centered_clipping",
        "clip_threshold": float(tau),
        "num_clipped": last_clipped,
        "cc_norm": float(np.linalg.norm(v)),
        "selected_indices": list(range(n)),
    }
    return unflatten_like(agg_vec, global_weights), v, stats


def aggregate_rfa(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    sample_counts: Sequence[int],
    weiszfeld_iters: int = 5,
    eps: float = 1e-5,
) -> Tuple[NDArrays, Dict[str, Any]]:
    """Robust Federated Aggregation (Geometric Median via smoothed Weiszfeld)."""
    n = len(client_weights)
    if n == 0:
        raise ValueError("No client weights provided")

    g_vec = flatten_ndarrays(global_weights)
    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)
    alphas = _norm_weights(sample_counts, n)

    # Coordinate-wise median gives a Byzantine-safe initialization for Weiszfeld.
    v = np.median(deltas, axis=0)
    final_weights = alphas.copy()
    for _ in range(max(1, int(weiszfeld_iters))):
        dists = np.linalg.norm(deltas - v[None, :], axis=1)
        betas = alphas / np.maximum(float(eps), dists)
        denom = float(np.sum(betas))
        if denom <= 0.0:
            break
        final_weights = betas / denom
        v = np.sum(deltas * final_weights[:, None], axis=0)

    agg_vec = g_vec + v
    stats = {
        "method": "rfa",
        "weiszfeld_iters": int(weiszfeld_iters),
        "min_weiszfeld_weight": float(final_weights.min()),
        "max_weiszfeld_weight": float(final_weights.max()),
        "selected_indices": list(range(n)),
        "client_weights": [float(w) for w in final_weights],
    }
    return unflatten_like(agg_vec, global_weights), stats


def aggregate_trimmed_mean(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    trim_beta: int = 2,
) -> Tuple[NDArrays, Dict[str, Any]]:
    """Coordinate-wise Trimmed Mean (Yin et al., ICML 2018)."""
    n = len(client_weights)
    if n == 0:
        raise ValueError("No client weights provided")

    g_vec = flatten_ndarrays(global_weights)
    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)

    beta = max(0, min(int(trim_beta), (n - 1) // 2))
    sorted_deltas = np.sort(deltas, axis=0)
    kept = sorted_deltas[beta : n - beta] if beta > 0 else sorted_deltas
    agg_delta = np.mean(kept, axis=0)

    agg_vec = g_vec + agg_delta
    stats = {
        "method": "trimmed_mean",
        "beta": int(beta),
        "kept_per_coord": int(n - 2 * beta),
        "selected_indices": list(range(n)),
    }
    return unflatten_like(agg_vec, global_weights), stats


def compute_krum_scores(deltas: np.ndarray, f: int) -> np.ndarray:
    """Compute Krum neighbor-distance scores S(i) for n client update vectors."""
    n = deltas.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float64)

    # Pairwise squared Euclidean distances ||u_i - u_j||^2
    sq_norms = np.sum(deltas ** 2, axis=1, keepdims=True)
    dist_sq = np.maximum(0.0, sq_norms + sq_norms.T - 2.0 * (deltas @ deltas.T))
    np.fill_diagonal(dist_sq, np.inf)

    # Standard Krum sums the smallest (n - f - 2) neighbor distances; clamp safely.
    k_nn = max(1, min(n - 1, n - int(f) - 2))
    sorted_dists = np.sort(dist_sq, axis=1)
    return np.sum(sorted_dists[:, :k_nn], axis=1)


def aggregate_krum(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    sample_counts: Sequence[int],
    f: int = 2,
    multi_m: int = 1,
    clip_norm: float = 0.0,
) -> Tuple[NDArrays, Dict[str, Any]]:
    """Aggregate client weights using Krum (multi_m=1) or Multi-Krum (multi_m>1)."""
    n = len(client_weights)
    if n == 0:
        raise ValueError("No client weights provided")

    g_vec = flatten_ndarrays(global_weights)
    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)
    norms = np.linalg.norm(deltas, axis=1)

    if clip_norm > 0.0:
        scales = np.minimum(1.0, float(clip_norm) / np.maximum(norms, 1e-12))
        deltas = deltas * scales[:, None]

    scores = compute_krum_scores(deltas, f=f)
    m = max(1, min(n, int(multi_m)))
    selected_idx = np.argsort(scores)[:m].tolist()

    sel_counts = [sample_counts[i] for i in selected_idx]
    sel_weights = _norm_weights(sel_counts, len(selected_idx))

    agg_delta = np.sum(deltas[selected_idx] * sel_weights[:, None], axis=0)
    agg_vec = g_vec + agg_delta
    stats = {
        "method": "krum" if m == 1 else "multi_krum",
        "f": int(f),
        "m": int(m),
        "selected_indices": selected_idx,
        "scores": [float(s) for s in scores],
        "max_norm": float(norms.max()),
        "median_norm": float(np.median(norms)),
    }
    return unflatten_like(agg_vec, global_weights), stats


def aggregate_fltrust(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    root_weights: NDArrays,
) -> Tuple[NDArrays, Dict[str, Any]]:
    """FLTrust aggregation (Cao et al., NDSS 2021).

    Computes server root delta d0 = root_weights - global_weights, assigns each
    client directional trust TS_k = ReLU(cos(d_k, d0)), normalizes magnitudes to
    ||d0||_2, and takes the trust-weighted average.
    """
    n = len(client_weights)
    if n == 0:
        raise ValueError("No client weights provided")

    g_vec = flatten_ndarrays(global_weights)
    d0 = flatten_ndarrays(root_weights) - g_vec
    d0_norm = float(np.linalg.norm(d0))

    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)
    norms = np.linalg.norm(deltas, axis=1)

    if d0_norm <= 1e-12:
        stats = {
            "method": "fltrust",
            "d0_norm": 0.0,
            "trust_scores": [0.0] * n,
            "selected_indices": [],
        }
        return list(global_weights), stats

    cos_sims = (deltas @ d0) / (np.maximum(norms, 1e-12) * d0_norm)
    trust_scores = np.maximum(0.0, cos_sims)
    norm_deltas = deltas * (d0_norm / np.maximum(norms, 1e-12))[:, None]

    total_trust = float(np.sum(trust_scores))
    if total_trust > 1e-12:
        weights = trust_scores / total_trust
        agg_delta = np.sum(norm_deltas * weights[:, None], axis=0)
    else:
        agg_delta = d0

    selected_idx = [i for i, ts in enumerate(trust_scores) if ts > 0.0]
    stats = {
        "method": "fltrust",
        "d0_norm": float(d0_norm),
        "trust_scores": [float(ts) for ts in trust_scores],
        "selected_indices": selected_idx,
    }
    return unflatten_like(g_vec + agg_delta, global_weights), stats


class ByzantineRobustStrategy(FedProx):
    """Flower FedProx/FedAvg strategy with plug-and-play Byzantine defenses."""

    SUPPORTED_METHODS = (
        "fedavg",
        "fedprox",
        "norm_clip",
        "centered_clipping",
        "rfa",
        "trimmed_mean",
        "krum",
        "multi_krum",
        "fltrust",
    )

    def __init__(
        self,
        agg_method: str = "fedprox",
        server_clip_norm: float = 2.0,
        cc_iters: int = 3,
        weiszfeld_iters: int = 5,
        trim_beta: int = 2,
        byzantine_f: int = 2,
        krum_m: int = 0,
        root_update_fn: Optional[Callable[[NDArrays], NDArrays]] = None,
        proximal_mu: float = 0.01,
        **kwargs: Any,
    ) -> None:
        super().__init__(proximal_mu=proximal_mu, **kwargs)
        if agg_method not in self.SUPPORTED_METHODS:
            raise ValueError(f"Unsupported agg_method={agg_method!r}; expected one of {self.SUPPORTED_METHODS}")
        self.agg_method = agg_method
        self.server_clip_norm = float(server_clip_norm)
        self.cc_iters = int(cc_iters)
        self.weiszfeld_iters = int(weiszfeld_iters)
        self.trim_beta = int(trim_beta)
        self.byzantine_f = int(byzantine_f)
        self.krum_m = int(krum_m)
        self.root_update_fn = root_update_fn
        self._cc_momentum: Optional[np.ndarray] = None
        self._round_weights: Optional[NDArrays] = (
            parameters_to_ndarrays(kwargs["initial_parameters"])
            if kwargs.get("initial_parameters") is not None
            else None
        )
        self.round_stats: List[Dict[str, Any]] = []

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: ClientManager,
    ) -> List[Tuple[ClientProxy, FitIns]]:
        self._round_weights = parameters_to_ndarrays(parameters)
        return super().configure_fit(server_round, parameters, client_manager)

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Tuple[ClientProxy, FitRes] | BaseException],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if not results:
            return None, {}
        if not self.accept_failures and failures:
            return None, {}

        if self.agg_method in ("fedavg", "fedprox"):
            return super().aggregate_fit(server_round, results, failures)

        client_weights: List[NDArrays] = []
        sample_counts: List[int] = []
        cids: List[int] = []
        malicious_flags: List[bool] = []
        for idx, (_proxy, fit_res) in enumerate(results):
            client_weights.append(parameters_to_ndarrays(fit_res.parameters))
            sample_counts.append(int(fit_res.num_examples))
            m = fit_res.metrics or {}
            cids.append(int(m.get("cid", idx)))
            malicious_flags.append(bool(m.get("is_byzantine", False)))

        global_weights = self._round_weights or client_weights[0]

        if self.agg_method == "norm_clip":
            agg_arrays, stats = aggregate_norm_clip(
                client_weights,
                global_weights,
                sample_counts,
                clip_norm=self.server_clip_norm,
            )
        elif self.agg_method == "centered_clipping":
            agg_arrays, self._cc_momentum, stats = aggregate_centered_clipping(
                client_weights,
                global_weights,
                sample_counts,
                prev_momentum=self._cc_momentum,
                clip_norm=self.server_clip_norm,
                cc_iters=self.cc_iters,
            )
        elif self.agg_method == "rfa":
            agg_arrays, stats = aggregate_rfa(
                client_weights,
                global_weights,
                sample_counts,
                weiszfeld_iters=self.weiszfeld_iters,
            )
        elif self.agg_method == "trimmed_mean":
            beta = self.trim_beta if self.trim_beta > 0 else self.byzantine_f
            agg_arrays, stats = aggregate_trimmed_mean(
                client_weights,
                global_weights,
                trim_beta=beta,
            )
        elif self.agg_method == "krum":
            agg_arrays, stats = aggregate_krum(
                client_weights,
                global_weights,
                sample_counts,
                f=self.byzantine_f,
                multi_m=1,
                clip_norm=0.0,
            )
        elif self.agg_method == "multi_krum":
            n = len(client_weights)
            m = self.krum_m if self.krum_m > 0 else max(1, n - self.byzantine_f - 2)
            agg_arrays, stats = aggregate_krum(
                client_weights,
                global_weights,
                sample_counts,
                f=self.byzantine_f,
                multi_m=m,
                clip_norm=0.0,
            )
        elif self.agg_method == "fltrust":
            if self.root_update_fn is None:
                raise ValueError("FLTrust requires a server root_update_fn")
            root_weights = self.root_update_fn(global_weights)
            agg_arrays, stats = aggregate_fltrust(
                client_weights,
                global_weights,
                root_weights,
            )
        else:
            raise ValueError(f"Unknown agg_method: {self.agg_method}")

        sel_idx = stats["selected_indices"]
        selected_cids = [cids[i] for i in sel_idx]
        mal_total = sum(1 for flag in malicious_flags if flag)
        mal_selected = sum(1 for i in sel_idx if malicious_flags[i])
        stats["round"] = int(server_round)
        stats["selected_cids"] = selected_cids
        stats["malicious_total"] = int(mal_total)
        stats["malicious_selected"] = int(mal_selected)
        if "trust_scores" in stats and any(malicious_flags):
            ts = stats["trust_scores"]
            stats["honest_trust_mean"] = float(np.mean([ts[i] for i, f in enumerate(malicious_flags) if not f]))
            stats["malicious_trust_mean"] = float(np.mean([ts[i] for i, f in enumerate(malicious_flags) if f]))
        if "client_weights" in stats and any(malicious_flags):
            cw = stats["client_weights"]
            stats["honest_rfa_weight_sum"] = float(sum(cw[i] for i, f in enumerate(malicious_flags) if not f))
            stats["malicious_rfa_weight_sum"] = float(sum(cw[i] for i, f in enumerate(malicious_flags) if f))
        self.round_stats.append(stats)

        metrics_out: Dict[str, Scalar] = {
            "agg_method": self.agg_method,
            "malicious_selected": int(mal_selected),
            "malicious_total": int(mal_total),
        }
        if "num_clipped" in stats:
            metrics_out["num_clipped"] = int(stats["num_clipped"])
        if "malicious_trust_mean" in stats:
            metrics_out["malicious_trust_mean"] = float(stats["malicious_trust_mean"])
        return ndarrays_to_parameters(agg_arrays), metrics_out
