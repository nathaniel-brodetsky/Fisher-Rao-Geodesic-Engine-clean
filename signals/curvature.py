"""
====================
Real-time regime-shift detection via information-geometric curvature invariants.

Theory
------
On the statistical manifold M, the curvature of the space encodes the
"information geometry" of the distribution family at each point. Regime
transitions correspond to rapid movement on M — specifically, to large
changes in the local geometry (the metric tensor G(θ)).

Three complementary signals are computed:

1. Information Trace (Primary Signal)
   ─────────────────────────────────
   K(θ) = tr(G(θ)) = Σᵢ gᵢᵢ(θ)

   The trace of the FIM sums the self-information content of each
   parameter dimension. A spike in K(θ) signals that the market has
   become locally "more curved" — parameter estimates have become
   increasingly sensitive to small data perturbations. This is a
   leading indicator of regime instability.

   Alert condition: ΔK(t) = [K(θₜ) - K(θₜ₋₁)] / K(θₜ₋₁) > κ_thresh

2. Frobenius Volatility (Secondary Signal)
   ────────────────────────────────────────
   F(θ) = ‖G(θ)‖_F = √(Σᵢⱼ gᵢⱼ(θ)²)

   The Frobenius norm captures off-diagonal coupling between parameter
   dimensions — cross-asset correlation structure changes.

3. Scalar Curvature Approximation (Tertiary Signal)
   ──────────────────────────────────────────────────
   R(θ) ≈ tr(G⁻¹(θ) · ΔG(θ))  [finite-difference approximation]

   The full scalar curvature requires the Riemann tensor and is
   O(d⁴) to compute. The trace-weighted approximation above captures
   the dominant scalar curvature signal at O(d²) cost. For the 1D
   Gaussian sub-manifold (n=1), the exact scalar curvature is -1/2
   (constant; Poincaré half-plane). For n > 1, curvature varies.

References
----------
- Amari & Nagaoka (2000): Methods of Information Geometry, Ch. 3–4.
- Murray & Rice (1993): Differential Geometry and Statistics.
- Lott (2008): Some geometric calculations on Wasserstein space.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigvalsh

from manifold.fisher_tensor import GaussianFisherManifold

jax.config.update("jax_enable_x64", True)


class AlertSeverity(Enum):
    """Severity levels for regime-shift alerts."""
    NONE     = "none"                            
    WATCH    = "watch"                                             
    ALERT    = "alert"                                                 
    CRITICAL = "critical"                            


class SignalType(Enum):
    """Which curvature invariant triggered the alert."""
    TRACE     = auto()                            
    FROBENIUS = auto()                           
    SCALAR    = auto()                                    
    COMPOSITE = auto()                                         


@dataclass(frozen=True)
class RegimeAlert:
    """
    A regime-shift alert fired by the CurvatureMonitor.

    Attributes
    ----------
    triggered    : bool — whether any threshold was exceeded
    severity     : AlertSeverity
    signal_type  : SignalType — which signal triggered first
    delta_K      : float — normalized Information Trace change ΔK(t)
    delta_F      : float — normalized Frobenius norm change
    composite    : float — composite regime-shift score ∈ [0, 1]
    K_current    : float — current Information Trace value K(θ_t)
    K_previous   : float — previous Information Trace value K(θ_{t-1})
    eigenvalue_min: float — minimum eigenvalue of G(θ) [stability indicator]
    condition_number: float — condition number κ(G) = λ_max / λ_min
    message      : str  — human-readable alert description
    """
    triggered:      bool
    severity:       AlertSeverity
    signal_type:    SignalType
    delta_K:        float
    delta_F:        float
    composite:      float
    K_current:      float
    K_previous:     float
    eigenvalue_min: float
    condition_number: float
    message:        str

    @property
    def is_critical(self) -> bool:
        return self.severity == AlertSeverity.CRITICAL

    @property
    def is_actionable(self) -> bool:
        return self.severity in (AlertSeverity.ALERT, AlertSeverity.CRITICAL)


@dataclass
class CurvatureSignalHistory:
    """
    Rolling history of curvature signals over a sequence of market states.

    Attributes
    ----------
    times         : np.ndarray of shape (T,) — time indices
    K_values      : np.ndarray of shape (T,) — Information Trace K(θₜ)
    F_values      : np.ndarray of shape (T,) — Frobenius norms ‖G(θₜ)‖_F
    R_values      : np.ndarray of shape (T,) — scalar curvature approx R(θₜ)
    delta_K       : np.ndarray of shape (T-1,) — normalized K changes
    alerts        : List[RegimeAlert] — alert at each transition step
    condition_nums: np.ndarray of shape (T,) — condition numbers κ(G(θₜ))
    """
    times:          np.ndarray
    K_values:       np.ndarray
    F_values:       np.ndarray
    R_values:       np.ndarray
    delta_K:        np.ndarray
    alerts:         List[RegimeAlert]
    condition_nums: np.ndarray

    @property
    def n_alerts_triggered(self) -> int:
        return sum(a.triggered for a in self.alerts)

    @property
    def max_severity(self) -> AlertSeverity:
        if not self.alerts:
            return AlertSeverity.NONE
        order = [AlertSeverity.NONE, AlertSeverity.WATCH,
                 AlertSeverity.ALERT, AlertSeverity.CRITICAL]
        return max(self.alerts, key=lambda a: order.index(a.severity)).severity

    def peak_curvature_index(self) -> int:
        """Return the time index where K(θ) was highest."""
        return int(np.argmax(self.K_values))


@jax.jit
def _information_trace(G: jnp.ndarray) -> jnp.ndarray:
    """K(θ) = tr(G(θ))"""
    return jnp.trace(G)


@jax.jit
def _frobenius_norm(G: jnp.ndarray) -> jnp.ndarray:
    """F(θ) = ‖G(θ)‖_F = √(Σᵢⱼ gᵢⱼ²)"""
    return jnp.sqrt(jnp.sum(G ** 2))


@jax.jit
def _scalar_curvature_approx(
    G: jnp.ndarray,
    G_prev: jnp.ndarray,
    delta_t: float,
) -> jnp.ndarray:
    """
    First-order scalar curvature approximation via the metric time derivative.

        R(θ) ≈ tr(G⁻¹ · Ġ)  where  Ġ ≈ (G(t) - G(t-1)) / δt

    This is the leading term of the contracted Ricci flow equation and
    provides an efficient O(d²) scalar curvature proxy.

    Parameters
    ----------
    G      : current FIM
    G_prev : previous FIM
    delta_t: time step size

    Returns
    -------
    jnp.ndarray scalar
    """
    G_dot = (G - G_prev) / delta_t
    G_inv = jnp.linalg.inv(G)
    return jnp.trace(G_inv @ G_dot)


@jax.jit
def _metric_eigenspectrum(G: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute eigenvalues and condition number of the metric tensor.

    The condition number κ(G) = λ_max/λ_min measures the geometric
    anisotropy of the manifold at θ. A high condition number indicates
    near-degeneracy of the metric — the manifold is "nearly flat" in
    some directions and "highly curved" in others.

    Returns
    -------
    (eigenvalues, condition_number) — sorted ascending
    """
    eigvals = jnp.linalg.eigvalsh(G)
                                                                       
    eigvals = jnp.maximum(eigvals, 1e-15)
    kappa = eigvals[-1] / eigvals[0]
    return eigvals, kappa


@dataclass
class CurvatureMonitor:
    """
    Real-time regime-shift detector based on information-geometric curvature.

    Monitors the Fisher Information Matrix across time and fires alerts when
    curvature invariants exceed configurable thresholds. The primary signal
    is the Information Trace K(θ) = tr(G(θ)), which captures the total
    information content of the current market regime.

    Threshold Calibration
    ---------------------
    Thresholds should be calibrated to historical regime transitions in the
    specific asset universe. As a starting reference:
        - Equities (20-day rolling): warn=0.10, alert=0.25, critical=0.50
        - FX (5-day rolling):        warn=0.08, alert=0.20, critical=0.40
        - Rates (1-day rolling):     warn=0.05, alert=0.15, critical=0.30

    Parameters
    ----------
    manifold         : GaussianFisherManifold
    warn_threshold   : float — ΔK threshold for WATCH level. Default: 0.10
    alert_threshold  : float — ΔK threshold for ALERT level. Default: 0.25
    critical_threshold: float — ΔK threshold for CRITICAL level. Default: 0.50
    composite_weights: Tuple[float, float, float] — weights for (K, F, R)
                       signals in composite score. Default: (0.5, 0.3, 0.2)
    """

    manifold:           GaussianFisherManifold
    warn_threshold:     float = 0.10
    alert_threshold:    float = 0.25
    critical_threshold: float = 0.50
    composite_weights:  Tuple[float, float, float] = (0.5, 0.3, 0.2)

                                                                        
    def alert(
        self,
        theta_prev: jnp.ndarray | np.ndarray,
        theta_curr: jnp.ndarray | np.ndarray,
        threshold: Optional[float] = None,
    ) -> RegimeAlert:
        """
        Compute a regime-shift alert from one manifold transition θ_{t-1} → θ_t.

        Parameters
        ----------
        theta_prev : array of shape (d,) — previous manifold state
        theta_curr : array of shape (d,) — current manifold state
        threshold  : float or None — alert threshold override (default: alert_threshold)

        Returns
        -------
        RegimeAlert
        """
        theta_prev = jnp.asarray(theta_prev, dtype=jnp.float64)
        theta_curr = jnp.asarray(theta_curr, dtype=jnp.float64)
        eff_threshold = threshold if threshold is not None else self.alert_threshold

        G_prev = self.manifold.metric_tensor(theta_prev)
        G_curr = self.manifold.metric_tensor(theta_curr)

                                                                         
        K_prev = float(_information_trace(G_prev))
        K_curr = float(_information_trace(G_curr))
        F_prev = float(_frobenius_norm(G_prev))
        F_curr = float(_frobenius_norm(G_curr))
        R_curr = float(_scalar_curvature_approx(G_curr, G_prev, delta_t=1.0))

                                                                         
        delta_K = (K_curr - K_prev) / (abs(K_prev) + 1e-15)
        delta_F = (F_curr - F_prev) / (abs(F_prev) + 1e-15)
        delta_R = abs(R_curr) / (abs(K_prev) + 1e-15)

                                                                        
        w_K, w_F, w_R = self.composite_weights
        raw_composite = w_K * abs(delta_K) + w_F * abs(delta_F) + w_R * delta_R
        composite = float(2.0 / (1.0 + np.exp(-2.0 * raw_composite)) - 1.0)             

                                                                         
        eigvals, kappa = _metric_eigenspectrum(G_curr)
        lambda_min = float(eigvals[0])
        condition_num = float(kappa)

                                                                         
        trigger_value = abs(delta_K)
        triggered = trigger_value >= eff_threshold

        if trigger_value >= self.critical_threshold:
            severity = AlertSeverity.CRITICAL
        elif trigger_value >= self.alert_threshold:
            severity = AlertSeverity.ALERT
        elif trigger_value >= self.warn_threshold:
            severity = AlertSeverity.WATCH
        else:
            severity = AlertSeverity.NONE

                                                
        if abs(delta_K) >= abs(delta_F):
            signal_type = SignalType.TRACE
        else:
            signal_type = SignalType.FROBENIUS

        message = self._format_message(severity, delta_K, delta_F, K_curr, condition_num)

        return RegimeAlert(
            triggered=triggered,
            severity=severity,
            signal_type=signal_type,
            delta_K=delta_K,
            delta_F=delta_F,
            composite=composite,
            K_current=K_curr,
            K_previous=K_prev,
            eigenvalue_min=lambda_min,
            condition_number=condition_num,
            message=message,
        )

                                                                        
    def regime_shift_signal(
        self,
        theta_history: Sequence[jnp.ndarray | np.ndarray],
        window: int = 1,
        time_index: Optional[np.ndarray] = None,
    ) -> CurvatureSignalHistory:
        """
        Compute rolling curvature signals over a sequence of manifold states.

        For each consecutive pair (θₜ₋₁, θₜ), computes all curvature
        invariants and fires alerts. Supports windowed smoothing of the K signal
        to reduce noise in high-frequency data.

        Parameters
        ----------
        theta_history : sequence of length T, each array of shape (d,)
            Chronologically ordered manifold states.
        window : int
            Smoothing window for the K signal (1 = no smoothing). Default: 1.
        time_index : np.ndarray of shape (T,) or None
            Optional explicit time index for the output history.

        Returns
        -------
        CurvatureSignalHistory
        """
        T = len(theta_history)
        if T < 2:
            raise ValueError(
                f"regime_shift_signal requires at least 2 manifold states, got {T}."
            )

        thetas = [jnp.asarray(th, dtype=jnp.float64) for th in theta_history]
        times = time_index if time_index is not None else np.arange(T, dtype=np.float64)

                                                                         
        K_values   = np.zeros(T)
        F_values   = np.zeros(T)
        R_values   = np.zeros(T)
        cond_nums  = np.zeros(T)

        G_list = [self.manifold.metric_tensor(th) for th in thetas]

        for t, G in enumerate(G_list):
            K_values[t]  = float(_information_trace(G))
            F_values[t]  = float(_frobenius_norm(G))
            cond_nums[t] = float(_metric_eigenspectrum(G)[1])

            if t > 0:
                R_values[t] = float(
                    _scalar_curvature_approx(G, G_list[t - 1], delta_t=1.0)
                )
            else:
                R_values[t] = 0.0

                                                                         
        if window > 1:
            K_smooth = np.convolve(K_values, np.ones(window) / window, mode="same")
        else:
            K_smooth = K_values.copy()

                                                                         
        delta_K = np.zeros(T - 1)
        for t in range(1, T):
            denom = abs(K_smooth[t - 1]) + 1e-15
            delta_K[t - 1] = (K_smooth[t] - K_smooth[t - 1]) / denom

                                                                         
        alerts: List[RegimeAlert] = []
        for t in range(1, T):
            a = self.alert(thetas[t - 1], thetas[t])
            alerts.append(a)

        return CurvatureSignalHistory(
            times=times,
            K_values=K_values,
            F_values=F_values,
            R_values=R_values,
            delta_K=delta_K,
            alerts=alerts,
            condition_nums=cond_nums,
        )

                                                                        
    def metric_stability_report(
        self,
        theta: jnp.ndarray | np.ndarray,
    ) -> dict:
        """
        Full geometric stability report at a single manifold point θ.

        Returns a dictionary of all curvature invariants, eigenvalues,
        and stability indicators at the given point.

        Parameters
        ----------
        theta : array of shape (d,)

        Returns
        -------
        dict with keys:
            - K           : float — Information Trace tr(G)
            - F           : float — Frobenius norm ‖G‖_F
            - condition   : float — condition number κ(G)
            - lambda_min  : float — smallest eigenvalue of G
            - lambda_max  : float — largest eigenvalue of G
            - det_log     : float — log|det(G)| (log-volume element)
            - rank        : int   — numerical rank of G
            - is_well_conditioned: bool — κ(G) < 1e6
        """
        theta_j = jnp.asarray(theta, dtype=jnp.float64)
        G = self.manifold.metric_tensor(theta_j)

        eigvals, kappa = _metric_eigenspectrum(G)
        eigvals_np = np.asarray(eigvals)

        K    = float(_information_trace(G))
        F    = float(_frobenius_norm(G))
        kappa_np = float(kappa)
        lmin = float(eigvals_np[0])
        lmax = float(eigvals_np[-1])

        sign, log_det = np.linalg.slogdet(np.asarray(G))
        rank = int(np.sum(eigvals_np > 1e-10 * lmax))

        return {
            "K":                   K,
            "F":                   F,
            "condition":           kappa_np,
            "lambda_min":          lmin,
            "lambda_max":          lmax,
            "det_log":             float(log_det) if sign > 0 else float("-inf"),
            "rank":                rank,
            "is_well_conditioned": kappa_np < 1e6,
        }

    def effective_dimension(
        self,
        theta: jnp.ndarray | np.ndarray,
        threshold: float = 0.99,
    ) -> int:
        """
        Effective dimension of the manifold at θ — the minimum number of
        eigenvalue-weighted directions required to explain `threshold` fraction
        of the total information content.

        Analogous to PCA variance explained, but in information-geometric terms.

        Parameters
        ----------
        theta     : array of shape (d,)
        threshold : float in (0, 1) — explained fraction. Default: 0.99

        Returns
        -------
        int — effective dimension
        """
        theta_j = jnp.asarray(theta, dtype=jnp.float64)
        G = self.manifold.metric_tensor(theta_j)
        eigvals = np.asarray(jnp.linalg.eigvalsh(G))
        eigvals = np.sort(eigvals)[::-1]              
        total = eigvals.sum()
        cumsum = np.cumsum(eigvals)
        return int(np.searchsorted(cumsum / total, threshold)) + 1

                                                                        
    @staticmethod
    def _format_message(
        severity: AlertSeverity,
        delta_K: float,
        delta_F: float,
        K_curr: float,
        condition_num: float,
    ) -> str:
        sign_K = "+" if delta_K >= 0 else ""
        sign_F = "+" if delta_F >= 0 else ""
        severity_str = severity.value.upper()
        return (
            f"[{severity_str}] "
            f"ΔK={sign_K}{delta_K:.4f} "
            f"ΔF={sign_F}{delta_F:.4f} "
            f"K={K_curr:.4f} "
            f"κ(G)={condition_num:.2e}"
        )
