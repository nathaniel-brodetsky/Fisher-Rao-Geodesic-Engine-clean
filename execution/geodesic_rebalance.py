"""
Translation of a geodesic path on the statistical manifold into discrete,
actionable portfolio weight adjustments suitable for submission to an OMS.

Design Philosophy
-----------------
The geodesic path γ: [0,1] → M gives the information-theoretically optimal
continuous trajectory between two market regimes. In practice, execution is
discrete: we sample n_steps points along γ and derive portfolio weights at
each step. The weight derivation from manifold coordinates θ is a secondary
optimization problem — we must choose a portfolio weight scheme consistent
with the covariance structure at each θ.

Three weight schemes are implemented:

1. MinimumVariance (MINIMUM_VARIANCE)
   ─────────────────────────────────
   w*(θ) = Σ(θ)⁻¹ 1 / (1ᵀ Σ(θ)⁻¹ 1)

   The minimum variance portfolio uses only the covariance structure at
   each manifold point. No expected return assumption is required.

2. MaxSharpe (MAXIMUM_SHARPE)
   ──────────────────────────
   w*(θ) = Σ(θ)⁻¹ μ(θ) / (1ᵀ Σ(θ)⁻¹ μ(θ))

   The tangency portfolio (maximum Sharpe ratio) uses both mean and
   covariance at each manifold point. Subject to long-only constraints
   via projected gradient.

3. RiskParity (RISK_PARITY)
   ─────────────────────────
   Solve: wᵢ · (Σw)ᵢ = wⱼ · (Σw)ⱼ ∀ i,j  (equal risk contribution)

   Iterative solution via the cyclical coordinate descent algorithm of
   Bai et al. (2016). The risk parity portfolio is agnostic to return
   forecasts and is robust to estimation error in μ.

Slippage Model
--------------
Geodesic rebalancing is paired with a linear market impact model:

    Cost(Δw) = λ · ‖Δw‖₁ + η · Δwᵀ · Σ · Δw

where λ is the proportional cost coefficient and η is the quadratic
impact coefficient. The schedule optimizer minimizes total cost subject
to the geodesic constraint.

References
----------
- Maillard, Roncalli & Teiletche (2010): On the properties of equally-weighted
  risk contributions portfolios. Journal of Portfolio Management.
- Almgren & Chriss (2001): Optimal execution of portfolio transactions.
- Amari (2016): Information Geometry and Its Applications, Ch. 6.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from manifold.fisher_tensor import GaussianFisherManifold, unpack_theta
from solvers.geodesic import GeodesicPath

jax.config.update("jax_enable_x64", True)


class WeightScheme(Enum):
    """Portfolio weight derivation scheme from manifold coordinates."""
    MINIMUM_VARIANCE = auto()
    MAXIMUM_SHARPE   = auto()
    RISK_PARITY      = auto()
    EQUAL_WEIGHT     = auto()


class RebalanceConstraint(Enum):
    """Constraint set for portfolio weights."""
    LONG_ONLY        = auto()                     
    LONG_SHORT       = auto()                                 
    DOLLAR_NEUTRAL   = auto()             
    GROSS_CONSTRAINED = auto()                          


@dataclass
class RebalanceStep:
    """
    A single rebalancing step in the geodesic execution schedule.

    Attributes
    ----------
    step_index    : int — step number in [0, n_steps]
    t_param       : float — geodesic parameter t ∈ [0, 1]
    theta         : np.ndarray of shape (d,) — manifold coordinates
    weights       : np.ndarray of shape (n,) — portfolio weights at this step
    delta_weights : np.ndarray of shape (n,) — weight change from previous step
    turnover      : float — ‖Δw‖₁ / 2 (one-way turnover)
    estimated_cost: float — linear + quadratic market impact cost
    kl_from_start : float — D_KL between current and initial distribution
    """
    step_index:    int
    t_param:       float
    theta:         np.ndarray
    weights:       np.ndarray
    delta_weights: np.ndarray
    turnover:      float
    estimated_cost: float
    kl_from_start: float


@dataclass
class RebalanceSchedule:
    """
    Complete geodesic rebalancing execution schedule.

    Attributes
    ----------
    steps          : List[RebalanceStep] — ordered execution steps
    total_turnover : float — sum of all per-step turnovers
    total_cost     : float — sum of all per-step estimated market impact costs
    geodesic_arc   : float — total arc length of the geodesic path
    scheme         : WeightScheme — weight derivation scheme used
    constraint     : RebalanceConstraint — constraint set applied
    """
    steps:           List[RebalanceStep]
    total_turnover:  float
    total_cost:      float
    geodesic_arc:    float
    scheme:          WeightScheme
    constraint:      RebalanceConstraint

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    @property
    def weights(self) -> List[np.ndarray]:
        """All weight vectors in chronological order."""
        return [s.weights for s in self.steps]

    @property
    def weight_matrix(self) -> np.ndarray:
        """Stack all weights into shape (n_steps, n_assets)."""
        return np.stack(self.weights)

    @property
    def initial_weights(self) -> np.ndarray:
        return self.steps[0].weights

    @property
    def terminal_weights(self) -> np.ndarray:
        return self.steps[-1].weights

    def step_at_param(self, t: float) -> RebalanceStep:
        """Return the step closest to geodesic parameter t."""
        t_params = np.array([s.t_param for s in self.steps])
        idx = int(np.argmin(np.abs(t_params - t)))
        return self.steps[idx]


def _minimum_variance_weights(
    sigma: np.ndarray,
    long_only: bool = True,
    regularization: float = 1e-6,
) -> np.ndarray:
    """
    Compute the minimum variance portfolio weights.

        w* = Σ⁻¹ 1 / (1ᵀ Σ⁻¹ 1)

    Parameters
    ----------
    sigma          : (n, n) covariance matrix
    long_only      : bool — apply non-negativity constraint
    regularization : float — ridge regularization for near-singular Σ

    Returns
    -------
    np.ndarray of shape (n,) — portfolio weights summing to 1
    """
    n = sigma.shape[0]
    Sigma_reg = sigma + regularization * np.eye(n)

    if not long_only:
                                
        ones = np.ones(n)
        Sigma_inv_ones = np.linalg.solve(Sigma_reg, ones)
        w = Sigma_inv_ones / (ones @ Sigma_inv_ones)
    else:
                                                    
        def objective(w: np.ndarray) -> float:
            return float(w @ Sigma_reg @ w)

        def objective_grad(w: np.ndarray) -> np.ndarray:
            return 2.0 * Sigma_reg @ w

        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        bounds = [(0.0, 1.0)] * n
        w0 = np.ones(n) / n

        result = minimize(
            fun=objective,
            jac=objective_grad,
            x0=w0,
            method="SLSQP",
            constraints=constraints,
            bounds=bounds,
            options={"ftol": 1e-10, "maxiter": 500},
        )
        w = result.x

    return w / (np.sum(np.abs(w)) + 1e-15)


def _maximum_sharpe_weights(
    mu: np.ndarray,
    sigma: np.ndarray,
    rf: float = 0.0,
    long_only: bool = True,
    regularization: float = 1e-6,
) -> np.ndarray:
    """
    Compute the maximum Sharpe (tangency) portfolio weights.

    For long-short: w* ∝ Σ⁻¹(μ - rf·1), normalized to sum to 1.
    For long-only: solved via quadratic programming.

    Parameters
    ----------
    mu             : (n,) expected returns vector
    sigma          : (n, n) covariance matrix
    rf             : float — risk-free rate
    long_only      : bool — apply non-negativity constraint
    regularization : float — ridge regularization

    Returns
    -------
    np.ndarray of shape (n,) — portfolio weights
    """
    n = sigma.shape[0]
    Sigma_reg = sigma + regularization * np.eye(n)
    excess_mu = mu - rf

    if not long_only:
                                       
        Sigma_inv_mu = np.linalg.solve(Sigma_reg, excess_mu)
        denom = np.sum(Sigma_inv_mu)
        if abs(denom) < 1e-12:
            return _minimum_variance_weights(sigma, long_only=False)
        return Sigma_inv_mu / denom
    else:
                                                                      
                                    
        constraints = [{"type": "eq", "fun": lambda w: w @ excess_mu - 1.0}]
        bounds = [(0.0, None)] * n
        w0 = np.maximum(excess_mu, 0.0)
        w0 /= (np.sum(w0) + 1e-15)

        result = minimize(
            fun=lambda w: float(w @ Sigma_reg @ w),
            jac=lambda w: 2.0 * Sigma_reg @ w,
            x0=w0,
            method="SLSQP",
            constraints=constraints,
            bounds=bounds,
            options={"ftol": 1e-10, "maxiter": 500},
        )
        w = np.maximum(result.x, 0.0)
        denom = np.sum(w)
        if denom < 1e-12:
            return np.ones(n) / n
        return w / denom


def _risk_parity_weights(
    sigma: np.ndarray,
    max_iter: int = 1000,
    tol: float = 1e-10,
    regularization: float = 1e-6,
) -> np.ndarray:
    """
    Compute Risk Parity (Equal Risk Contribution) portfolio weights.

    Solves: wᵢ (Σw)ᵢ = wⱼ (Σw)ⱼ ∀ i, j  (equal risk contribution)

    Via the Newton-based cyclical coordinate descent of Spinu (2013):

        wᵢ ← wᵢ · √(wᵢ / (Σw)ᵢ)  [multiplicative update]

    Convergence is guaranteed under mild conditions on Σ.

    Parameters
    ----------
    sigma          : (n, n) covariance matrix
    max_iter       : int — maximum iterations
    tol            : float — convergence tolerance on risk contributions
    regularization : float — ridge regularization

    Returns
    -------
    np.ndarray of shape (n,) — risk parity weights
    """
    n = sigma.shape[0]
    Sigma_reg = sigma + regularization * np.eye(n)
    w = np.ones(n) / n                                

    target_rc = 1.0 / n                                  

    for iteration in range(max_iter):
        portfolio_var = float(w @ Sigma_reg @ w)
        marginal_risk = Sigma_reg @ w
        rc = w * marginal_risk / portfolio_var                      

                                                                   
        for i in range(n):
                                                             
            sigma_ii = Sigma_reg[i, i]
            sigma_i_others = Sigma_reg[i, :] @ w - sigma_ii * w[i]
                                                                                   
                                                                               
            w[i] = np.sqrt(target_rc * portfolio_var / (sigma_ii + 1e-15))
            w[i] = max(w[i], 1e-9)                       

                      
        w = w / np.sum(w)

                                             
        portfolio_var = float(w @ Sigma_reg @ w)
        marginal_risk = Sigma_reg @ w
        rc = w * marginal_risk / portfolio_var
        if np.max(np.abs(rc - target_rc)) < tol:
            break

    return w / np.sum(w)


def _equal_weight(n: int) -> np.ndarray:
    """Uniform 1/n portfolio."""
    return np.ones(n) / n


@dataclass(frozen=True)
class MarketImpactModel:
    """
    Linear + quadratic market impact cost model.

        Cost(Δw) = λ · ‖Δw‖₁ + η · Δwᵀ Σ Δw

    Parameters
    ----------
    lambda_linear   : float — proportional cost (bid-ask spread proxy), in bps/100
    eta_quadratic   : float — price impact coefficient
    """
    lambda_linear:  float = 5e-4             
    eta_quadratic:  float = 1e-3

    def cost(self, delta_w: np.ndarray, sigma: np.ndarray) -> float:
        """
        Compute the estimated total execution cost of a weight change.

        Parameters
        ----------
        delta_w : np.ndarray of shape (n,)
        sigma   : np.ndarray of shape (n, n) — current covariance

        Returns
        -------
        float — estimated cost in units of return
        """
        linear_cost = self.lambda_linear * np.sum(np.abs(delta_w))
        quad_cost   = self.eta_quadratic * float(delta_w @ sigma @ delta_w)
        return linear_cost + quad_cost


@dataclass
class GeodesicRebalancer:
    """
    Translates a geodesic path on the statistical manifold into a discrete
    portfolio weight execution schedule.

    The rebalancer samples n_steps points along the geodesic γ(t), computes
    portfolio weights at each point using the specified WeightScheme, and
    computes per-step turnover and estimated execution costs.

    Parameters
    ----------
    manifold        : GaussianFisherManifold
    scheme          : WeightScheme — weight derivation method
    constraint      : RebalanceConstraint — portfolio constraint set
    impact_model    : MarketImpactModel — market impact cost model
    long_only       : bool — enforce w ≥ 0 in weight optimization
    risk_free_rate  : float — annualized risk-free rate (for Sharpe scheme)
    weight_floor    : float — minimum weight per asset (avoids very small positions)
    weight_cap      : float — maximum weight per asset (concentration limit)
    """

    manifold:       GaussianFisherManifold
    scheme:         WeightScheme = WeightScheme.MINIMUM_VARIANCE
    constraint:     RebalanceConstraint = RebalanceConstraint.LONG_ONLY
    impact_model:   MarketImpactModel = field(default_factory=MarketImpactModel)
    long_only:      bool = True
    risk_free_rate: float = 0.0
    weight_floor:   float = 0.0
    weight_cap:     float = 1.0

    def compute_schedule(
        self,
        path: GeodesicPath,
        n_steps: int = 10,
        theta_start_ref: Optional[np.ndarray] = None,
    ) -> RebalanceSchedule:
        """
        Compute a discrete rebalancing execution schedule from a geodesic path.

        Samples `n_steps` evenly spaced points along the geodesic path (including
        both endpoints), derives portfolio weights at each point using the
        configured WeightScheme, and computes per-step turnover and cost.

        Parameters
        ----------
        path          : GeodesicPath — pre-computed geodesic solution
        n_steps       : int — number of discrete execution steps (including endpoints)
        theta_start_ref : array of shape (d,) or None — reference initial state
                          for KL divergence computation. Defaults to path.theta[0].

        Returns
        -------
        RebalanceSchedule
        """
        if n_steps < 2:
            raise ValueError(f"n_steps must be >= 2, got {n_steps}.")

        n = self.manifold.n_assets
        t_samples = np.linspace(path.t[0], path.t[-1], n_steps)
        theta_ref = path.theta[0] if theta_start_ref is None else np.asarray(theta_start_ref)

        steps: List[RebalanceStep] = []
        prev_weights: Optional[np.ndarray] = None

        for k, t_k in enumerate(t_samples):
                                                                
            theta_k = np.array([
                np.interp(t_k, path.t, path.theta[:, dim])
                for dim in range(path.param_dim)
            ])

                                                                
            weights_k = self._compute_weights(theta_k, n)

                                           
            weights_k = self._apply_constraints(weights_k)

                                       
            if prev_weights is None:
                delta_w = weights_k - weights_k                      
            else:
                delta_w = weights_k - prev_weights

            turnover = 0.5 * float(np.sum(np.abs(delta_w)))

                                
            _, sigma_k = self.manifold.to_moments(jnp.asarray(theta_k, dtype=jnp.float64))
            sigma_k_np = np.asarray(sigma_k, dtype=np.float64)
            cost_k = self.impact_model.cost(delta_w, sigma_k_np)

                                              
            kl_from_start = float(
                self.manifold.kl_divergence(
                    jnp.asarray(theta_ref, dtype=jnp.float64),
                    jnp.asarray(theta_k, dtype=jnp.float64),
                )
            )

                                        
            T_total = path.t[-1] - path.t[0]
            t_param_normalized = (t_k - path.t[0]) / (T_total + 1e-15)

            steps.append(RebalanceStep(
                step_index=k,
                t_param=float(t_param_normalized),
                theta=theta_k,
                weights=weights_k,
                delta_weights=delta_w,
                turnover=turnover,
                estimated_cost=cost_k,
                kl_from_start=kl_from_start,
            ))

            prev_weights = weights_k

        total_turnover = sum(s.turnover for s in steps)
        total_cost     = sum(s.estimated_cost for s in steps)

        return RebalanceSchedule(
            steps=steps,
            total_turnover=total_turnover,
            total_cost=total_cost,
            geodesic_arc=path.arc_length,
            scheme=self.scheme,
            constraint=self.constraint,
        )

                                                                        
    def optimize_execution_schedule(
        self,
        path: GeodesicPath,
        n_steps: int = 10,
        time_budget: float = 1.0,
    ) -> RebalanceSchedule:
        """
        Optimize the execution schedule along the geodesic to minimize total
        market impact, subject to completing the rebalance within `time_budget`.

        Instead of uniform time sampling, this method optimizes the spacing
        of execution steps along the geodesic to front-load execution in
        low-curvature (low-cost) regions and slow down in high-curvature
        (high-impact) regions.

        Optimization objective:

            min_{t₁,...,t_{n-1}} Σₖ Cost(Δwₖ, Σₖ)
            subject to: t₀ = 0, tₙ = T, tₖ₊₁ > tₖ

        Parameters
        ----------
        path        : GeodesicPath
        n_steps     : int — number of discrete steps
        time_budget : float — total time budget (path.t[-1] units)

        Returns
        -------
        RebalanceSchedule with optimized step timing
        """
        n = self.manifold.n_assets
        T = path.t[-1] - path.t[0]

                                                            
        def schedule_cost(t_interior: np.ndarray) -> float:
            t_full = np.concatenate([[path.t[0]], path.t[0] + t_interior * T, [path.t[-1]]])
            t_full = np.clip(t_full, path.t[0], path.t[-1])
            total_cost = 0.0
            prev_w = None

            for t_k in t_full:
                theta_k = np.array([
                    np.interp(t_k, path.t, path.theta[:, d])
                    for d in range(path.param_dim)
                ])
                w_k = self._compute_weights(theta_k, n)
                w_k = self._apply_constraints(w_k)

                if prev_w is not None:
                    delta_w = w_k - prev_w
                    _, sigma_k = self.manifold.to_moments(jnp.asarray(theta_k, dtype=jnp.float64))
                    total_cost += self.impact_model.cost(delta_w, np.asarray(sigma_k))

                prev_w = w_k

            return total_cost

                                                                    
        t0_interior = np.linspace(0.0, 1.0, n_steps + 1)[1:-1]

        result = minimize(
            fun=schedule_cost,
            x0=t0_interior,
            method="L-BFGS-B",
            bounds=[(0.01, 0.99)] * len(t0_interior),
            options={"ftol": 1e-8, "maxiter": 200},
        )

        t_opt = np.concatenate([[0.0], result.x, [1.0]])
        t_opt_full = path.t[0] + t_opt * T

                                  
        steps: List[RebalanceStep] = []
        prev_weights: Optional[np.ndarray] = None
        theta_ref = path.theta[0]

        for k, t_k in enumerate(t_opt_full):
            theta_k = np.array([
                np.interp(t_k, path.t, path.theta[:, d])
                for d in range(path.param_dim)
            ])
            weights_k = self._compute_weights(theta_k, n)
            weights_k = self._apply_constraints(weights_k)

            delta_w = weights_k - prev_weights if prev_weights is not None else np.zeros(n)
            turnover = 0.5 * float(np.sum(np.abs(delta_w)))

            _, sigma_k = self.manifold.to_moments(jnp.asarray(theta_k, dtype=jnp.float64))
            sigma_k_np = np.asarray(sigma_k, dtype=np.float64)
            cost_k = self.impact_model.cost(delta_w, sigma_k_np)

            kl_from_start = float(
                self.manifold.kl_divergence(
                    jnp.asarray(theta_ref, dtype=jnp.float64),
                    jnp.asarray(theta_k, dtype=jnp.float64),
                )
            )

            T_total = path.t[-1] - path.t[0]
            t_param_norm = (t_k - path.t[0]) / (T_total + 1e-15)

            steps.append(RebalanceStep(
                step_index=k,
                t_param=float(t_param_norm),
                theta=theta_k,
                weights=weights_k,
                delta_weights=delta_w,
                turnover=turnover,
                estimated_cost=cost_k,
                kl_from_start=kl_from_start,
            ))
            prev_weights = weights_k

        return RebalanceSchedule(
            steps=steps,
            total_turnover=sum(s.turnover for s in steps),
            total_cost=sum(s.estimated_cost for s in steps),
            geodesic_arc=path.arc_length,
            scheme=self.scheme,
            constraint=self.constraint,
        )

                                                                        
    def _compute_weights(
        self,
        theta: np.ndarray,
        n: int,
    ) -> np.ndarray:
        """
        Derive portfolio weights from a manifold coordinate vector θ.

        Parameters
        ----------
        theta : np.ndarray of shape (d,)
        n     : int — number of assets

        Returns
        -------
        np.ndarray of shape (n,)
        """
        theta_j = jnp.asarray(theta, dtype=jnp.float64)
        mu, sigma = self.manifold.to_moments(theta_j)
        mu_np    = np.asarray(mu, dtype=np.float64)
        sigma_np = np.asarray(sigma, dtype=np.float64)

        long_only = self.constraint in (
            RebalanceConstraint.LONG_ONLY,
            RebalanceConstraint.GROSS_CONSTRAINED,
        )

        if self.scheme == WeightScheme.MINIMUM_VARIANCE:
            return _minimum_variance_weights(sigma_np, long_only=long_only)

        elif self.scheme == WeightScheme.MAXIMUM_SHARPE:
            return _maximum_sharpe_weights(
                mu_np, sigma_np,
                rf=self.risk_free_rate,
                long_only=long_only,
            )

        elif self.scheme == WeightScheme.RISK_PARITY:
            return _risk_parity_weights(sigma_np)

        elif self.scheme == WeightScheme.EQUAL_WEIGHT:
            return _equal_weight(n)

        else:
            raise ValueError(f"Unknown WeightScheme: {self.scheme}")

    def _apply_constraints(self, weights: np.ndarray) -> np.ndarray:
        """
        Apply floor/cap constraints and re-normalize weights.

        Parameters
        ----------
        weights : np.ndarray of shape (n,)

        Returns
        -------
        np.ndarray of shape (n,) — constrained, normalized weights
        """
        w = weights.copy()

                             
        w = np.clip(w, self.weight_floor, self.weight_cap)

                                                            
        total = np.sum(np.abs(w))
        if total < 1e-12:
            n = len(w)
            return np.ones(n) / n

        if self.constraint == RebalanceConstraint.DOLLAR_NEUTRAL:
                                              
            w = w - np.mean(w)
            w = w / (np.sum(np.abs(w)) + 1e-15)
        else:
            w = w / np.sum(w)

        return w
