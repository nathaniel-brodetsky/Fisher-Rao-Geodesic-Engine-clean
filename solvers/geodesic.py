"""
===================
Computation of Christoffel symbols via JAX automatic differentiation and
numerical solution of the geodesic second-order ODE system.

The Geodesic Equation
---------------------
A geodesic γ: [0,T] → M satisfies:

    d²θᵏ/dt² + Γᵏᵢⱼ (dθⁱ/dt)(dθʲ/dt) = 0

where the Christoffel symbols of the second kind are:

    Γᵏᵢⱼ(θ) = ½ gᵏˡ(θ) (∂ᵢgₗⱼ + ∂ⱼgₗᵢ - ∂ₗgᵢⱼ)

Computed via:
    dG[a,b,c] = ∂g_{ab}/∂θᶜ  ←  jax.jacobian(metric_fn)(θ)  [shape (d,d,d)]

    Γ[l,i,j] = ½ Σ_k G_inv[l,k] (dG[k,j,i] + dG[k,i,j] - dG[i,j,k])

Solving Strategy
----------------
Initial Value Problem (IVP):
    Given θ(0) = θ₀ and θ̇(0) = v₀, integrate forward via DOP853.
    Output: trajectory γ(t) for t ∈ [0, T].

Boundary Value Problem (BVP):
    Given θ(0) = θ₀ and θ(T) = θ₁, find the initial velocity v₀ such
    that the IVP reaches θ₁ at time T.
    Method: Shooting method with scipy.optimize.minimize (L-BFGS-B).
    Convergence criterion: ‖γ(T) - θ₁‖ < tol.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Callable, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

from manifold.fisher_tensor import GaussianFisherManifold

jax.config.update("jax_enable_x64", True)


@dataclass
class GeodesicPath:
    """
    The solution of a geodesic boundary- or initial-value problem.

    Attributes
    ----------
    t      : np.ndarray of shape (N,) — time parameter in [0, T]
    theta  : np.ndarray of shape (N, d) — manifold coordinates along path
    theta_dot : np.ndarray of shape (N, d) — tangent vector (velocity) along path
    arc_length : float — total Riemannian arc length ∫ √(g(γ̇,γ̇)) dt
    converged  : bool — whether the BVP solver converged
    n_evals    : int  — number of ODE function evaluations
    """
    t: np.ndarray
    theta: np.ndarray
    theta_dot: np.ndarray
    arc_length: float
    converged: bool
    n_evals: int = 0

    @property
    def n_steps(self) -> int:
        return len(self.t)

    @property
    def param_dim(self) -> int:
        return self.theta.shape[1]

    def at_time(self, t_query: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Linearly interpolate (θ, θ̇) at a query time t_query ∈ [0, T].

        Parameters
        ----------
        t_query : float

        Returns
        -------
        (theta, theta_dot) at t_query
        """
        theta_q = np.array([
            np.interp(t_query, self.t, self.theta[:, k])
            for k in range(self.param_dim)
        ])
        v_q = np.array([
            np.interp(t_query, self.t, self.theta_dot[:, k])
            for k in range(self.param_dim)
        ])
        return theta_q, v_q

    def sample_uniform(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample the geodesic path at n_samples uniformly spaced time points.

        Parameters
        ----------
        n_samples : int

        Returns
        -------
        (times, thetas) — shape (n_samples,) and (n_samples, d)
        """
        t_uniform = np.linspace(self.t[0], self.t[-1], n_samples)
        thetas = np.stack([
            np.array([np.interp(t, self.t, self.theta[:, k]) for k in range(self.param_dim)])
            for t in t_uniform
        ])
        return t_uniform, thetas


def christoffel_symbols(
    metric_fn: Callable[[jnp.ndarray], jnp.ndarray],
    theta: jnp.ndarray,
) -> jnp.ndarray:
    """
    Compute all Christoffel symbols of the second kind Γᵏᵢⱼ(θ).

    Uses JAX automatic differentiation of the metric tensor to compute the
    metric Jacobian ∂g_{ab}/∂θᶜ exactly (no finite differences).

    Mathematical derivation:

        dG[a,b,c] := ∂g_{ab}/∂θᶜ     ← jax.jacobian(metric_fn)(θ)  [d×d×d]

        Γᵏᵢⱼ = ½ Σₗ g⁻¹[k,l] (dG[l,j,i] + dG[l,i,j] - dG[i,j,l])

    In Einstein summation (suppressing the ½):
        term1[k,i,j] = Σₗ g⁻¹[k,l] dG[l,j,i]  ← 'kl,lji->kij'
        term2[k,i,j] = Σₗ g⁻¹[k,l] dG[l,i,j]  ← 'kl,lij->kij'
        term3[k,i,j] = Σₗ g⁻¹[k,l] dG[i,j,l]  ← 'kl,ijl->kij'

    Parameters
    ----------
    metric_fn : Callable (d,) → (d,d) — the Riemannian metric tensor
    theta     : jnp.ndarray of shape (d,)

    Returns
    -------
    Gamma : jnp.ndarray of shape (d, d, d)
        Gamma[k, i, j] = Γᵏᵢⱼ(θ)
    """
    G = metric_fn(theta)                                  
    G_inv = jnp.linalg.inv(G)                             
    dG = jax.jacobian(metric_fn)(theta)                                               

                                               
    term1 = jnp.einsum("kl,lji->kij", G_inv, dG)                       
    term2 = jnp.einsum("kl,lij->kij", G_inv, dG)                       
    term3 = jnp.einsum("kl,ijl->kij", G_inv, dG)                       

    return 0.5 * (term1 + term2 - term3)


def geodesic_acceleration(
    Gamma: jnp.ndarray,
    v: jnp.ndarray,
) -> jnp.ndarray:
    """
    Compute the geodesic acceleration from Christoffel symbols and velocity.

        θ̈ᵏ = -Γᵏᵢⱼ θ̇ⁱ θ̇ʲ

    Parameters
    ----------
    Gamma : jnp.ndarray of shape (d, d, d) — Christoffel symbols
    v     : jnp.ndarray of shape (d,) — current velocity θ̇

    Returns
    -------
    accel : jnp.ndarray of shape (d,) — geodesic acceleration θ̈
    """
    return -jnp.einsum("kij,i,j->k", Gamma, v, v)


@partial(jax.jit, static_argnums=(0, 2))
def _geodesic_rhs_jax(
    metric_fn: Callable[[jnp.ndarray], jnp.ndarray],
    y: jnp.ndarray,
    d: int,
) -> jnp.ndarray:
    """
    JAX-compiled right-hand side of the geodesic ODE system.

    State y = [θ, θ̇] ∈ ℝ^{2d}

        dy/dt = [θ̇, -Γᵏᵢⱼ θ̇ⁱ θ̇ʲ]

    Parameters
    ----------
    metric_fn : metric tensor callable
    y         : jnp.ndarray of shape (2d,) — current state
    d         : int — parameter dimension

    Returns
    -------
    jnp.ndarray of shape (2d,) — time derivative of state
    """
    theta = y[:d]
    v = y[d:]
    Gamma = christoffel_symbols(metric_fn, theta)
    accel = geodesic_acceleration(Gamma, v)
    return jnp.concatenate([v, accel])


@dataclass
class GeodesicSolver:
    """
    Solves geodesic IVPs and BVPs on a Gaussian statistical manifold.

    Wraps JAX-compiled Christoffel symbol computation with scipy's adaptive
    Runge-Kutta integrators (DOP853, order 8) for robust numerical integration.

    Parameters
    ----------
    manifold : GaussianFisherManifold
        The Riemannian manifold with its Fisher metric.
    rtol : float
        Relative tolerance for the ODE solver. Default: 1e-8.
    atol : float
        Absolute tolerance for the ODE solver. Default: 1e-10.
    max_bvp_iter : int
        Maximum iterations for the shooting method BVP solver. Default: 200.
    bvp_tol : float
        Convergence tolerance for BVP terminal residual. Default: 1e-6.
    """

    manifold: GaussianFisherManifold
    rtol: float = 1e-8
    atol: float = 1e-10
    max_bvp_iter: int = 200
    bvp_tol: float = 1e-6

    def __post_init__(self) -> None:
        d = self.manifold.param_dim
        metric_fn = self.manifold.metric_tensor

                                                       
        self._jax_rhs = partial(_geodesic_rhs_jax, metric_fn)
        self._jax_rhs_compiled = jax.jit(self._jax_rhs, static_argnums=(1,))

                                                                 
        def _rhs_numpy(t: float, y: np.ndarray) -> np.ndarray:
            y_jax = jnp.asarray(y, dtype=jnp.float64)
            dy = self._jax_rhs_compiled(y_jax, d)
            return np.asarray(dy)

        self._rhs_numpy = _rhs_numpy
        self._d = d

                                                                        
    def ivp_solve(
        self,
        theta_0: jnp.ndarray | np.ndarray,
        v_0: jnp.ndarray | np.ndarray,
        t_span: Tuple[float, float] = (0.0, 1.0),
        n_eval_points: int = 128,
    ) -> GeodesicPath:
        """
        Solve the geodesic IVP: given initial position and velocity, integrate
        the geodesic ODE forward in time.

            θ(0) = θ₀,  θ̇(0) = v₀

        Parameters
        ----------
        theta_0      : array of shape (d,) — initial manifold position
        v_0          : array of shape (d,) — initial velocity (tangent vector)
        t_span       : (t_start, t_end) — integration interval
        n_eval_points: number of dense output points

        Returns
        -------
        GeodesicPath
        """
        theta_0 = np.asarray(theta_0, dtype=np.float64)
        v_0 = np.asarray(v_0, dtype=np.float64)
        d = self._d

        y0 = np.concatenate([theta_0, v_0])
        t_eval = np.linspace(t_span[0], t_span[1], n_eval_points)

        sol = solve_ivp(
            fun=self._rhs_numpy,
            t_span=t_span,
            y0=y0,
            method="DOP853",
            t_eval=t_eval,
            rtol=self.rtol,
            atol=self.atol,
            dense_output=False,
        )

        theta_path = sol.y[:d, :].T              
        v_path = sol.y[d:, :].T                  

        arc_length = self._compute_arc_length(theta_path, v_path, sol.t)

        return GeodesicPath(
            t=sol.t,
            theta=theta_path,
            theta_dot=v_path,
            arc_length=float(arc_length),
            converged=sol.success,
            n_evals=sol.nfev,
        )

                                                                        
    def bvp_solve(
        self,
        theta_0: jnp.ndarray | np.ndarray,
        theta_1: jnp.ndarray | np.ndarray,
        t_span: Tuple[float, float] = (0.0, 1.0),
        n_nodes: int = 64,
        n_eval_points: int = 128,
    ) -> GeodesicPath:
        """
        Solve the geodesic BVP: find the geodesic connecting θ₀ to θ₁.

            θ(0) = θ₀,  θ(T) = θ₁

        Uses a shooting method: iterate on the initial velocity v₀ until
        the IVP trajectory reaches θ₁ within tolerance bvp_tol.

        Initial guess for v₀: straight-line Euclidean velocity (θ₁ - θ₀) / T.
        Optimizer: L-BFGS-B on the squared terminal residual ‖γ(T) - θ₁‖²_G.

        Parameters
        ----------
        theta_0      : array of shape (d,) — start point
        theta_1      : array of shape (d,) — end point
        t_span       : (t_start, t_end) — geodesic parameter range
        n_nodes      : discretization nodes for BVP integration
        n_eval_points: dense output resolution of the final path

        Returns
        -------
        GeodesicPath — the optimal geodesic connecting θ₀ to θ₁
        """
        theta_0 = np.asarray(theta_0, dtype=np.float64)
        theta_1 = np.asarray(theta_1, dtype=np.float64)
        T = t_span[1] - t_span[0]
        d = self._d

                                                          
        v0_init = (theta_1 - theta_0) / T

                                                   
        n_obj_evals: list[int] = [0]

        def shooting_objective(v0_flat: np.ndarray) -> Tuple[float, np.ndarray]:
            n_obj_evals[0] += 1
            v0 = v0_flat.reshape(d)
            y0 = np.concatenate([theta_0, v0])

            sol = solve_ivp(
                fun=self._rhs_numpy,
                t_span=t_span,
                y0=y0,
                method="DOP853",
                t_eval=[t_span[1]],
                rtol=self.rtol,
                atol=self.atol,
                dense_output=False,
            )

            if not sol.success or sol.y.shape[1] == 0:
                                                           
                return 1e10, np.zeros_like(v0_flat)

            theta_T = sol.y[:d, -1]
            residual = theta_T - theta_1

                                                      
            G1 = np.asarray(
                self.manifold.metric_tensor(jnp.asarray(theta_1, dtype=jnp.float64))
            )
            loss = float(residual @ G1 @ residual)

                                                                             
            return loss, np.zeros_like(v0_flat)                                    

                               
        result = minimize(
            fun=lambda v: shooting_objective(v)[0],
            x0=v0_init.flatten(),
            method="L-BFGS-B",
            options={
                "maxiter": self.max_bvp_iter,
                "ftol": self.bvp_tol ** 2,
                "gtol": self.bvp_tol,
            },
        )

        v0_opt = result.x.reshape(d)

                                                         
        path = self.ivp_solve(
            theta_0=theta_0,
            v_0=v0_opt,
            t_span=t_span,
            n_eval_points=n_eval_points,
        )

                                                                  
        terminal_residual = np.linalg.norm(path.theta[-1] - theta_1)
        path = GeodesicPath(
            t=path.t,
            theta=path.theta,
            theta_dot=path.theta_dot,
            arc_length=path.arc_length,
            converged=result.success and (terminal_residual < self.bvp_tol * 10),
            n_evals=n_obj_evals[0],
        )

        return path

                                                                        
    def _compute_arc_length(
        self,
        theta_path: np.ndarray,
        v_path: np.ndarray,
        t_path: np.ndarray,
    ) -> float:
        """
        Compute Riemannian arc length via numerical integration:

            L(γ) = ∫₀ᵀ √(g_{ij}(γ(t)) γ̇ⁱ(t) γ̇ʲ(t)) dt

        Uses trapezoidal quadrature over the dense ODE output.

        Parameters
        ----------
        theta_path : (N, d) — positions along path
        v_path     : (N, d) — velocities along path
        t_path     : (N,)   — time points

        Returns
        -------
        float — arc length in nats^(1/2)
        """
        integrand = np.zeros(len(t_path))
        for i, (theta, v) in enumerate(zip(theta_path, v_path)):
            theta_j = jnp.asarray(theta, dtype=jnp.float64)
            v_j = jnp.asarray(v, dtype=jnp.float64)
            G = np.asarray(self.manifold.metric_tensor(theta_j))
            speed_sq = v @ G @ v
            integrand[i] = np.sqrt(max(speed_sq, 0.0))

        return float(np.trapz(integrand, t_path))

                                                                        
    def parallel_transport(
        self,
        path: GeodesicPath,
        vector: jnp.ndarray | np.ndarray,
    ) -> np.ndarray:
        """
        Parallel-transport a tangent vector along a geodesic path.

        Solves the parallel transport equation:

            DV/dt = dVᵏ/dt + Γᵏᵢⱼ(γ) γ̇ⁱ Vʲ = 0

        Numerically integrated alongside the geodesic using the ODE solution.

        Parameters
        ----------
        path   : GeodesicPath — pre-computed geodesic
        vector : array of shape (d,) — tangent vector at path.theta[0]

        Returns
        -------
        np.ndarray of shape (N, d) — parallel-transported vector at each step
        """
        V = np.asarray(vector, dtype=np.float64)
        d = path.param_dim
        V_transported = [V.copy()]

        for i in range(1, path.n_steps):
            theta_i = jnp.asarray(path.theta[i - 1], dtype=jnp.float64)
            v_i = jnp.asarray(path.theta_dot[i - 1], dtype=jnp.float64)
            dt = path.t[i] - path.t[i - 1]

            Gamma = np.asarray(christoffel_symbols(self.manifold.metric_tensor, theta_i))
                                   
            dV = -np.einsum("kij,i,j->k", Gamma, np.asarray(v_i), V)
            V = V + dt * dV
            V_transported.append(V.copy())

        return np.stack(V_transported)           

                                                                        
    def exp_map(
        self,
        theta_base: jnp.ndarray | np.ndarray,
        tangent: jnp.ndarray | np.ndarray,
        t: float = 1.0,
    ) -> np.ndarray:
        """
        Riemannian exponential map: Exp_{θ₀}(v) = γ(t) where γ(0) = θ₀, γ̇(0) = v.

        Parameters
        ----------
        theta_base : array of shape (d,) — base point
        tangent    : array of shape (d,) — tangent vector at base
        t          : float — geodesic time parameter

        Returns
        -------
        np.ndarray of shape (d,) — endpoint of the geodesic
        """
        path = self.ivp_solve(theta_base, tangent, t_span=(0.0, t), n_eval_points=64)
        return path.theta[-1]

    def log_map(
        self,
        theta_base: jnp.ndarray | np.ndarray,
        theta_target: jnp.ndarray | np.ndarray,
        t_span: Tuple[float, float] = (0.0, 1.0),
    ) -> np.ndarray:
        """
        Riemannian logarithmic map: Log_{θ₀}(θ₁) = v₀, the initial velocity
        of the geodesic from θ₀ to θ₁.

        Computed as the converged initial velocity from the BVP shooting method.

        Parameters
        ----------
        theta_base   : array of shape (d,) — base point
        theta_target : array of shape (d,) — target point

        Returns
        -------
        np.ndarray of shape (d,) — tangent vector v₀ = Log_{θ₀}(θ₁)
        """
        path = self.bvp_solve(theta_base, theta_target, t_span=t_span, n_eval_points=3)
        return path.theta_dot[0]
