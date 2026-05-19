"""
=========================
Fisher Information Matrix (FIM) as the Riemannian metric tensor on the
statistical manifold of multivariate Gaussian distributions.

Parametrization
---------------
Each point θ ∈ ℝᵈ on the manifold encodes a distribution N(μ, LL^T) via:

    θ = [μ₁, ..., μₙ, L₁₁, L₂₁, L₂₂, L₃₁, ...]   (Cholesky half-vectorization)

where L is the unique lower-triangular Cholesky factor with Lᵢᵢ > 0.
This parametrization is global (covers all of PD(n)) and avoids any
constrained optimization.

Fisher Information Matrix (Exact, Closed Form)
----------------------------------------------
For the Cholesky-parametrized Gaussian, the FIM has the block structure:

    G(θ) = ⎛ Σ⁻¹    0   ⎞
            ⎝  0    G_LL ⎠

where the Cholesky block is derived analytically via the Isserlis-Wick
theorem on u = L⁻¹(x - μ) ~ N(0, Iₙ):

    G_LL[a,b] = (Σ⁻¹)_{rₐ,r_b} δ_{sₐ,s_b} + (L⁻ᵀ)_{rₐ,s_b} (L⁻ᵀ)_{r_b,sₐ}

This formula is exact and avoids all Monte Carlo sampling.

References
----------
- Amari (2016), Ch. 2: Information Geometry and Its Applications.
- Magnus & Neudecker (1999): Matrix Differential Calculus.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple, Tuple

import jax
import jax.numpy as jnp
import numpy as np

                                                                               
jax.config.update("jax_enable_x64", True)


class ManifoldPoint(NamedTuple):
    """
    A point on the statistical manifold of multivariate Gaussians.

    Encodes a distribution p(x) = N(μ, LL^T) via its Cholesky factor L.

    Attributes
    ----------
    mu : jnp.ndarray, shape (n,)
        Mean vector.
    L : jnp.ndarray, shape (n, n)
        Lower-triangular Cholesky factor. Satisfies: Σ = L @ L.T, diag(L) > 0.
    """
    mu: jnp.ndarray
    L: jnp.ndarray

    @property
    def sigma(self) -> jnp.ndarray:
        """Recover the full covariance matrix Σ = LL^T."""
        return self.L @ self.L.T

    @property
    def n(self) -> int:
        """Dimension of the Gaussian."""
        return self.mu.shape[0]

    @property
    def param_dim(self) -> int:
        """Dimension of the parameter vector θ."""
        n = self.n
        return n + n * (n + 1) // 2


def _tril_idx(n: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Returns (row_indices, col_indices) for the lower triangular entries of n×n."""
    rows, cols = jnp.tril_indices(n)
    return rows, cols


def pack_theta(point: ManifoldPoint) -> jnp.ndarray:
    """
    Pack a ManifoldPoint into a flat Cholesky parameter vector θ.

        θ = [μ₁, ..., μₙ, L₁₁, L₂₁, L₂₂, L₃₁, L₃₂, L₃₃, ...]

    Parameters
    ----------
    point : ManifoldPoint

    Returns
    -------
    jnp.ndarray of shape (n + n*(n+1)//2,)
    """
    n = point.n
    rows, cols = _tril_idx(n)
    return jnp.concatenate([point.mu, point.L[rows, cols]])


def unpack_theta(theta: jnp.ndarray, n: int) -> ManifoldPoint:
    """
    Unpack a flat parameter vector θ into a ManifoldPoint.

    Parameters
    ----------
    theta : jnp.ndarray of shape (n + n*(n+1)//2,)
    n : int
        Dimension of the Gaussian.

    Returns
    -------
    ManifoldPoint
    """
    rows, cols = _tril_idx(n)
    mu = theta[:n]
    L_flat = theta[n:]
    L = jnp.zeros((n, n), dtype=theta.dtype).at[rows, cols].set(L_flat)
    return ManifoldPoint(mu=mu, L=L)


def log_prob(theta: jnp.ndarray, x: jnp.ndarray, n: int) -> jnp.ndarray:
    """
    Log-likelihood of observation x under N(μ, LL^T), parametrized by θ.

        log p(x|θ) = -n/2 log(2π) - Σᵢ log Lᵢᵢ - ½ ‖L⁻¹(x - μ)‖²

    This function is JAX-differentiable to arbitrary order with respect to θ.

    Parameters
    ----------
    theta : jnp.ndarray of shape (d,)
    x     : jnp.ndarray of shape (n,)
    n     : int

    Returns
    -------
    jnp.ndarray scalar
    """
    point = unpack_theta(theta, n)
    diff = x - point.mu
                                                  
    alpha = jax.scipy.linalg.solve_triangular(point.L, diff, lower=True)
    log_det_L = jnp.sum(jnp.log(jnp.diag(point.L)))
    return (
        -0.5 * n * jnp.log(2.0 * jnp.pi)
        - log_det_L
        - 0.5 * jnp.dot(alpha, alpha)
    )


@dataclass(frozen=True)
class GaussianFisherManifold:
    """
    Statistical manifold of n-dimensional multivariate Gaussians, equipped
    with the Fisher-Rao metric tensor (Fisher Information Matrix).

    The manifold M = {N(μ, Σ) : μ ∈ ℝⁿ, Σ ∈ PD(n)} is a Riemannian manifold
    of dimension d = n + n(n+1)/2, with metric:

        g_{ij}(θ) = E_{p(x|θ)}[∂ᵢ log p · ∂ⱼ log p]

    Parametrization: θ = (μ, vech(L)), Σ = LL^T.

    Parameters
    ----------
    n_assets : int
        Dimension of the underlying Gaussian (number of assets/factors).
    regularization : float
        Tikhonov regularization added to the FIM diagonal for numerical
        stability when Σ is near-singular. Default: 1e-9.
    """

    n_assets: int
    regularization: float = 1e-9

    @property
    def param_dim(self) -> int:
        """Dimension d of the parameter manifold."""
        n = self.n_assets
        return n + n * (n + 1) // 2

                                                                        
    def metric_tensor(self, theta: jnp.ndarray) -> jnp.ndarray:
        """
        Compute the Fisher Information Matrix G(θ) at a point on the manifold.

        Uses the exact closed-form formula for the Cholesky-parametrized
        multivariate Gaussian, derived via the Isserlis-Wick theorem.

        FIM structure:
            G_μμ = Σ⁻¹
            G_μL = 0
            G_LL[a,b] = (Σ⁻¹)_{rₐ,r_b} δ_{sₐ,s_b} + (L⁻ᵀ)_{rₐ,s_b}(L⁻ᵀ)_{r_b,sₐ}

        Parameters
        ----------
        theta : jnp.ndarray of shape (d,)

        Returns
        -------
        G : jnp.ndarray of shape (d, d)  — symmetric positive-definite
        """
        return _analytical_fim(theta, self.n_assets, self.regularization)

    def metric_inverse(self, theta: jnp.ndarray) -> jnp.ndarray:
        """
        Compute the inverse metric tensor G⁻¹(θ).

        Used for raising indices in Christoffel symbol computation:
            Γᵏᵢⱼ = ½ gᵏˡ (∂ᵢgₗⱼ + ∂ⱼgₗᵢ - ∂ₗgᵢⱼ)

        Parameters
        ----------
        theta : jnp.ndarray of shape (d,)

        Returns
        -------
        G_inv : jnp.ndarray of shape (d, d)
        """
        G = self.metric_tensor(theta)
        return jnp.linalg.inv(G)

    def log_prob(self, theta: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
        """
        Log-likelihood log p(x|θ) = log N(x | μ, LL^T).

        JAX-differentiable with respect to θ.
        """
        return log_prob(theta, x, self.n_assets)

                                                                        
    def local_distance(
        self,
        theta_a: jnp.ndarray,
        theta_b: jnp.ndarray,
    ) -> jnp.ndarray:
        """
        First-order Riemannian distance approximation:

            d(a, b) ≈ √[(θ_b - θ_a)^T G(θ_a) (θ_b - θ_a)]

        Valid only for nearby points. For finite geodesic distances, use
        GeodesicSolver.arc_length().

        Parameters
        ----------
        theta_a, theta_b : jnp.ndarray of shape (d,)

        Returns
        -------
        jnp.ndarray scalar — approximate geodesic distance in nats^(1/2)
        """
        delta = theta_b - theta_a
        G = self.metric_tensor(theta_a)
        squared = jnp.einsum("i,ij,j->", delta, G, delta)
        return jnp.sqrt(jnp.maximum(squared, 0.0))

    def kl_divergence(
        self,
        theta_a: jnp.ndarray,
        theta_b: jnp.ndarray,
    ) -> jnp.ndarray:
        """
        Exact KL divergence D_KL(N_a || N_b) between two Gaussian manifold points.

            D_KL = ½ [log|Σ_b|/|Σ_a| - n + tr(Σ_b⁻¹ Σ_a) + (μ_b - μ_a)^T Σ_b⁻¹ (μ_b - μ_a)]

        Geodesic arc length approximates √(2 D_KL) for nearby points.

        Parameters
        ----------
        theta_a, theta_b : jnp.ndarray of shape (d,)

        Returns
        -------
        jnp.ndarray scalar — KL divergence in nats
        """
        n = self.n_assets
        point_a = unpack_theta(theta_a, n)
        point_b = unpack_theta(theta_b, n)

        Sigma_a = point_a.sigma
        Sigma_b = point_b.sigma
        mu_diff = point_b.mu - point_a.mu

        L_b_inv = jax.scipy.linalg.solve_triangular(point_b.L, jnp.eye(n), lower=True)
        Sigma_b_inv = L_b_inv.T @ L_b_inv

        log_det_a = 2.0 * jnp.sum(jnp.log(jnp.diag(point_a.L)))
        log_det_b = 2.0 * jnp.sum(jnp.log(jnp.diag(point_b.L)))

        return 0.5 * (
            log_det_b - log_det_a
            - n
            + jnp.trace(Sigma_b_inv @ Sigma_a)
            + jnp.einsum("i,ij,j->", mu_diff, Sigma_b_inv, mu_diff)
        )

                                                                        
    def from_moments(
        self,
        mu: np.ndarray | jnp.ndarray,
        sigma: np.ndarray | jnp.ndarray,
    ) -> jnp.ndarray:
        """
        Convert (μ, Σ) moment representation to Cholesky parameter vector θ.

        Parameters
        ----------
        mu    : array of shape (n,) — mean vector
        sigma : array of shape (n, n) — symmetric positive-definite covariance

        Returns
        -------
        jnp.ndarray of shape (d,) — manifold parameter vector θ
        """
        mu_j = jnp.asarray(mu, dtype=jnp.float64)
        sigma_j = jnp.asarray(sigma, dtype=jnp.float64)

                                                              
        sigma_sym = 0.5 * (sigma_j + sigma_j.T)
        L = jnp.linalg.cholesky(sigma_sym)
        point = ManifoldPoint(mu=mu_j, L=L)
        return pack_theta(point)

    def to_moments(
        self,
        theta: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Convert parameter vector θ to (μ, Σ) moment representation.

        Parameters
        ----------
        theta : jnp.ndarray of shape (d,)

        Returns
        -------
        (mu, sigma) : Tuple[jnp.ndarray, jnp.ndarray]
        """
        point = unpack_theta(theta, self.n_assets)
        return point.mu, point.sigma

    def interpolate_linear(
        self,
        theta_0: jnp.ndarray,
        theta_1: jnp.ndarray,
        t: float,
    ) -> jnp.ndarray:
        """
        Euclidean linear interpolation in parameter space.

        This is the Euclidean baseline — NOT the geodesic path.
        Used only for comparison and as the shooting-method initial guess.

        Parameters
        ----------
        theta_0, theta_1 : jnp.ndarray of shape (d,)
        t : float in [0, 1]

        Returns
        -------
        jnp.ndarray of shape (d,) — interpolated parameter vector
        """
        return (1.0 - t) * theta_0 + t * theta_1


@partial(jax.jit, static_argnums=(1,))
def _analytical_fim(
    theta: jnp.ndarray,
    n: int,
    regularization: float,
) -> jnp.ndarray:
    """
    Exact Fisher Information Matrix for N(μ, LL^T) via Isserlis-Wick theorem.

    Derivation sketch
    -----------------
    The score function for lower-triangular index (r,s) with r ≥ s is:

        ∂ log p / ∂L_{rs} = -δ_{rs}/L_{rr} + v_r u_s

    where u = L⁻¹(x - μ) ~ N(0, Iₙ), v = L⁻ᵀu = Σ⁻¹(x - μ).

    The FIM element G_LL[a,b] = E[score_a · score_b] reduces (after applying
    the 4th-order Gaussian moment identity and using the fact that
    δ_{rs}/L_{rr} = (L⁻ᵀ)_{rs} for lower-triangular indices) to:

        G_LL[a,b] = (Σ⁻¹)_{rₐ,r_b} δ_{sₐ,s_b} + (L⁻ᵀ)_{rₐ,s_b}(L⁻ᵀ)_{r_b,sₐ}

    This formula is exact, has no approximation error, and runs in O(d²) time.
    """
    rows, cols = jnp.tril_indices(n)
    d_L = n * (n + 1) // 2
    d_total = n + d_L

    point = unpack_theta(theta, n)
    L = point.L

                            
    L_inv = jax.scipy.linalg.solve_triangular(L, jnp.eye(n, dtype=theta.dtype), lower=True)

                   
    Sigma_inv = L_inv.T @ L_inv          

                            
    LT_inv = L_inv.T          

                                                                         
    G_mumu = Sigma_inv          

                                                                                        
    ra = rows[:, None]                             
    sa = cols[:, None]             
    rb = rows[None, :]                             
    sb = cols[None, :]             

                                           
    term1 = Sigma_inv[ra, rb] * (sa == sb).astype(theta.dtype)              

                                             
    term2 = LT_inv[ra, sb] * LT_inv[rb, sa]              

    G_LL = term1 + term2              

                                                                           
    G = jnp.zeros((d_total, d_total), dtype=theta.dtype)
    G = G.at[:n, :n].set(G_mumu)
    G = G.at[n:, n:].set(G_LL)

                                                     
    G_sym = 0.5 * (G + G.T)
    return G_sym + regularization * jnp.eye(d_total, dtype=theta.dtype)


@partial(jax.jit, static_argnums=(1, 2))
def fim_via_outer_product(
    theta: jnp.ndarray,
    n: int,
    n_mc_samples: int = 4096,
    rng_seed: int = 0,
) -> jnp.ndarray:
    """
    Monte Carlo Fisher Information Matrix via the outer product estimator:

        F(θ) ≈ (1/N) Σᵢ ∇ log p(xᵢ|θ) ∇ log p(xᵢ|θ)^T

    Used for validation against the analytical formula and for non-Gaussian
    generalizations.

    Parameters
    ----------
    theta       : jnp.ndarray of shape (d,)
    n           : int — Gaussian dimension
    n_mc_samples: int — number of Monte Carlo samples
    rng_seed    : int

    Returns
    -------
    jnp.ndarray of shape (d, d)
    """
    point = unpack_theta(theta, n)
    key = jax.random.PRNGKey(rng_seed)
                                                    
    z = jax.random.normal(key, shape=(n_mc_samples, n))
    samples = point.mu + z @ point.L.T          

    score_fn = jax.grad(lambda t, x: log_prob(t, x, n))
    scores = jax.vmap(lambda x: score_fn(theta, x))(samples)          

    return jnp.mean(
        jax.vmap(lambda s: jnp.outer(s, s))(scores),
        axis=0,
    )
