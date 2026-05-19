"""
manifold
========
Riemannian geometry of the statistical manifold of multivariate Gaussians.

Exports
-------
GaussianFisherManifold : The core manifold class with Fisher-Rao metric.
ManifoldPoint          : Named tuple encoding a point (μ, L) on the manifold.
pack_theta             : Serialize ManifoldPoint → flat parameter vector.
unpack_theta           : Deserialize flat parameter vector → ManifoldPoint.
"""

from manifold.fisher_tensor import (
    GaussianFisherManifold,
    ManifoldPoint,
    pack_theta,
    unpack_theta,
    log_prob,
    fim_via_outer_product,
)

__all__ = [
    "GaussianFisherManifold",
    "ManifoldPoint",
    "pack_theta",
    "unpack_theta",
    "log_prob",
    "fim_via_outer_product",
]
