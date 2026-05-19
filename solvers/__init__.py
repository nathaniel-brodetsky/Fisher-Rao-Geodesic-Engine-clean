"""
solvers
=======
Differential-geometric ODE solvers for geodesics on the statistical manifold.

Exports
-------
GeodesicSolver : IVP and BVP geodesic solver (shooting method + DOP853).
GeodesicPath   : Container for the geodesic solution trajectory.
christoffel_symbols   : JAX-compiled Christoffel symbol computation.
geodesic_acceleration : θ̈ = -Γᵏᵢⱼ θ̇ⁱ θ̇ʲ
"""

from solvers.geodesic import (
    GeodesicSolver,
    GeodesicPath,
    christoffel_symbols,
    geodesic_acceleration,
)

__all__ = [
    "GeodesicSolver",
    "GeodesicPath",
    "christoffel_symbols",
    "geodesic_acceleration",
]
