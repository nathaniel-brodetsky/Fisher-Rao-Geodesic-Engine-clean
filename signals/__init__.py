"""
signals
=======
Real-time regime-shift detection via information-geometric curvature invariants.

Exports
-------
CurvatureMonitor       : Main regime detection class.
RegimeAlert            : Alert data structure (severity, delta_K, composite score).
CurvatureSignalHistory : Rolling signal history across a sequence of states.
AlertSeverity          : Enum: NONE / WATCH / ALERT / CRITICAL.
SignalType             : Enum: TRACE / FROBENIUS / SCALAR / COMPOSITE.
"""

from signals.curvature import (
    CurvatureMonitor,
    RegimeAlert,
    CurvatureSignalHistory,
    AlertSeverity,
    SignalType,
)

__all__ = [
    "CurvatureMonitor",
    "RegimeAlert",
    "CurvatureSignalHistory",
    "AlertSeverity",
    "SignalType",
]
