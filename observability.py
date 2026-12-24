"""Precision-aware paired measurement decisions, independent of held reference values.

An erased state is an exact deterministic-boundary statement, not an assertion
that the high-precision contrast was zero. A resolved sign uses an independently
calibrated paired-residual interval; all remaining cases are indeterminate.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PairedBound:
    radius: float
    calibration_count: int
    rank: int
    alpha: float


def fit_paired_bound(measured, reference, survivor, *, alpha=.05, floor=1e-6):
    """Fit a conservative survivor-conditioned rank radius from calibration alone.

    `survivor` must be a fixed, deterministic predicate set independently of
    reference residuals. A marginal coverage argument requires exchangeable
    calibration and future survivor scores under the same measurement condition.
    """
    measured=np.asarray(measured,dtype=np.float64);reference=np.asarray(reference,dtype=np.float64);survivor=np.asarray(survivor,dtype=bool)
    if measured.ndim!=1 or measured.shape!=reference.shape or measured.shape!=survivor.shape or not (np.isfinite(measured).all() and np.isfinite(reference).all()) or not (0<alpha<1 and math.isfinite(floor) and floor>=0):raise ValueError('invalid calibration data')
    with np.errstate(over='ignore',invalid='ignore'):
        scores=np.abs(measured[survivor]-reference[survivor])
    if not np.isfinite(scores).all():raise ValueError('nonfinite paired residual')
    n=len(scores);k=math.ceil((n+1)*(1-alpha))
    radius=math.inf if k>n else max(floor,float(np.sort(scores)[k-1]))
    return PairedBound(radius,n,k,alpha)


def decision_masks(measured, survivor, radius):
    """Return erased/resolved/indeterminate masks; no held reference is used.

    Boundary equality is supplied by the verified deterministic instrumentation.
    This function cannot independently certify that the supplied boundary was
    complete. On an erased path, no interval for the high-precision contrast is
    asserted. A returned resolved sign is not a guarantee conditional on calling.
    """
    measured=np.asarray(measured,dtype=np.float64);survivor=np.asarray(survivor,dtype=bool)
    if measured.ndim!=1 or survivor.shape!=measured.shape or not np.isfinite(measured).all() or math.isnan(radius) or radius<0:raise ValueError('invalid observation')
    erased=~survivor
    if np.any(erased&(measured!=0)):raise ValueError('nonzero observed contrast conflicts with exact erasure')
    positive=survivor&(measured>radius);negative=survivor&(measured < -radius)
    resolved=positive|negative;indeterminate=survivor&~resolved
    return {'erased':erased,'resolved_positive':positive,'resolved_negative':negative,'indeterminate':indeterminate}
