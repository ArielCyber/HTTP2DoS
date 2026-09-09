"""Opt-in, validation-only EVT POT calibration; no streaming or heuristic fallback."""

import logging

import numpy as np

from src.spot import SPOT

logger = logging.getLogger(__name__)


def validate_pot_options(pot_init=0.98, pot_tail=0.001):
    """Reject settings that cannot define an upper-tail quantile.

    Applies to both calibrations, since the retrospective path also seeds its
    threshold search with a POT fit at these settings.
    """
    if not np.isfinite(pot_init) or not 0 < pot_init < 1:
        raise ValueError("--pot_init must be finite and satisfy 0 < pot_init < 1")
    if (
        not np.isfinite(pot_tail)
        or not 0 < pot_tail < 1 - pot_init
        # Also reject decimal boundaries such as .98 + .02 == 1, where
        # subtraction alone rounds 1 - .98 slightly above .02.
        or pot_init + pot_tail >= 1
    ):
        raise ValueError(
            "--pot_tail must be finite and satisfy 0 < pot_tail < 1 - pot_init "
            "for an upper-tail quantile beyond the initial threshold"
        )


class ValidationPOTError(ValueError):
    """Calibration failed without a fallback; metadata records the attempted fit."""

    def __init__(self, metadata):
        self.metadata = metadata.copy()
        super().__init__(
            "Actual POT source=validation failed (no fallback): " + metadata["failure"]
        )


def actual_pot_threshold_from_val(val_scores, pot_init=0.98, pot_tail=0.001):
    """Return SPOT's initialized extreme_quantile directly, plus provenance.

    No test stream or labels are accepted. SPOT uses sorted[floor(init*n)]
    (not an interpolated percentile), with strict exceedances. The effective
    init is the empirical CDF at that threshold, including ties. Require at
    least three peaks and two distinct excesses as a minimal degeneracy guard;
    this is not a statistical guarantee of a reliable tail estimate. Never
    lower the requested init, clip the fitted quantile, or substitute a fallback.
    """
    meta = {
        "method": "actual_pot",
        "source": "validation",
        "status": "failed",
        "requested_init": float(pot_init),
        "effective_init": None,
        "tail_risk": float(pot_tail),
        "initial_threshold": None,
        "fitted_threshold": None,
        "n_validation": 0,
        "n_peaks": 0,
        "observed_tail_fraction": None,
        "failure": None,
    }
    try:
        validate_pot_options(pot_init, pot_tail)
        scores = np.asarray(val_scores, dtype=np.float64).ravel()
        meta["n_validation"] = int(scores.size)
        if not scores.size or not np.all(np.isfinite(scores)):
            raise ValueError("validation scores must be nonempty and entirely finite")
        initial = float(np.sort(scores)[int(pot_init * scores.size)])
        peaks = scores[scores > initial] - initial
        fraction = float(peaks.size / scores.size)
        meta.update(
            initial_threshold=initial,
            n_peaks=int(peaks.size),
            observed_tail_fraction=fraction,
            effective_init=1.0 - fraction,
        )
        if not np.all(np.isfinite(peaks)):
            raise ValueError("validation excesses overflowed; rescale the scores")
        if peaks.size < 3 or np.unique(peaks).size < 2:
            raise ValueError(
                "degenerate validation tail: need at least 3 strict exceedances "
                "and 2 distinct excesses at the requested init"
            )
        if not pot_tail < fraction:
            raise ValueError(
                "--pot_tail must be below the observed validation tail fraction "
                f"({fraction:.8g}); account for sample size and ties"
            )
        spot = SPOT(pot_tail)
        # An empty stream is sufficient: initialize uses only init_data.
        spot.fit(scores, np.empty(0, dtype=np.float64))
        spot.initialize(level=pot_init, min_extrema=False, verbose=False)
        threshold = float(spot.extreme_quantile)
        meta["fitted_threshold"] = threshold if np.isfinite(threshold) else None
        if not np.isfinite(threshold) or threshold <= initial:
            raise ValueError(
                f"invalid fitted extreme_quantile={threshold}: must be finite "
                "and above the initial threshold"
            )
        # Actual EVT may legitimately extrapolate above max(validation).
        meta.update(fitted_threshold=threshold, status="success")
    except Exception as exc:
        meta["failure"] = str(exc)
        logger.error("[pot-val] source=validation status=failed (no fallback) %s", meta)
        raise ValidationPOTError(meta) from exc
    logger.info("[pot-val] source=validation status=success %s", meta)
    return threshold, meta
