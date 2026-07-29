"""BBH waveform generation (IMRPhenomD, zero spin) and intrinsic-parameter sampling."""
from __future__ import annotations

import numpy as np
from pycbc.waveform import get_td_waveform

from tfg_gw.config import (
    APPROXIMANT,
    F_LOWER,
    MASS_MAX,
    MASS_MIN,
    MASS_RATIO_MAX,
    SAMPLE_RATE,
    SPIN,
)


def sample_bbh_masses(rng: np.random.Generator) -> tuple[float, float]:
    """Sample (m1, m2) with m1 >= m2, each uniform in [MASS_MIN, MASS_MAX], q <= MASS_RATIO_MAX.

    Rejection sampling is cheap enough; ~96% acceptance in the default range.
    """
    while True:
        m1 = rng.uniform(MASS_MIN, MASS_MAX)
        m2 = rng.uniform(MASS_MIN, MASS_MAX)
        if m1 < m2:
            m1, m2 = m2, m1
        if m1 / m2 <= MASS_RATIO_MAX:
            return float(m1), float(m2)


def sample_extrinsic(rng: np.random.Generator) -> dict[str, float]:
    """Isotropic sky / orientation sampling."""
    return {
        "ra": float(rng.uniform(0.0, 2.0 * np.pi)),
        "dec": float(np.arcsin(rng.uniform(-1.0, 1.0))),
        "psi": float(rng.uniform(0.0, np.pi)),
        "iota": float(np.arccos(rng.uniform(-1.0, 1.0))),
    }


def generate_bbh_waveform(
    m1: float,
    m2: float,
    *,
    distance_mpc: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (h_plus, h_cross) in the time domain with IMRPhenomD at 4096 Hz.

    distance_mpc is a reference distance; the final injection is rescaled to hit a target SNR,
    so this value is a placeholder.
    Returns numpy arrays; the caller decides where to place the peak.
    """
    hp, hc = get_td_waveform(
        approximant=APPROXIMANT,
        mass1=m1,
        mass2=m2,
        spin1z=SPIN,
        spin2z=SPIN,
        delta_t=1.0 / SAMPLE_RATE,
        f_lower=F_LOWER,
        distance=distance_mpc,
    )
    return np.asarray(hp.data), np.asarray(hc.data)
