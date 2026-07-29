"""GWTC-1 event list for both exclusion from training and real-event evaluation."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Event:
    name: str
    gps: float
    m1: float   # Mo, median
    m2: float   # Mo, median
    distance_mpc: float
    cls: str    # "BBH" or "BNS"


# Source: GWTC-1 (Abbott et al. 2019, PRX 9 031040). Values are LIGO-quoted medians.
GWTC1_EVENTS: tuple[Event, ...] = (
    Event("GW150914", 1126259462.4, 35.6, 30.6,  440.0, "BBH"),
    Event("GW151012", 1128678900.4, 23.3, 13.6, 1080.0, "BBH"),
    Event("GW151226", 1135136350.6, 13.7,  7.7,  450.0, "BBH"),
    Event("GW170104", 1167559936.6, 31.0, 20.1,  990.0, "BBH"),
    Event("GW170608", 1180922494.5, 10.9,  7.6,  320.0, "BBH"),
    Event("GW170729", 1185389807.3, 50.6, 34.3, 2840.0, "BBH"),
    Event("GW170809", 1186302519.8, 35.2, 23.8, 1030.0, "BBH"),
    Event("GW170814", 1186741861.5, 30.7, 25.3,  600.0, "BBH"),
    Event("GW170817", 1187008882.4,  1.46, 1.27,  40.0, "BNS"),
    Event("GW170818", 1187058327.1, 35.5, 26.8, 1060.0, "BBH"),
    Event("GW170823", 1187529256.5, 39.6, 29.4, 1940.0, "BBH"),
)

# For v1 BBH evaluation (see 002_dataset_spec).
GWTC1_BBH_EVENTS: tuple[Event, ...] = tuple(e for e in GWTC1_EVENTS if e.cls == "BBH")


def event_exclusion_windows(buffer_s: float) -> list[tuple[float, float]]:
    """Return (start_gps, end_gps) intervals around each GWTC-1 event to exclude from training."""
    return [(e.gps - buffer_s, e.gps + buffer_s) for e in GWTC1_EVENTS]
