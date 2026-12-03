"""Traffic-free, severity-aware pothole handling for the laneless highway.

Pure, dependency-light modules:

* :mod:`.geometry` - pothole ellipses, wheel geometry, segment overlap;
* :mod:`.contact` - swept wheel contact, entries/exits and cost models;
* :mod:`.scenarios` - deterministic families, pools and severity variants;
* :mod:`.config` - the experiment configuration and the four arms.

:mod:`.env` assembles the opt-in wrappers around ``lane-free-v0`` and
:mod:`.runtime` resolves the canonical notebook contract for it.
"""

from .config import ARM_ORDER, ARMS, PotholeExperimentConfig, PotholeObservationConfig, TaskConfig
from .contact import FULL_COST, SEVERITY_BLIND_COST, SPEED_NEUTRAL_COST, ContactTracker, CostModel
from .geometry import WHEEL_IDS, Pothole, WheelGeometry, segment_inside_fraction, segment_inside_interval
from .scenarios import (
    FAMILIES,
    SEVERITY_LEVELS,
    Scenario,
    ScenarioSpace,
    evaluation_scenarios,
    generate_layout,
    sample_training_scenario,
    severity_variants,
)

__all__ = [
    "ARM_ORDER",
    "ARMS",
    "FAMILIES",
    "FULL_COST",
    "SEVERITY_BLIND_COST",
    "SEVERITY_LEVELS",
    "SPEED_NEUTRAL_COST",
    "WHEEL_IDS",
    "ContactTracker",
    "CostModel",
    "Pothole",
    "PotholeExperimentConfig",
    "PotholeObservationConfig",
    "Scenario",
    "ScenarioSpace",
    "TaskConfig",
    "WheelGeometry",
    "evaluation_scenarios",
    "generate_layout",
    "sample_training_scenario",
    "segment_inside_fraction",
    "segment_inside_interval",
    "severity_variants",
]
