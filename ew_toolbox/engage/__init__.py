"""An aircraft with a jammer against search-and-track radars, and jamming policies for it, one of them learned.

* :mod:`.model` - radars, the jammer, the scoring and the step-by-step engagement
* :mod:`.agent` - fixed policies, a rule of thumb, and a Q-learning agent
* :mod:`.plots` - the flight on a map with its timeline, and the training curve (imported on demand)
"""

from .agent import QAgent, always, demo_scenario, evaluate, random_scenario, rule_of_thumb, test_set
from .model import (
    ACTIONS,
    Engagement,
    History,
    Jammer,
    Radar,
    Scenario,
    albersheim_snr_db,
    describe_obs,
    detection_probability,
)

__all__ = ["ACTIONS", "Engagement", "History", "Jammer", "QAgent", "Radar", "Scenario", "detection_probability",
           "albersheim_snr_db", "always", "demo_scenario", "describe_obs", "evaluate", "random_scenario",
           "rule_of_thumb", "test_set"]
