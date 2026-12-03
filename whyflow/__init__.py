"""whyflow: workflows where every step carries its code and the reason it exists."""

from importlib.metadata import PackageNotFoundError, version

from whyflow.adjustment import check_adjustment
from whyflow.bayes import summarize_samples
from whyflow.checks import check_recovery
from whyflow.dag import DAG
from whyflow.sim import Simulation, inv_logit, logit, pick
from whyflow.workflow import Workflow

try:
    __version__ = version("whyflow")
except PackageNotFoundError:  # running from a source folder that wasn't installed
    __version__ = "0.0.0"

__all__ = [
    "DAG", "Simulation", "Workflow", "check_adjustment", "check_recovery", "inv_logit", "logit", "pick",
    "summarize_samples", "__version__",
]
