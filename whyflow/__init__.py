"""whyflow: workflows where every step carries its code and the reason it exists."""

from whyflow.dag import DAG
from whyflow.workflow import Workflow

__all__ = ["DAG", "Workflow"]