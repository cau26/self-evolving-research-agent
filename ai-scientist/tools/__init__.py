"""Tools package.

Reusable, agent-agnostic utilities:

- :mod:`tools.llm_client` - provider-agnostic LLM access.
- :mod:`tools.experiment_runner` - low-level experiment execution.
- :mod:`tools.metrics` - shared evaluation metrics.

Tools contain mechanics, not research policy; agents decide *when* to use them.

Note: :class:`~tools.experiment_runner.ExperimentRunner` depends on
:mod:`core.schemas`, so it is imported directly from its module rather than
re-exported here. Re-exporting it would make importing the lightweight
:class:`~tools.llm_client.LLMClient` pull in the ``core`` layer and create an
import cycle. Import it with
``from tools.experiment_runner import ExperimentRunner``.
"""

from tools.llm_client import LLMClient

__all__ = ["LLMClient"]
