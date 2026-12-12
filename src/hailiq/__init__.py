"""HailIQ: a self-hosted AI gateway."""

import os

# LiteLLM fetches a model price map from the internet on import unless told not to.
# Use the bundled copy: no network calls at startup, and tests stay offline.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

__version__ = "0.2.0"
