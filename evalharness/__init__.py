"""model-eval-harness: same prompts, many endpoints, deterministic grades."""
from .client import ChatClient, Endpoint, Result
from .graders import grade
from .report import to_json, to_markdown
from .runner import PromptCase, load_prompts, run_eval, summarize

__all__ = [
    "ChatClient", "Endpoint", "Result", "PromptCase",
    "grade", "load_prompts", "run_eval", "summarize",
    "to_json", "to_markdown",
]
__version__ = "0.1.0"
