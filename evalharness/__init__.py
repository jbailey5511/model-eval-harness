"""model-eval-harness: same prompts, many endpoints, deterministic grades."""
from .client import ChatClient, Endpoint, HttpError, Result
from .compare import compare_reports, compare_to_markdown, load_report
from .graders import grade
from .report import to_json, to_markdown
from .runner import PromptCase, load_checkpoint, load_prompts, run_eval, summarize

__all__ = [
    "ChatClient", "Endpoint", "HttpError", "Result", "PromptCase",
    "grade", "load_prompts", "load_checkpoint", "run_eval", "summarize",
    "to_json", "to_markdown",
    "compare_reports", "compare_to_markdown", "load_report",
]
__version__ = "0.2.0"
