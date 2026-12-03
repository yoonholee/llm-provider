"""Thin LLM wrapper with async batching, per-key daily caps, and a per-machine call ledger.

Usage:
    from llm_provider import LLM
    llm = LLM("gpt-5.6-luna", run="my-experiment")
    results = llm.generate(["What is 2+2?", "Name a color."])
"""

from llm_provider.caps import BudgetExceeded, grant, run_status, settle_grant
from llm_provider.models import MODELS, cost
from llm_provider.provider import LLM, Completion, multi_chat, multi_generate

__all__ = [
    "LLM",
    "MODELS",
    "BudgetExceeded",
    "Completion",
    "cost",
    "grant",
    "multi_chat",
    "multi_generate",
    "run_status",
    "settle_grant",
]
