"""Pydantic request schemas with strict input size and enum validation."""

from typing import Literal
from pydantic import BaseModel, Field
from legal_ai.service import MAX_CLAUSE_CHARS, MAX_CONTRACT_CHARS


class ClauseRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CLAUSE_CHARS)
    use_headings: bool = False


class ContractRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CONTRACT_CHARS)
    model: Literal["mlp", "decision_tree", "baseline"] = "mlp"
    use_headings: bool = False
    check_prolog: bool = False
