"""app/models/schemas.py — request and response shapes."""
from pydantic import BaseModel, Field
from typing import List, Optional


class Citation(BaseModel):
    document_name:  str
    document_title: str = ""
    page_number:    str = ""
    total_pages:    str = ""
    relevance_order: Optional[int] = None


class GenerateSOWRequest(BaseModel):
    trade: str = Field(..., example="Plumbing")
    market_sector: str = Field(..., example="Healthcare")
    description: str = Field(
        ...,
        example="Install hot and cold water supply lines and drainage in surgical suites",
    )
    project_name:     Optional[str] = None
    project_location: Optional[str] = None


class GenerateSOWResponse(BaseModel):
    sow_draft:     str
    citations:     List[Citation]
    trade:         str
    market_sector: str
    cache_hit:     bool  = False
    tokens_used:   Optional[int] = None


class ValidateSOWRequest(BaseModel):
    trade:           str = Field(..., example="Plumbing")
    market_sector:   str = Field(..., example="Healthcare")
    sow_text:        str
    validation_type: str = Field(
        default="completeness",
        description="completeness | conciseness | language_quality | gaps",
    )


class ValidationFinding(BaseModel):
    section:    str
    finding:    str
    severity:   str   # high | medium | low
    suggestion: str


class ValidateSOWResponse(BaseModel):
    overall_quality_score: float
    summary:    str
    findings:   List[ValidationFinding]
    citations:  List[Citation]
    cache_hit:  bool = False
