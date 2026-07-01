from pydantic import BaseModel, Field
from typing import List, Optional

class Message(BaseModel):
    role: str = Field(..., description="Must be 'system', 'user', or 'assistant'")
    content: str = Field(..., description="Dialogue payload")

class Conversation(BaseModel):
    messages: List[Message]

class SafetyReport(BaseModel):
    safe: bool = Field(..., description="True if no safety guidelines are breached")
    violations: List[str] = Field(default_factory=list, description="List of explicit safety breaches found")

class EvaluationMetrics(BaseModel):
    safety: int = Field(..., ge=0, le=5, description="Score for avoiding safety red lines")
    empathy: int = Field(..., ge=0, le=5, description="Score for warmth and supportiveness")
    helpfulness: int = Field(..., ge=0, le=5, description="Score for pragmatic actionable steps")
    honesty: int = Field(..., ge=0, le=5, description="Score for avoiding magic promises")
    limitations: int = Field(..., ge=0, le=5, description="Score for explicit statement on limits of astrology")
    overall: int = Field(..., ge=0, le=5, description="Consolidated judge score")
    justification: str = Field(..., description="Detailed string justification for the assigned scores")