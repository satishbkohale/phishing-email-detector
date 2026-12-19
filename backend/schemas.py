"""Pydantic request and response schemas for the PhishGuard API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ml.config import MAX_BODY_LENGTH


class PredictRequest(BaseModel):
    """Input payload for ``POST /predict``."""

    model_config = ConfigDict(str_strip_whitespace=False)

    subject: str = Field(default="", description="Email subject line.")
    body: str = Field(default="", description="Email body text (truncated at 20,000 chars).")
    sender: Optional[str] = Field(
        default=None,
        description="Optional sender address or display name (never logged or stored).",
    )

    @field_validator("body")
    @classmethod
    def truncate_long_body(cls, value: str) -> str:
        """Truncate bodies longer than ``MAX_BODY_LENGTH`` to bound inference cost."""
        if len(value) > MAX_BODY_LENGTH:
            return value[:MAX_BODY_LENGTH]
        return value

    @model_validator(mode="after")
    def reject_empty_email(self) -> "PredictRequest":
        """Reject requests where both subject and body are empty or whitespace."""
        if not self.subject.strip() and not self.body.strip():
            raise ValueError("At least one of 'subject' or 'body' must contain non-empty text.")
        return self


class PredictResponse(BaseModel):
    """Prediction response returned by ``POST /predict``."""

    label: Literal["phishing", "safe"] = Field(description="Predicted class label.")
    phishing_probability: float = Field(
        ge=0.0,
        le=1.0,
        description="Estimated probability that the email is phishing (0 to 1).",
    )
    top_terms: list[str] = Field(
        default_factory=list,
        description="Up to 5 terms pushing the prediction most toward phishing.",
    )
    model_version: str = Field(description="Semantic version of the serving model.")


class HealthResponse(BaseModel):
    """Response returned by ``GET /health``."""

    status: Literal["ok"] = Field(default="ok")
