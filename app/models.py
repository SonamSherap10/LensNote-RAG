
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The question asked by the user."
    )

    topic_id: UUID = Field(
        ...,
        description="The topic whose notes should be searched."
    )

    note_id: UUID | None = Field(
        default=None,
        description="Optional note ID to restrict retrieval to one note."
    )

    conversation_id: UUID | None = Field(
        default=None,
        description="Optional ID for an existing conversation."
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value



class SourceDocument(BaseModel):
    chunk_id: int = Field(
        ...,
        description="Unique ID of the retrieved chunk."
    )

    note_id: UUID = Field(
        ...,
        description="ID of the note containing this chunk."
    )

    note_title: str = Field(
        ...,
        description="Title of the source note."
    )

    content: str = Field(
        ...,
        description="Relevant chunk content used as context."
    )

    similarity: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional cosine similarity score."
    )




class ChatResponse(BaseModel):
    answer: str = Field(
        ...,
        min_length=1,
        description="Generated answer from the RAG pipeline."
    )

    source_documents: list[SourceDocument] = Field(
        default_factory=list,
        description="Source chunks used to generate the answer."
    )

    conversation_id: UUID | None = Field(
        default=None,
        description="Conversation ID, if conversation history is supported."
    )

    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp when the response was generated."
    )

    model_used: str = Field(
        ...,
        description="LLM model used to generate the response."
    )

    cache_hit: bool = Field(
        default=False,
        description="Whether the response was served from cache."
    )




class HealthCheckResponse(BaseModel):
    status: Literal["healthy", "unhealthy"] = Field(
        ...,
        description="Current health status of the application."
    )

    environment: Literal[
        "development",
        "testing",
        "production"
    ] = Field(
        ...,
        description="Application environment."
    )

    version: str = Field(
        default="1.0.0",
        description="Application version."
    )

    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp when the health check was performed."
    )



class IngestionRequest(BaseModel):
    note_id: UUID = Field(
        ...,
        description="ID of the note to be ingested."
    )

    content_version: int = Field(
        ...,
        gt=0,
        description="Positive version number of the note content."
    )



class IngestionResponse(BaseModel):
    status: Literal["completed", "skipped"] = Field(
        ...,
        description="Result of the ingestion operation."
    )

    note_id: UUID = Field(
        ...,
        description="ID of the processed note."
    )

    content_version: int = Field(
        ...,
        gt=0,
        description="Version of the processed note."
    )

    chunks_created: int = Field(
        ...,
        ge=0,
        description="Number of chunks created during ingestion."
    )

    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp when ingestion completed."
    )




class ErrorResponse(BaseModel):
    error_code: str = Field(
        ...,
        description="Stable error identifier."
    )

    message: str = Field(
        ...,
        description="Safe, user-readable error message."
    )

    request_id: str | None = Field(
        default=None,
        description="Request ID for tracing the error in backend logs."
    )

    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp when the error occurred."
    )
