
from math import isfinite

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import get_settings


class EmbeddingService:
    def __init__(self):
        settings = get_settings()

        self.dimension = settings.embedding_dimension

        # Used when embedding note chunks during ingestion.
        self.document_model = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            output_dimensionality=self.dimension,
            task_type="RETRIEVAL_DOCUMENT",
        )

        # Used when embedding a user's question during retrieval.
        self.query_model = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            output_dimensionality=self.dimension,
            task_type="RETRIEVAL_QUERY",
        )

    def _validate_vector(self, vector: list[float]) -> list[float]:
        """Validate a generated embedding."""

        if len(vector) != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} dimensions, "
                f"received {len(vector)}."
            )

        if not all(isfinite(value) for value in vector):
            raise ValueError(
                "Embedding contains invalid numeric values."
            )

        return vector

    async def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        if not texts:
            return []

        vectors = await self.document_model.aembed_documents(
            texts,
            batch_size=100,
        )

        if len(vectors) != len(texts):
            raise ValueError(
                "Embedding count does not match text count."
            )

        return [
            self._validate_vector(vector)
            for vector in vectors
        ]

    async def embed_query(
        self,
        question: str,
    ) -> list[float]:

        if not question or not question.strip():
            raise ValueError(
                "Question cannot be empty."
            )

        vector = await self.query_model.aembed_query(
            question.strip()
        )

        return self._validate_vector(vector)



embedding_service = EmbeddingService()
