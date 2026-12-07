
from math import isfinite

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import get_settings


class EmbeddingService:
    def __init__(self):
        settings = get_settings()

        self.dimension = settings.embedding_dimension

        self.model = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            output_dimensionality=self.dimension,
            task_type="RETRIEVAL_DOCUMENT",
        )

    async def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        if not texts:
            return []

        vectors = await self.model.aembed_documents(
            texts,
            batch_size=100,
        )

        if len(vectors) != len(texts):
            raise ValueError(
                "Embedding count does not match chunk count."
            )

        for vector in vectors:

            if len(vector) != self.dimension:
                raise ValueError(
                    f"Expected {self.dimension} dimensions, "
                    f"received {len(vector)}."
                )

            if not all(isfinite(value) for value in vector):
                raise ValueError(
                    "Embedding contains invalid numeric values."
                )

        return vectors


embedding_service = EmbeddingService()
