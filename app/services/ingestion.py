from uuid import UUID
from typing import Any

from app.config import get_settings
from app.services.chunking import split_markdown
from app.services.embedding import EmbeddingService
settings = get_settings()

class IngestionService:
    def __init__(self, embedding_service: EmbeddingService):
        self.embedding_service = embedding_service

    async def ingest_note(
        self,
        user_id: UUID,
        topic_id: UUID,
        note_id: UUID,
        content_markdown: str,
    ) -> dict[str, Any]:

        if not content_markdown or not content_markdown.strip():
            raise ValueError("Note content cannot be empty.")

        chunks = split_markdown(content_markdown)

        if not chunks:
            raise ValueError("No chunks were generated from the note.")

      
        embeddings = await self.embedding_service.embed_documents(chunks)

       
        if len(chunks) != len(embeddings):
            raise RuntimeError(
                "The number of embeddings does not match the number of chunks."
            )

        # Combine each chunk with its corresponding embedding.
        processed_chunks = []

        for index, (chunk, embedding) in enumerate(zip(chunks, embeddings)):

            if len(embedding) != settings.embedding_dimension:
                raise RuntimeError(
                    f"Invalid embedding dimension for chunk {index}. "
                    f"Expected {settings.embedding_dimension}, "
                    f"received {len(embedding)}."
                )

            processed_chunks.append({
                "user_id": str(user_id),
                "topic_id": str(topic_id),
                "note_id": str(note_id),
                "chunk_index": index,
                "content": chunk,
                "embedding": embedding,
            })


        return {
            "success": True,
            "note_id": str(note_id),
            "topic_id": str(topic_id),
            "total_chunks": len(processed_chunks),
            "embedding_model": settings.embedding_model,
            "embedding_dimension": settings.embedding_dimension,
            "chunks": processed_chunks,
        }
