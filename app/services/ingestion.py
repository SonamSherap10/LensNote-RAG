
from typing import Any
from uuid import UUID

from app.config import get_settings
from app.database.postgres import get_db_pool
from app.services.chunking import split_markdown
from app.services.embedding import EmbeddingService


# =========================================================
# INGESTION EXCEPTIONS
# =========================================================

class IngestionValidationError(ValueError):
    """Raised when the ingestion request or note content is invalid."""


class NoteNotFoundError(IngestionValidationError):
    """Raised when a note does not exist or is not owned by the user."""


class EmbeddingGenerationError(RuntimeError):
    """Raised when document embedding generation fails."""


# =========================================================
# INGESTION SERVICE
# =========================================================

class IngestionService:

    def __init__(self, embedding_service: EmbeddingService):
        self.embedding_service = embedding_service
        self.settings = get_settings()

    async def ingest_note(
        self,
        user_id: UUID,
        note_id: UUID,
        content_version: int,
    ) -> dict[str, Any]:

        if content_version <= 0:
            raise IngestionValidationError(
                "Content version must be positive."
            )

        pool = get_db_pool()

        # --------------------------------------------------
        # 1. Retrieve the note and verify ownership.
        # --------------------------------------------------

        async with pool.connection() as conn:
            result = await conn.execute(
                """
                SELECT
                    n.topic_id,
                    n.content_markdown,
                    n.content_version,
                    n.ingested_version
                FROM public.notes AS n
                JOIN public.topics AS t
                    ON t.id = n.topic_id
                WHERE n.id = %s
                  AND n.user_id = %s
                  AND t.user_id = %s
                """,
                (note_id, user_id, user_id),
            )

            note = await result.fetchone()

        if note is None:
            raise NoteNotFoundError(
                "Note not found or does not belong to this user."
            )

        topic_id = note[0]
        content_markdown = note[1]
        current_version = note[2]
        ingested_version = note[3]

        # --------------------------------------------------
        # 2. Check whether ingestion is necessary.
        # --------------------------------------------------

        if current_version < content_version:
            raise IngestionValidationError(
                "Requested content version is newer than "
                "the version stored in the database."
            )

        if current_version > content_version:
            return self._skipped_result(
                note_id,
                content_version,
            )

        if ingested_version >= content_version:
            return self._skipped_result(
                note_id,
                content_version,
            )

        # --------------------------------------------------
        # 3. Validate and split Markdown content.
        # --------------------------------------------------

        if not content_markdown or not content_markdown.strip():
            raise IngestionValidationError(
                "Note content cannot be empty."
            )

        chunks = split_markdown(content_markdown)

        if not chunks:
            raise IngestionValidationError(
                "No chunks were generated from the note."
            )

        # --------------------------------------------------
        # 4. Generate document embeddings.
        # --------------------------------------------------

        try:
            embeddings = (
                await self.embedding_service.embed_documents(chunks)
            )

            if len(chunks) != len(embeddings):
                raise ValueError(
                    "The number of embeddings does not match "
                    "the number of chunks."
                )

            for index, embedding in enumerate(embeddings):
                if len(embedding) != self.settings.embedding_dimension:
                    raise ValueError(
                        f"Invalid embedding dimension for chunk {index}. "
                        f"Expected {self.settings.embedding_dimension}, "
                        f"received {len(embedding)}."
                    )

        except Exception as exc:
            raise EmbeddingGenerationError(
                "Failed to generate valid document embeddings."
            ) from exc

        # --------------------------------------------------
        # 5. Prepare chunks for PostgreSQL.
        # --------------------------------------------------

        processed_chunks = []

        for index, (chunk, embedding) in enumerate(
            zip(chunks, embeddings)
        ):
            vector_value = "[" + ",".join(
                repr(float(value)) for value in embedding
            ) + "]"

            processed_chunks.append({
                "user_id": user_id,
                "topic_id": topic_id,
                "note_id": note_id,
                "chunk_index": index,
                "content": chunk,
                "embedding": vector_value,
            })

        # --------------------------------------------------
        # 6. Lock the note and recheck its state.
        # --------------------------------------------------

        async with pool.connection() as conn:
            async with conn.transaction():

                result = await conn.execute(
                    """
                    SELECT
                        n.topic_id,
                        n.content_version,
                        n.ingested_version
                    FROM public.notes AS n
                    JOIN public.topics AS t
                        ON t.id = n.topic_id
                    WHERE n.id = %s
                      AND n.user_id = %s
                      AND t.user_id = %s
                    FOR UPDATE OF n
                    """,
                    (note_id, user_id, user_id),
                )

                locked_note = await result.fetchone()

                if locked_note is None:
                    raise NoteNotFoundError(
                        "Note not found or does not belong to this user."
                    )

                latest_topic_id = locked_note[0]
                latest_version = locked_note[1]
                latest_ingested_version = locked_note[2]

                # The note may have changed while embeddings
                # were being generated.
                if latest_version > content_version:
                    return self._skipped_result(
                        note_id,
                        content_version,
                    )

                if latest_version < content_version:
                    raise IngestionValidationError(
                        "Requested content version is newer than "
                        "the version stored in the database."
                    )

                # Another request may already have ingested
                # this version while we generated embeddings.
                if latest_ingested_version >= content_version:
                    return self._skipped_result(
                        note_id,
                        content_version,
                    )

                # Use the latest topic ID rather than the one
                # retrieved before embedding generation.
                for chunk_data in processed_chunks:
                    chunk_data["topic_id"] = latest_topic_id

                # --------------------------------------------------
                # 7. Replace previous chunks transactionally.
                # --------------------------------------------------

                # Delete by user and note, not the old topic ID.
                # This also removes chunks if the note's topic changed.
                await conn.execute(
                    """
                    DELETE FROM public.note_chunks
                    WHERE user_id = %s
                      AND note_id = %s
                    """,
                    (user_id, note_id),
                )

                async with conn.cursor() as cur:
                    await cur.executemany(
                        """
                        INSERT INTO public.note_chunks (
                            user_id,
                            topic_id,
                            note_id,
                            chunk_index,
                            content,
                            embedding
                        )
                        VALUES (
                            %(user_id)s,
                            %(topic_id)s,
                            %(note_id)s,
                            %(chunk_index)s,
                            %(content)s,
                            %(embedding)s::extensions.vector
                        )
                        """,
                        processed_chunks,
                    )

                # --------------------------------------------------
                # 8. Mark this version as successfully ingested.
                # --------------------------------------------------

                await conn.execute(
                    """
                    UPDATE public.notes
                    SET ingested_version = %s
                    WHERE id = %s
                      AND user_id = %s
                    """,
                    (content_version, note_id, user_id),
                )

        # --------------------------------------------------
        # 9. Return the ingestion result.
        # --------------------------------------------------

        return {
            "status": "completed",
            "note_id": note_id,
            "content_version": content_version,
            "chunks_created": len(processed_chunks),
        }

    @staticmethod
    def _skipped_result(
        note_id: UUID,
        content_version: int,
    ) -> dict[str, Any]:

        return {
            "status": "skipped",
            "note_id": note_id,
            "content_version": content_version,
            "chunks_created": 0,
        }
