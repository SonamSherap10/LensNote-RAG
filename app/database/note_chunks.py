
from uuid import UUID

from app.database.postgres import get_db_pool


async def get_note_for_ingestion(
    user_id: UUID,
    note_id: UUID,
) -> dict | None:

    pool = get_db_pool()

    async with pool.connection() as conn:
        cursor = await conn.execute(
            """
            SELECT
                id,
                user_id,
                title,
                content_markdown
            FROM public.notes
            WHERE id = %s
              AND user_id = %s
            """,
            (note_id, user_id),
        )

        row = await cursor.fetchone()

    if row is None:
        return None

    return {
        "id": row[0],
        "user_id": row[1],
        "title": row[2],
        "content_markdown": row[3],
    }


async def replace_note_chunks(
    user_id: UUID,
    note_id: UUID,
    topic_id: UUID,
    chunks: list[str],
    embeddings: list[list[float]],
) -> int:

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunk count and embedding count do not match."
        )

    pool = get_db_pool()

    rows = []

    for index, (chunk, embedding) in enumerate(
        zip(chunks, embeddings)
    ):
        vector_literal = (
            "["
            + ",".join(str(float(value)) for value in embedding)
            + "]"
        )

        rows.append(
            (
                user_id,
                topic_id,
                note_id,
                index,
                chunk,
                vector_literal,
            )
        )

    async with pool.connection() as conn:
        async with conn.transaction():

            await conn.execute(
                """
                DELETE FROM public.note_chunks
                WHERE note_id = %s
                  AND user_id = %s
                """,
                (note_id, user_id),
            )

            if rows:
                async with conn.cursor() as cursor:
                    await cursor.executemany(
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
                            %s,
                            %s,
                            %s,
                            %s,
                            %s,
                            %s::extensions.vector
                        )
                        """,
                        rows,
                    )

    return len(rows)
