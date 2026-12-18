
from uuid import UUID

from app.database.postgres import get_db_pool
from app.services.embedding import embedding_service


async def retrieve_chunks(
    user_id: UUID,
    question: str,
    topic_id: UUID | None = None,
    note_id: UUID | None = None,
    match_threshold: float = 0.5,
    match_count: int = 5,
) -> list[dict]:

    # 1. Validate input.
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not -1.0 <= match_threshold <= 1.0:
        raise ValueError(
            "Match threshold must be between -1 and 1."
        )

    if match_count < 1:
        raise ValueError(
            "Match count must be greater than zero."
        )

    # 2. Convert the question into an embedding.
    query_embedding = await embedding_service.embed_query(
        question
    )

    # 3. Convert the embedding into PostgreSQL vector format.
    vector_literal = (
        "["
        + ",".join(str(float(value)) for value in query_embedding)
        + "]"
    )

    # 4. Get the existing database connection pool.
    pool = get_db_pool()

    # 5. Execute the PostgreSQL vector search function.
    async with pool.connection() as conn:

        cursor = await conn.execute(
            """
            SELECT
                id,
                note_id,
                note_title,
                content,
                similarity
            FROM public.match_note_chunks(
                %s::extensions.vector,
                %s,
                %s,
                %s,
                %s,
                %s
            )
            """,
            (
                vector_literal,
                match_threshold,
                match_count,
                user_id,
                topic_id,
                note_id,
            ),
        )

        rows = await cursor.fetchall()

    # 6. Convert database rows into dictionaries.
    results = []

    for row in rows:
        results.append(
            {
                "id": row[0],
                "note_id": row[1],
                "note_title": row[2],
                "content": row[3],
                "similarity": float(row[4]),
            }
        )

    return results
