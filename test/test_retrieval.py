import asyncio
import os
from uuid import UUID

from app.database.postgres import open_db_pool, close_db_pool, get_db_pool
from app.services.embedding import embedding_service
from app.services.retrieval import retrieve_chunks


# Use an existing Supabase Auth user.
TEST_USER_ID = UUID(os.environ["LENSNOTE_TEST_USER_ID"])



# Custom test data.
TEST_CHUNKS = [
    (
        "Machine learning allows computers to learn patterns "
        "from data without being explicitly programmed."
    ),
    (
        "Supervised learning trains models using labelled "
        "training examples."
    ),
    (
        "PostgreSQL is a relational database that supports "
        "SQL queries and transactions."
    ),
    (
        "Neural networks consist of interconnected artificial "
        "neurons that process information."
    ),
]

TEST_QUESTION = "How do computers learn patterns from data?"


async def create_test_data():
    """
    Create a temporary topic and note, then insert test chunks.

    Returns:
        topic_id, note_id
    """

    pool = get_db_pool()

    async with pool.connection() as conn:

        async with conn.transaction():

            # 1. Create a temporary topic.
            cursor = await conn.execute(
                """
                INSERT INTO public.topics (
                    user_id,
                    title
                )
                VALUES (%s, %s)
                RETURNING id
                """,
                (
                    TEST_USER_ID,
                    "Retrieval Integration Test",
                ),
            )

            topic_id = (await cursor.fetchone())[0]

            # 2. Create a temporary note.
            cursor = await conn.execute(
                """
                INSERT INTO public.notes (
                    user_id,
                    topic_id,
                    title,
                    content_markdown
                )
                VALUES (%s, %s, %s, %s)
                RETURNING id
                """,
                (
                    TEST_USER_ID,
                    topic_id,
                    "Retrieval Test Note",
                    "\n\n".join(TEST_CHUNKS),
                ),
            )

            note_id = (await cursor.fetchone())[0]

    return topic_id, note_id


async def insert_test_chunks(topic_id, note_id):
    """
    Generate embeddings and insert custom chunks into PostgreSQL.
    """

    pool = get_db_pool()

    # Generate document embeddings.
    embeddings = await embedding_service.embed_documents(
        TEST_CHUNKS
    )

    rows = []

    for index, (chunk, embedding) in enumerate(
        zip(TEST_CHUNKS, embeddings)
    ):

        vector_literal = (
            "["
            + ",".join(str(float(value)) for value in embedding)
            + "]"
        )

        rows.append(
            (
                TEST_USER_ID,
                topic_id,
                note_id,
                index,
                chunk,
                vector_literal,
            )
        )

    # Insert chunks using the shared connection pool.
    async with pool.connection() as conn:

        async with conn.transaction():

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

    print(f"Inserted {len(rows)} test chunks.")


async def cleanup_test_data(topic_id, note_id):
    """
    Delete temporary test data.

    Deleting the note cascades to its chunks.
    Deleting the topic removes the temporary topic.
    """

    pool = get_db_pool()

    async with pool.connection() as conn:

        async with conn.transaction():

            await conn.execute(
                """
                DELETE FROM public.notes
                WHERE id = %s
                  AND user_id = %s
                """,
                (note_id, TEST_USER_ID),
            )

            await conn.execute(
                """
                DELETE FROM public.topics
                WHERE id = %s
                  AND user_id = %s
                """,
                (topic_id, TEST_USER_ID),
            )

    print("Temporary test data cleaned up.")


async def test_retrieval():

    topic_id = None
    note_id = None

    print("=" * 60)
    print("Testing LensNote Retrieval Pipeline")
    print("=" * 60)

    try:

        # 1. Open PostgreSQL pool.
        await open_db_pool()

        print("\n[1] PostgreSQL connection successful.")

        # 2. Create temporary topic and note.
        topic_id, note_id = await create_test_data()

        print("\n[2] Temporary topic and note created.")

        # 3. Test retrieval when the topic has no chunks.
        empty_results = await retrieve_chunks(
            user_id=TEST_USER_ID,
            question=TEST_QUESTION,
            topic_id=topic_id,
            match_threshold=0.5,
            match_count=5,
        )

        print("\n[3] Testing empty retrieval.")

        assert empty_results == [], (
            "Expected no results before inserting chunks."
        )

        print("PASS: Empty retrieval handled correctly.")

        # 4. Generate embeddings and insert test chunks.
        await insert_test_chunks(topic_id, note_id)

        # 5. Test actual vector retrieval.
        print("\n[4] Testing vector retrieval.")

        results = await retrieve_chunks(
            user_id=TEST_USER_ID,
            question=TEST_QUESTION,
            topic_id=topic_id,
            match_threshold=0.5,
            match_count=3,
        )

        print(f"\nRetrieved {len(results)} chunks.")

        for index, result in enumerate(results, start=1):

            print(f"\nResult {index}")
            print(f"Title: {result['note_title']}")
            print(f"Similarity: {result['similarity']:.4f}")
            print(f"Content: {result['content']}")

        # 6. Verify results.
        assert len(results) > 0, (
            "No relevant chunks were retrieved."
        )

        assert len(results) <= 3, (
            "Retrieved more chunks than match_count."
        )

        for result in results:

            assert result["note_id"] == note_id

            assert result["similarity"] > 0.5

        print("\nPASS: Vector retrieval works.")

        # 7. Verify topic filtering.
        for result in results:
            assert result["note_id"] == note_id

        print("PASS: Topic-scoped retrieval works.")

        # 8. Test invalid input.
        print("\n[5] Testing input validation.")

        try:
            await retrieve_chunks(
                user_id=TEST_USER_ID,
                question="   ",
                topic_id=topic_id,
            )

            raise AssertionError(
                "Expected empty question validation to fail."
            )

        except ValueError:
            print("PASS: Empty question rejected.")

        print("\n" + "=" * 60)
        print("ALL RETRIEVAL TESTS PASSED")
        print("=" * 60)

    finally:

        # Always remove temporary test data.
        if topic_id is not None and note_id is not None:
            await cleanup_test_data(topic_id, note_id)

        await close_db_pool()


if __name__ == "__main__":
    asyncio.run(test_retrieval())
