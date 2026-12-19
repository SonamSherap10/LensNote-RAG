
import asyncio
import os
from uuid import UUID, uuid4

from app.database.postgres import (
    open_db_pool,
    close_db_pool,
    get_db_pool,
)
from app.services.embedding import embedding_service
from app.services.retrieval import retrieve_chunks


# Use an existing Supabase Auth user.
TEST_USER_ID = UUID(os.environ["LENSNOTE_TEST_USER_ID"])

# A UUID that should not belong to a real user.
OTHER_USER_ID = UUID("00000000-0000-0000-0000-000000000001")


# Custom test data for the first note.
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

# Custom test data for the second note.
SECOND_NOTE_CHUNKS = [
    (
        "Deep learning uses multiple layers of neural networks "
        "to learn complex patterns from large datasets."
    ),
    (
        "Machine learning models improve their predictions "
        "by learning from training data."
    ),
]

TEST_QUESTION = "How do computers learn patterns from data?"


async def create_test_data():
    """
    Create one temporary topic and two notes inside it.

    Returns:
        topic_id, note_id, second_note_id
    """

    pool = get_db_pool()

    # Generate a unique topic title for every test execution.
    topic_title = f"Retrieval Integration Test {uuid4()}"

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
                    topic_title,
                ),
            )

            topic_id = (await cursor.fetchone())[0]

            # 2. Create the first note.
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
                    "Retrieval Test Note 1",
                    "\n\n".join(TEST_CHUNKS),
                ),
            )

            note_id = (await cursor.fetchone())[0]

            # 3. Create the second note under the same topic.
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
                    "Retrieval Test Note 2",
                    "\n\n".join(SECOND_NOTE_CHUNKS),
                ),
            )

            second_note_id = (await cursor.fetchone())[0]

    return topic_id, note_id, second_note_id


async def insert_test_chunks(topic_id, note_id, chunks):
    """
    Generate embeddings and insert chunks into PostgreSQL.
    """

    pool = get_db_pool()

    # Generate document embeddings.
    embeddings = await embedding_service.embed_documents(chunks)

    if len(embeddings) != len(chunks):
        raise ValueError(
            "The number of generated embeddings does not match "
            "the number of chunks."
        )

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

    print(f"Inserted {len(rows)} chunks for note {note_id}.")


async def cleanup_test_data(topic_id, note_ids):
    """
    Delete temporary test data.

    Deleting notes cascades to their chunks.
    Deleting the topic removes the temporary topic.
    """

    pool = get_db_pool()

    async with pool.connection() as conn:

        async with conn.transaction():

            for note_id in note_ids:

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
    second_note_id = None
    pool_open = False

    print("=" * 60)
    print("Testing LensNote Retrieval Pipeline")
    print("=" * 60)

    try:

        # 1. Open PostgreSQL pool.
        await open_db_pool()
        pool_open = True

        print("\n[1] PostgreSQL connection successful.")

        # 2. Create temporary topic and two notes.
        topic_id, note_id, second_note_id = await create_test_data()

        print("\n[2] Temporary topic and notes created.")

        # 3. Test retrieval when the topic has no chunks.
        empty_results = await retrieve_chunks(
            user_id=TEST_USER_ID,
            question=TEST_QUESTION,
            topic_id=topic_id,
        )

        print("\n[3] Testing empty retrieval.")

        assert empty_results == [], (
            "Expected no results before inserting chunks."
        )

        print("PASS: Empty retrieval handled correctly.")

        # 4. Insert chunks into both notes.
        await insert_test_chunks(
            topic_id,
            note_id,
            TEST_CHUNKS,
        )

        await insert_test_chunks(
            topic_id,
            second_note_id,
            SECOND_NOTE_CHUNKS,
        )

        # 5. Test vector retrieval from the first note.
        print("\n[4] Testing vector retrieval.")

        results = await retrieve_chunks(
            user_id=TEST_USER_ID,
            question=TEST_QUESTION,
            topic_id=topic_id,
            note_id=note_id,
            match_threshold=0.5,
            match_count=3,
        )

        print(f"\nRetrieved {len(results)} chunks.")

        for index, result in enumerate(results, start=1):

            print(f"\nResult {index}")
            print(f"Title: {result['note_title']}")
            print(f"Similarity: {result['similarity']:.4f}")
            print(f"Content: {result['content']}")

        assert len(results) > 0, (
            "No relevant chunks were retrieved."
        )

        assert len(results) <= 3, (
            "Retrieved more chunks than match_count."
        )

        for result in results:

            assert result["note_id"] == note_id
            assert result["similarity"] >= 0.5

        print("PASS: Vector retrieval works.")
        print("PASS: Note-specific retrieval works.")

        # 6. Test retrieval from the second note.
        print("\n[5] Testing second note filtering.")

        second_note_results = await retrieve_chunks(
            user_id=TEST_USER_ID,
            question=TEST_QUESTION,
            topic_id=topic_id,
            note_id=second_note_id,
            match_threshold=-1.0,
            match_count=10,
        )

        assert len(second_note_results) == len(SECOND_NOTE_CHUNKS)

        for result in second_note_results:
            assert result["note_id"] == second_note_id

        print("PASS: Second note returns only its own chunks.")

        # 7. Test topic-wide retrieval without note_id.
        print("\n[6] Testing topic-wide retrieval.")

        topic_results = await retrieve_chunks(
            user_id=TEST_USER_ID,
            question=TEST_QUESTION,
            topic_id=topic_id,
            note_id=None,
            match_threshold=-1.0,
            match_count=20,
        )

        retrieved_note_ids = {
            result["note_id"]
            for result in topic_results
        }

        expected_note_ids = {
            note_id,
            second_note_id,
        }

        assert retrieved_note_ids == expected_note_ids, (
            "Expected chunks from both notes in the topic."
        )

        print("PASS: Topic-wide retrieval returns both notes.")

        # 8. Test user isolation.
        print("\n[7] Testing user isolation.")

        other_user_results = await retrieve_chunks(
            user_id=OTHER_USER_ID,
            question=TEST_QUESTION,
            topic_id=topic_id,
            note_id=note_id,
            match_threshold=-1.0,
            match_count=20,
        )

        assert other_user_results == [], (
            "A different user must not retrieve another "
            "user's note chunks."
        )

        print("PASS: Cross-user retrieval blocked.")

        # 9. Test invalid input.
        print("\n[8] Testing input validation.")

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

        try:
            # Always remove temporary test data.
            if (
                pool_open
                and topic_id is not None
                and note_id is not None
                and second_note_id is not None
            ):
                await cleanup_test_data(
                    topic_id,
                    [note_id, second_note_id],
                )

        finally:
            if pool_open:
                await close_db_pool()


if __name__ == "__main__":
    asyncio.run(test_retrieval())
