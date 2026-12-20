
import asyncio
from uuid import UUID, uuid4

from app.database.postgres import (
    open_db_pool,
    close_db_pool,
    get_db_pool,
)
from app.services.embedding import EmbeddingService
from app.services.ingestion import IngestionService


TEST_USER_ID = UUID(
    "7d505a0c-4ea1-49f1-a34a-c0c16783e5cd"
)


async def test_ingestion():

    print("=" * 60)
    print("Testing LensNote Version-Aware Ingestion Pipeline")
    print("=" * 60)

    pool_opened = False
    topic_id = uuid4()
    note_id = uuid4()

    try:
        # --------------------------------------------------
        # 1. Initialize PostgreSQL.
        # --------------------------------------------------

        await open_db_pool()
        pool_opened = True

        pool = get_db_pool()

        print("\n[PASS] PostgreSQL connection established.")

        # --------------------------------------------------
        # 2. Create temporary topic and note records.
        # --------------------------------------------------

        async with pool.connection() as conn:
            async with conn.transaction():

                await conn.execute(
                    """
                    INSERT INTO public.topics (
                        id,
                        user_id,
                        title
                    )
                    VALUES (%s, %s, %s)
                    """,
                    (
                        topic_id,
                        TEST_USER_ID,
                        f"Temporary Ingestion Test {topic_id}",
                    ),
                )

                await conn.execute(
                    """
                    INSERT INTO public.notes (
                        id,
                        user_id,
                        topic_id,
                        title,
                        content_markdown,
                        content_version,
                        ingested_version
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        note_id,
                        TEST_USER_ID,
                        topic_id,
                        "Temporary Machine Learning Note",
                        "# Machine Learning\n\nInitial test content.",
                        1,
                        0,
                    ),
                )

        print("[PASS] Temporary topic and note created.")

        # --------------------------------------------------
        # 3. Initialize ingestion service.
        # --------------------------------------------------

        embedding_service = EmbeddingService()

        ingestion = IngestionService(
            embedding_service=embedding_service
        )

        # --------------------------------------------------
        # 4. First ingestion: version 1.
        # --------------------------------------------------

        content = """
# Machine Learning

Machine learning is a subset of artificial intelligence.

## Supervised Learning

Supervised learning uses labelled training data
to train machine learning models.

## Unsupervised Learning

Unsupervised learning discovers patterns
in data without labelled examples.
"""

        async with pool.connection() as conn:
            await conn.execute(
                """
                UPDATE public.notes
                SET content_markdown = %s,
                    content_version = 1
                WHERE id = %s
                  AND user_id = %s
                """,
                (
                    content,
                    note_id,
                    TEST_USER_ID,
                ),
            )

        print("\nTEST 1: Initial ingestion (version 1)")

        first_result = await ingestion.ingest_note(
            user_id=TEST_USER_ID,
            note_id=note_id,
            content_version=1,
        )

        assert first_result["status"] == "completed"
        assert first_result["chunks_created"] > 0

        print("[PASS] Initial ingestion completed.")
        print("Chunks created:", first_result["chunks_created"])

        # --------------------------------------------------
        # 5. Verify actual database records.
        # --------------------------------------------------

        async with pool.connection() as conn:

            cursor = await conn.execute(
                """
                SELECT
                    id,
                    chunk_index,
                    content,
                    vector_dims(embedding)
                FROM public.note_chunks
                WHERE user_id = %s
                  AND topic_id = %s
                  AND note_id = %s
                ORDER BY chunk_index
                """,
                (
                    TEST_USER_ID,
                    topic_id,
                    note_id,
                ),
            )

            stored_chunks = await cursor.fetchall()

            version_cursor = await conn.execute(
                """
                SELECT content_version, ingested_version
                FROM public.notes
                WHERE id = %s
                  AND user_id = %s
                """,
                (note_id, TEST_USER_ID),
            )

            stored_versions = await version_cursor.fetchone()

        assert len(stored_chunks) == first_result["chunks_created"]
        assert stored_chunks
        assert all(chunk[3] == 768 for chunk in stored_chunks)
        assert stored_versions == (1, 1)

        print("[PASS] Database persistence verified.")
        print("Stored chunks:", len(stored_chunks))
        print("Vector dimensions:", stored_chunks[0][3])
        print("[PASS] Ingested version is 1.")

        # --------------------------------------------------
        # 6. Test duplicate ingestion: version 1.
        # --------------------------------------------------

        print("\nTEST 2: Duplicate ingestion (version 1)")

        duplicate_result = await ingestion.ingest_note(
            user_id=TEST_USER_ID,
            note_id=note_id,
            content_version=1,
        )

        assert duplicate_result["status"] == "skipped"
        assert duplicate_result["chunks_created"] == 0

        print("[PASS] Duplicate ingestion skipped.")

        # --------------------------------------------------
        # 7. Update note content to version 2.
        # --------------------------------------------------

        updated_content = """
# Deep Learning

Deep learning uses neural networks
with multiple layers to learn representations.

## Neural Networks

Neural networks consist of interconnected
artificial neurons that process information.
"""

        async with pool.connection() as conn:
            await conn.execute(
                """
                UPDATE public.notes
                SET content_markdown = %s,
                    content_version = content_version + 1,
                    updated_at = NOW()
                WHERE id = %s
                  AND user_id = %s
                """,
                (
                    updated_content,
                    note_id,
                    TEST_USER_ID,
                ),
            )

        print("\n[PASS] Note updated to version 2.")

        # --------------------------------------------------
        # 8. Ingest updated content.
        # --------------------------------------------------

        print("\nTEST 3: Updated note ingestion (version 2)")

        second_result = await ingestion.ingest_note(
            user_id=TEST_USER_ID,
            note_id=note_id,
            content_version=2,
        )

        assert second_result["status"] == "completed"
        assert second_result["chunks_created"] > 0

        print("[PASS] Updated note ingestion completed.")
        print("Updated chunks:", second_result["chunks_created"])

        # --------------------------------------------------
        # 9. Verify old chunks were replaced.
        # --------------------------------------------------

        async with pool.connection() as conn:

            cursor = await conn.execute(
                """
                SELECT
                    chunk_index,
                    content,
                    vector_dims(embedding)
                FROM public.note_chunks
                WHERE user_id = %s
                  AND topic_id = %s
                  AND note_id = %s
                ORDER BY chunk_index
                """,
                (
                    TEST_USER_ID,
                    topic_id,
                    note_id,
                ),
            )

            updated_chunks = await cursor.fetchall()

            version_cursor = await conn.execute(
                """
                SELECT content_version, ingested_version
                FROM public.notes
                WHERE id = %s
                  AND user_id = %s
                """,
                (note_id, TEST_USER_ID),
            )

            updated_versions = await version_cursor.fetchone()

        assert len(updated_chunks) == second_result["chunks_created"]
        assert updated_chunks

        assert all(
            chunk[2] == 768
            for chunk in updated_chunks
        )

        assert all(
            chunk[1] in updated_content
            for chunk in updated_chunks
        )

        assert updated_versions == (2, 2)

        print("[PASS] Previous chunks were replaced.")
        print("[PASS] All updated chunks have 768 dimensions.")
        print("[PASS] Ingested version is 2.")

        # --------------------------------------------------
        # 10. Test stale ingestion request.
        # --------------------------------------------------

        print("\nTEST 4: Stale ingestion request (version 1)")

        stale_result = await ingestion.ingest_note(
            user_id=TEST_USER_ID,
            note_id=note_id,
            content_version=1,
        )

        assert stale_result["status"] == "skipped"
        assert stale_result["chunks_created"] == 0

        print("[PASS] Stale ingestion request skipped.")

        # --------------------------------------------------
        # 11. Test future version rejection.
        # --------------------------------------------------

        print("\nTEST 5: Future ingestion request (version 3)")

        try:
            await ingestion.ingest_note(
                user_id=TEST_USER_ID,
                note_id=note_id,
                content_version=3,
            )

            raise AssertionError(
                "Future content version should have been rejected."
            )

        except ValueError as exc:
            assert "newer" in str(exc).lower()
            print("[PASS] Future content version rejected.")

        # --------------------------------------------------
        # 12. Final result.
        # --------------------------------------------------

        print("\n" + "=" * 60)
        print("ALL INGESTION TESTS PASSED")
        print("=" * 60)

    finally:

        # --------------------------------------------------
        # 13. Remove temporary records.
        # --------------------------------------------------

        if pool_opened:
            try:
                pool = get_db_pool()

                async with pool.connection() as conn:
                    async with conn.transaction():

                        await conn.execute(
                            """
                            DELETE FROM public.note_chunks
                            WHERE user_id = %s
                              AND topic_id = %s
                              AND note_id = %s
                            """,
                            (
                                TEST_USER_ID,
                                topic_id,
                                note_id,
                            ),
                        )

                        await conn.execute(
                            """
                            DELETE FROM public.notes
                            WHERE id = %s
                              AND user_id = %s
                            """,
                            (
                                note_id,
                                TEST_USER_ID,
                            ),
                        )

                        await conn.execute(
                            """
                            DELETE FROM public.topics
                            WHERE id = %s
                              AND user_id = %s
                            """,
                            (
                                topic_id,
                                TEST_USER_ID,
                            ),
                        )

                print("\n[PASS] Temporary test records cleaned up.")

            finally:
                await close_db_pool()


if __name__ == "__main__":
    asyncio.run(test_ingestion())
