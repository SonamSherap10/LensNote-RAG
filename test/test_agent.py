
import asyncio
from uuid import UUID

from app.agent import ProductionAgent

from app.database.postgres import (
    open_db_pool,
    close_db_pool,
)

from test.test_retrieval import (
    TEST_USER_ID,
    TEST_CHUNKS,
    create_test_data,
    insert_test_chunks,
    cleanup_test_data,
)


# Ask something directly answerable from the test notes.
TEST_QUESTION = (
    "How does supervised learning train machine learning models?"
)


async def test_agent():

    topic_id = None
    note_id = None
    second_note_id = None
    pool_open = False

    print("=" * 65)
    print("Testing LensNote Complete RAG Agent")
    print("=" * 65)

    try:

        # 1. Open database connection.
        await open_db_pool()
        pool_open = True

        print("\n[1] Database connection established.")

        # 2. Create temporary test data.
        topic_id, note_id, second_note_id = await create_test_data()

        print("[2] Temporary topic and notes created.")

        # 3. Generate embeddings and insert chunks into the first note.
        await insert_test_chunks(
            topic_id,
            note_id,
            TEST_CHUNKS,
        )

        print("[3] Test chunks inserted successfully.")

        # 4. Initialize agent.
        agent = ProductionAgent()

        print("[4] Production agent initialized.")

        # 5. Execute complete RAG workflow.
        print("\n[5] Running RAG agent...")
        print(f"Question: {TEST_QUESTION}")

        result = await agent.invoke(
            question=TEST_QUESTION,
            user_id=TEST_USER_ID,
            topic_id=topic_id,
            note_id=note_id,
        )

        # 6. Display response.
        print("\n" + "=" * 65)
        print("AGENT RESPONSE")
        print("=" * 65)

        print("\nAnswer:")
        print(result["response"])

        print("\nModel used:")
        print(result["model_used"])

        print("\nError:")
        print(result["error"])

        print("\nError stage:")
        print(result["error_stage"])

        # 7. Display retrieved sources.
        print("\n" + "=" * 65)
        print("RETRIEVED SOURCES")
        print("=" * 65)

        sources = result["sources"]

        if sources:

            for index, source in enumerate(sources, start=1):

                print(f"\nSource {index}")
                print(f"Note title: {source['note_title']}")
                print(f"Note ID: {source['note_id']}")
                print(f"Chunk ID: {source['chunk_id']}")
                print(
                    f"Similarity: {source['similarity']:.4f}"
                )

        else:
            print("No sources retrieved.")

        # 8. Verify the complete workflow.
        assert result["error"] is None, (
            f"Agent returned an error: {result['error']}"
        )

        assert result["response"].strip(), (
            "Agent returned an empty response."
        )

        assert len(sources) > 0, (
            "Agent did not retrieve any sources."
        )

        assert all(
            UUID(str(source["note_id"])) == note_id
            for source in sources
        ), "Agent retrieved a source outside the test note."

        print("\n" + "=" * 65)
        print("ALL RAG AGENT TESTS PASSED")
        print("=" * 65)

    finally:

        try:
            # 9. Clean up temporary data.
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

            # 10. Close database pool.
            if pool_open:
                await close_db_pool()


if __name__ == "__main__":
    asyncio.run(test_agent())
