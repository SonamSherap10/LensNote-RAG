
import asyncio
from uuid import uuid4
from app.services.embedding import EmbeddingService
from app.services.ingestion import IngestionService

async def test_ingestion():

    print("=" * 60)
    print("Testing LensNote Ingestion Pipeline")
    print("=" * 60)


    # 2. Initialize ingestion service.
    embedding_service = EmbeddingService()
    ingestion = IngestionService(embedding_service=embedding_service)

    # 3. Generate sample IDs.
    user_id = uuid4()
    topic_id = uuid4()
    note_id = uuid4()

    # 4. Sample Markdown note.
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

    # 5. Execute ingestion.
    result = await ingestion.ingest_note(
        user_id=user_id,
        topic_id=topic_id,
        note_id=note_id,
        content_markdown=content,
    )

    # 6. Inspect results.
    print("\nIngestion successful:", result["success"])
    print("Total chunks:", result["total_chunks"])
    print("Embedding model:", result["embedding_model"])
    print("Embedding dimension:", result["embedding_dimension"])

    print("\nGenerated chunks:")

    for chunk in result["chunks"]:
        print("-" * 50)
        print("Chunk index:", chunk["chunk_index"])
        print("Content:", chunk["content"])
        print("Embedding dimensions:", len(chunk["embedding"]))
        print("Note ID:", chunk["note_id"])

    print("\nAll ingestion tests completed!")


if __name__ == "__main__":
    asyncio.run(test_ingestion())
