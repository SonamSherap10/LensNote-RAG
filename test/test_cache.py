import asyncio
from app.cache import ResponseCache


async def main():

    cache = ResponseCache(
        redis_url="redis://localhost:6379/0",
        ttl_seconds=3,
    )

    # TEST 1: Redis connection
    connected = await cache.connect()

    print("\nTEST 1: Redis connection")
    print("Connected:", connected)

    if not connected:
        await cache.close()
        return

    question = "What is machine learning?"

    user_id = "user-123"
    topic_id = "topic-456"

    # TEST 2: First lookup should be a miss.
    print("\nTEST 2: First lookup")

    first = await cache.get(
        query=question,
        user_id=user_id,
        topic_id=topic_id,
        model="gemini-model",
    )

    print("Result:", first)
    assert first is None

    # TEST 3: Store a response.
    print("\nTEST 3: Store response")

    stored = await cache.set(
        query=question,
        response="Machine learning is a field of AI.",
        user_id=user_id,
        topic_id=topic_id,
        model="gemini-model",
    )

    print("Stored:", stored)
    assert stored is True

    # TEST 4: Second lookup should be a hit.
    print("\nTEST 4: Second lookup")

    second = await cache.get(
        query=question,
        user_id=user_id,
        topic_id=topic_id,
        model="gemini-model",
    )

    print("Result:", second)

    assert second == "Machine learning is a field of AI."

    # TEST 5: Different users must not share cached responses.
    print("\nTEST 5: User isolation")

    other_user = await cache.get(
        query=question,
        user_id="user-999",
        topic_id=topic_id,
        model="gemini-model",
    )

    print("Other user result:", other_user)

    assert other_user is None

    # TEST 6: Statistics.
    print("\nTEST 6: Cache statistics")

    stats = await cache.get_stats()

    print(stats)

    assert stats["hits"] >= 1
    assert stats["misses"] >= 2

    # TEST 7: TTL expiration.
    print("\nTEST 7: TTL expiration")

    print("Waiting 4 seconds for the 3-second TTL...")

    await asyncio.sleep(4)

    expired = await cache.get(
        query=question,
        user_id=user_id,
        topic_id=topic_id,
        model="gemini-model",
    )

    print("After expiration:", expired)

    assert expired is None

    print("\nAll cache tests passed!")

    await cache.close()


if __name__ == "__main__":
    asyncio.run(main())
