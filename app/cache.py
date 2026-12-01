import hashlib
import json
import logging
import re

from redis.asyncio import Redis
from redis.exceptions import RedisError


logger = logging.getLogger(__name__)


class ResponseCache:
    """
    Asynchronous Redis response cache.

    Redis stores responses outside the FastAPI process.
    Multiple FastAPI instances can share the same cache.
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        ttl_seconds: int = 3600,
    ):
        if ttl_seconds <= 0:
            raise ValueError("TTL must be greater than zero.")

        self.ttl = ttl_seconds
        self.prefix = "lensnote"

        # Create the Redis client.
        self.redis: Redis = Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5,
            health_check_interval=30,
        )

        # Keys used for tracking cache statistics.
        self.hits_key = f"{self.prefix}:stats:hits"
        self.misses_key = f"{self.prefix}:stats:misses"

    async def connect(self) -> bool:
        """
        Check whether Redis is reachable.

        Returns:
            True if Redis is available.
            False if Redis cannot be reached.
        """

        try:
            await self.redis.ping()

            logger.info("Redis connection established.")

            return True

        except RedisError:
            logger.exception("Redis connection failed.")

            return False

    def _make_key(
        self,
        query: str,
        user_id: str,
        topic_id: str,
        note_id: str | None = None,
        model: str = "",
    ) -> str:
        """
        Generate a unique cache key.

        The key includes user, topic, note, query and model
        information to avoid unrelated cache entries sharing
        the same response.
        """

        normalized_query = re.sub(
            r"\s+",
            " ",
            query.strip(),
        ).casefold()

        cache_identity = {
            "user_id": user_id,
            "topic_id": topic_id,
            "note_id": note_id,
            "query": normalized_query,
            "model": model,
        }

        serialized_identity = json.dumps(
            cache_identity,
            sort_keys=True,
            separators=(",", ":"),
        )

        hashed_key = hashlib.sha256(
            serialized_identity.encode("utf-8")
        ).hexdigest()

        return f"{self.prefix}:response:{hashed_key}"

    async def get(
        self,
        query: str,
        user_id: str,
        topic_id: str,
        note_id: str | None = None,
        model: str = "",
    ) -> str | None:
        """
        Retrieve a cached response.

        Returns:
            Cached response if found.
            None if the response does not exist or Redis fails.
        """

        key = self._make_key(
            query=query,
            user_id=user_id,
            topic_id=topic_id,
            note_id=note_id,
            model=model,
        )

        try:
            response = await self.redis.get(key)

            if response is not None:

                await self.redis.incr(self.hits_key)

                logger.debug("Cache hit.")

                return response

            await self.redis.incr(self.misses_key)

            logger.debug("Cache miss.")

            return None

        except RedisError:
            logger.exception("Redis GET operation failed.")

            return None

    async def set(
        self,
        query: str,
        response: str,
        user_id: str,
        topic_id: str,
        note_id: str | None = None,
        model: str = "",
    ) -> bool:
        """
        Store a response in Redis with automatic expiration.

        Returns:
            True if the response was stored.
            False if Redis is unavailable.
        """

        key = self._make_key(
            query=query,
            user_id=user_id,
            topic_id=topic_id,
            note_id=note_id,
            model=model,
        )

        try:
            await self.redis.set(
                name=key,
                value=response,
                ex=self.ttl,
            )

            logger.debug("Response stored in Redis.")

            return True

        except RedisError:
            logger.exception("Redis SET operation failed.")

            return False

    async def get_stats(self) -> dict:
        """
        Retrieve cache performance statistics.

        Statistics are stored in Redis and shared
        across application instances.
        """

        try:
            hits, misses = await self.redis.mget(
                self.hits_key,
                self.misses_key,
            )

            hits = int(hits or 0)
            misses = int(misses or 0)

            total = hits + misses

            hit_rate = (
                hits / total
                if total > 0
                else 0.0
            )

            cached_entries = 0

            # SCAN iterates over matching cache keys in batches.
            async for _ in self.redis.scan_iter(
                match=f"{self.prefix}:response:*",
                count=100,
            ):
                cached_entries += 1

            return {
                "hits": hits,
                "misses": misses,
                "hit_rate": f"{hit_rate:.1%}",
                "cached_entries": cached_entries,
            }

        except (RedisError, ValueError):
            logger.exception("Unable to retrieve cache statistics.")

            return {
                "hits": 0,
                "misses": 0,
                "hit_rate": "0.0%",
                "cached_entries": 0,
                "error": "Cache statistics unavailable.",
            }

    async def clear(self) -> bool:
        """
        Delete all LensNote response cache entries.

        Statistics are preserved.
        """

        try:
            async for key in self.redis.scan_iter(
                match=f"{self.prefix}:response:*",
                count=100,
            ):
                await self.redis.delete(key)

            logger.info("Response cache cleared.")

            return True

        except RedisError:
            logger.exception("Unable to clear response cache.")

            return False

    async def close(self) -> None:
        """
        Close the Redis connection pool.
        """

        await self.redis.aclose()




