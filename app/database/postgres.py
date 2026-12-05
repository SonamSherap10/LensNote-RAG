
from psycopg_pool import AsyncConnectionPool

from app.config import get_settings


# One shared pool for the application.
_pool: AsyncConnectionPool | None = None


async def open_db_pool() -> None:
    """
    Create and open the PostgreSQL connection pool.
    """

    global _pool

    if _pool is not None:
        return

    settings = get_settings()

    _pool = AsyncConnectionPool(
        conninfo=settings.supabase_url.get_secret_value(),
        min_size=1,
        max_size=5,
        timeout=10,
        open=False,
    )

    # Open the pool and wait until its initial connections are ready.
    await _pool.open(wait=True)

    print("PostgreSQL connection pool opened")


async def close_db_pool() -> None:
    """
    Close all connections and shut down the pool.
    """

    global _pool

    if _pool is not None:
        await _pool.close()
        _pool = None

        print("PostgreSQL connection pool closed")


def get_db_pool() -> AsyncConnectionPool:
    """
    Return the existing pool.
    """

    if _pool is None:
        raise RuntimeError(
            "Database pool is not initialized. "
            "Open the pool during application startup."
        )

    return _pool
