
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

    pool = AsyncConnectionPool(
        conninfo=settings.supabase_url.get_secret_value(),
        min_size=1,
        max_size=5,
        timeout=10,
        open=False,
    )

    try:
        # Wait until the initial connections are ready.
        await pool.open(wait=True)

    except Exception:
        # Clean up a pool whose initialization failed.
        await pool.close()
        raise

    # Only publish the pool after successful initialization.
    _pool = pool

    print("PostgreSQL connection pool opened")


async def close_db_pool() -> None:
    """
    Close all connections and shut down the pool.
    """

    global _pool

    if _pool is None:
        return

    pool = _pool

    # Reset the global reference so repeated calls are harmless.
    _pool = None

    await pool.close()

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
