
from app.database.postgres import (
    open_db_pool,
    close_db_pool,
    get_db_pool,
)


async def test_postgres_connection():
    try:
        await open_db_pool()

        pool = get_db_pool()

        # Borrow a connection from the pool.
        async with pool.connection() as conn:

            async with conn.cursor() as cur:
                await cur.execute("""
                 SELECT id, title
                 FROM public.notes
                 LIMIT 5;
                  """)

                results = await cur.fetchall()
                print("Notes retrieved:", len(results))

                for note in results:
                   print(note)


        print("PostgreSQL connection successful!")

    except Exception as error:
        print("PostgreSQL connection failed:", error)
        raise

    finally:
        await close_db_pool()


if __name__ == "__main__":
    import asyncio

    asyncio.run(test_postgres_connection())
