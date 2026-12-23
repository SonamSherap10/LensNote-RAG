
import asyncio

from app.auth.dependencies import get_jwks_client


async def main():
    print("Testing Supabase JWKS connection...")

    client = get_jwks_client()

    try:
        # Fetch the public signing keys.
        jwks = await asyncio.to_thread(client.get_jwk_set)

        print("\nJWKS connection successful!")
        print(f"Number of signing keys: {len(jwks.keys)}")

        for key in jwks.keys:
            print(f"\nKey ID: {key.key_id}")
            print(f"Algorithm: {key.algorithm_name}")
            print(f"Key type: {key.key_type}")

    except Exception as exc:
        print(f"\nJWKS connection failed: {exc}")
        raise


if __name__ == "__main__":
    asyncio.run(main())
