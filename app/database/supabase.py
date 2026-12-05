
from supabase import Client, create_client
from pydantic import SecretStr

from app.config import settings


def get_supabase_key() -> str:
    key = settings.supabase_service_role_key.get_secret_value()

    if isinstance(key, SecretStr):
        return key.get_secret_value()

    return key


# Reusable Supabase client
supabase: Client = create_client(
    settings.supabase_url,
    get_supabase_key()
)
