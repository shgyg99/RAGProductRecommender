import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    API_MODEL = os.getenv("API_MODEL")
    API_URL = os.getenv("API_URL")
    API_KEY = os.getenv("API_KEY")
    EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-large")
    EMBED_DIM = int(os.getenv("EMBED_DIM", 3072))
    ASTRA_DB_API_ENDPOINT = os.getenv("ASTRA_DB_API_ENDPOINT")
    ASTRA_DB_APPLICATION_TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN", "")
    ASTRA_DB_KEYSPACE = os.getenv("ASTRA_DB_KEYSPACE", "default_keyspace")
