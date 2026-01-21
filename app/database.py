import os
import time
from sqlmodel import SQLModel, create_engine, Session
from sqlalchemy.exc import OperationalError

_engine = None

def get_database_url() -> str:
    db_url = os.getenv("DATABASE_URL")
    if db_url:
        return db_url

    host = os.getenv("POSTGRES_HOST", "postgres")
    port = os.getenv("POSTGRES_PORT", "5432")
    user = os.getenv("POSTGRES_USER", "postgres")
    password = os.getenv("POSTGRES_PASSWORD", "postgres")
    db = os.getenv("POSTGRES_DB", "churn_db")
    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"


def get_engine():
    global _engine
    if _engine is None:
        _engine = create_engine(
            get_database_url(),
            echo=False,
            pool_pre_ping=True
        )
    return _engine


def create_db_and_tables(retries: int = 10, wait_seconds: int = 3):
    engine = get_engine()

    for attempt in range(1, retries + 1):
        try:
            SQLModel.metadata.create_all(engine)
            print("✅ Database connected and tables created")
            return
        except OperationalError as e:
            print(f"⏳ DB not ready (attempt {attempt}/{retries}) – waiting {wait_seconds}s")
            time.sleep(wait_seconds)

    raise RuntimeError("❌ Could not connect to database after multiple retries")


def get_session():
    engine = get_engine()
    return Session(engine)
