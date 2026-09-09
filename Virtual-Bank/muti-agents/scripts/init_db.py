import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError, ProgrammingError
# Import the actual models to ensure we have the correct Base metadata
from agents.db import User, Agent, AgentAction
from dotenv import load_dotenv

load_dotenv()

DB_NAME = os.getenv("DB_NAME", "virtualbankagents")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")

# Connect to the default 'postgres' database to create the target DB if needed
admin_url = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/postgres"
target_url = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

def create_database_if_not_exists():
    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    with admin_engine.connect() as conn:
        # Check if DB exists
        result = conn.execute(text(f"SELECT 1 FROM pg_database WHERE datname='{DB_NAME}'"))
        exists = result.scalar() is not None
        if not exists:
            print(f"[DB] Creating database '{DB_NAME}'...")
            conn.execute(text(f'CREATE DATABASE "{DB_NAME}"'))
        else:
            print(f"[DB] Database '{DB_NAME}' already exists.")
    admin_engine.dispose()

def drop_and_recreate_tables():
    """Connects to the database, drops all known tables, and recreates them."""
    target_url = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    engine = create_engine(target_url)
    try:
        print("[DB] Dropping all existing tables...")
        # Access the metadata through one of the imported models' Base object.
        # This guarantees we have the correct metadata collection.
        User.metadata.drop_all(engine)
        print("[DB] Tables dropped successfully.")

        print("[DB] Recreating all tables from schema...")
        User.metadata.create_all(engine)
        print("[DB] Tables recreated successfully.")
    except Exception as e:
        print(f"[DB] An error occurred during table recreation: {e}")
    finally:
        engine.dispose()

def main():
    try:
        create_database_if_not_exists()
        drop_and_recreate_tables()
        print("[DB] Database initialization complete.")
    except Exception as e:
        print(f"[DB] Full initialization process failed: {e}")

if __name__ == "__main__":
    main() 