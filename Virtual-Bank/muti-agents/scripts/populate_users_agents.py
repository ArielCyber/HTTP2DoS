import os
import sys
import json
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv

# Ensure the parent directory is in the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from agents.db import User, Agent, Base

# Predefined list of system agents
SYSTEM_AGENTS = [
    # Orchestration Agents
    {
        "name": "SchedulerAgent",
        "description": "The high-level LLM agent that determines which user should be activated for a turn based on time and other factors."
    },
    {
        "name": "ProxyAgent",
        "description": "The LLM-driven agent that decides what actions a user should take during their session based on persona and context."
    },
    # Implemented Action Agents
    {
        "name": "CheckBalanceAgent",
        "description": "An action agent that checks a user's account balance via the API."
    },
    {
        "name": "TransferFundsAgent",
        "description": "An action agent that transfers funds between user accounts via the API."
    },
    {
        "name": "PayBillAgent",
        "description": "An action agent that simulates paying a bill."
    },
    {
        "name": "UserLogoutAgent",
        "description": "An action agent that logs a user out."
    },
    # Stubbed Action Agents (to be implemented)
    {
        "name": "GetTransactionsAgent",
        "description": "STUB: Fetches a user's transaction history."
    },
    {
        "name": "GetAccountDetailsAgent",
        "description": "STUB: Fetches details for a specific bank account."
    },
    {
        "name": "CreateDepositAgent",
        "description": "STUB: Creates a deposit into a user's account."
    },
    {
        "name": "GetUserProfileAgent",
        "description": "STUB: Fetches the profile information for the logged-in user."
    },
    {
        "name": "UpdateUserProfileAgent",
        "description": "STUB: Updates the profile information for the logged-in user."
    },
    {
        "name": "GetDebitCardsAgent",
        "description": "STUB: Fetches all debit cards associated with a user's account."
    },
    {
        "name": "CreateDebitCardAgent",
        "description": "STUB: Creates a new debit card for a user."
    },
    {
        "name": "ActivateDebitCardAgent",
        "description": "STUB: Activates a user's debit card."
    },
    {
        "name": "GetNotificationsAgent",
        "description": "STUB: Fetches a user's notifications."
    }
]


def populate_data():
    """Populates the database with users from the bootstrapped accounts file and the predefined system agents."""
    load_dotenv()
    DB_NAME = os.getenv("DB_NAME", "virtualbankagents")
    DB_USER = os.getenv("DB_USER", "postgres")
    DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")
    DB_HOST = os.getenv("DB_HOST", "localhost")
    DB_PORT = os.getenv("DB_PORT", "5432")

    engine = create_engine(f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}")
    Session = sessionmaker(bind=engine)
    session = Session()

    try:
        # --- Populate Agents ---
        print("[DB] Populating system agents...")
        for agent_data in SYSTEM_AGENTS:
            existing_agent = session.query(Agent).filter_by(name=agent_data["name"]).first()
            if not existing_agent:
                new_agent = Agent(name=agent_data["name"], description=agent_data["description"])
                session.add(new_agent)
                print(f"  - Added agent: {agent_data['name']}")
        session.commit()
        print("[DB] System agents populated successfully.")

        # --- Populate Users ---
        print("\n[DB] Syncing users from bootstrapped accounts file...")
        accounts_file = os.path.join(os.path.dirname(__file__), '..', 'config', 'accounts_bootstrapped.json')
        with open(accounts_file, 'r') as f:
            users_data = json.load(f)

        for user_data in users_data:
            existing_user = session.query(User).filter_by(username=user_data['username']).first()
            if not existing_user:
                new_user = User(
                    bank_user_id=user_data.get('id'),
                    username=user_data.get('username'),
                    persona_json=user_data
                )
                session.add(new_user)
                print(f"  - Added user: {user_data['username']}")
            else:
                # Optionally, update existing user personas if they change
                existing_user.persona_json = user_data
                print(f"  - Updated user persona for: {user_data['username']}")

        session.commit()
        print("[DB] Users synced successfully.")

    except Exception as e:
        session.rollback()
        print(f"An error occurred: {e}")
    finally:
        session.close()


if __name__ == "__main__":
    populate_data() 