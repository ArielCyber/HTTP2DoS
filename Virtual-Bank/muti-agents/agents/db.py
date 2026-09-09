import os
import json
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, DateTime, JSON, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from sqlalchemy.exc import OperationalError
from dotenv import load_dotenv

load_dotenv()

DB_NAME = os.getenv("DB_NAME", "virtualbankagents")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")

DATABASE_URL = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

Base = declarative_base()

class User(Base):
    __tablename__ = 'users'

    id = Column(Integer, primary_key=True)
    bank_user_id = Column(String, unique=True, nullable=False)
    username = Column(String, unique=True, nullable=False)
    # The persona blob from the JSON file
    persona_json = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    # A user can have many actions, this defines the back-reference
    actions = relationship("AgentAction", back_populates="user")
    # A user does not "own" an agent type. This relationship was incorrect.


class Agent(Base):
    """
    Represents a type of agent in the system (e.g., ProxyAgent, CheckBalanceAgent),
    not an agent instance per user.
    """
    __tablename__ = 'agents'

    id = Column(Integer, primary_key=True)
    name = Column(String, unique=True, nullable=False)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class AgentAction(Base):
    __tablename__ = 'agent_actions'

    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, default=datetime.utcnow)

    # --- Foreign Keys ---
    # This column links this action to a specific user.
    user_id = Column(Integer, ForeignKey('users.id'), nullable=False)
    # This column links this action to a specific agent type.
    agent_id = Column(Integer, ForeignKey('agents.id'), nullable=False)

    # --- Action Details ---
    action = Column(String, nullable=False)
    parameters = Column(JSON, nullable=True)
    api_result = Column(JSON, nullable=True)
    reason = Column(Text, nullable=True)
    llm_decision = Column(JSON, nullable=True)

    # --- Relationships ---
    # Defines the reverse of the one-to-many relationship from the User model
    user = relationship("User", back_populates="actions")
    # Defines a simple relationship to get the Agent object (no back-population needed)
    agent = relationship("Agent")


engine = create_engine(DATABASE_URL, echo=False, future=True)
SessionLocal = sessionmaker(bind=engine)

# Create the tables if they don't exist
try:
    Base.metadata.create_all(engine)
except OperationalError as e:
    print(f"[DB] Could not create tables: {e}")

def log_action_to_db(action_data: dict):
    """
    Logs an agent's action to the database.
    'action_data' should contain 'agent_name', 'user_username', and other relevant info.
    """
    session = SessionLocal()
    try:
        username = action_data.get('user_username')
        user_id = action_data.get('user_id')

        if user_id:
            user = session.query(User).filter_by(bank_user_id=user_id).first()
        else:
            user = session.query(User).filter_by(username=username).first()

        if not user:
            print(f"Log Error: Could not find user '{username}' (user_id: {user_id}) in the database.")
            print(f"  Debug: action_data keys: {list(action_data.keys())}")
            print(f"  Debug: persona in params: {'persona' in action_data.get('params', {})}")
            return

        # Find the agent type record based on the name
        agent = session.query(Agent).filter_by(name=action_data.get('agent_name')).first()
        if not agent:
            # As a fallback, create the agent record if it's missing. This shouldn't happen
            # if the populate script is run, but it makes the system more resilient.
            print(f"Warning: Agent '{action_data.get('agent_name')}' not found. Creating it now.")
            agent = Agent(name=action_data.get('agent_name'), description="Auto-created on first use.")
            session.add(agent)
            session.commit()

        # Sanitize parameters by removing the large persona object before logging
        params_to_log = action_data.get('params', {}).copy()
        params_to_log.pop('persona', None)

        action = AgentAction(
            user_id=user.id,
            agent_id=agent.id,
            action=action_data.get('action'),
            parameters=params_to_log,
            api_result=action_data.get('api_result'),
            reason=action_data.get('reason'),
            llm_decision=action_data.get('llm_decision')
        )
        session.add(action)
        session.commit()
    except Exception as e:
        print(f"Database logging failed: {e}")
        session.rollback()
    finally:
        session.close() 