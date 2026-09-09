import json
import asyncio
from datetime import datetime
from graph.bank_state_graph import build_graph
from agents.scheduler_agent import SchedulerAgent
import os
import json
from dotenv import load_dotenv
from utils.logging_utils import SimulationLogger
from utils.http_utils import HTTP2Client

load_dotenv()

BASE_URL = os.getenv("VIRTUAL_BANK_API_URL", "https://api-localhost:444")

async def obtain_jwt(username: str, password: str) -> str | None:
    """Login once to fetch a JWT for the given credentials using pycurl for HTTP/2. Returns token or None."""
    try:
        status_code, response_data = HTTP2Client.make_request(
            'POST', 
            '/auth/login/', 
            {"username": username, "password": password},
            username=username
        )
        
        if status_code == 200:
            return response_data.get("access")
        else:
            print(f"Login failed for {username}: {status_code}")
            return None
            
    except Exception as e:
        print(f"Error obtaining JWT for {username}: {e}")
    return None

# --- Simulation Configuration ---
TICK_INTERVAL_SECONDS = 0 # Run the scheduler every 5 seconds

def load_all_personas():
    """Loads all user personas and initializes their state."""
    with open("config/accounts_bootstrapped.json") as f:
        personas = json.load(f)
    # The user_states will now be the single source of truth for dynamic persona data
    return {
        p["username"]: {
            "persona": p,
            "transaction_history": [],
            # Persisted fields across ticks
            "jwt": None,
            "last_ids": {},
            "session_history": [],  # Track session history across turns
        }
        for p in personas
    }

def create_user_summary(user_states):
    """Creates a simplified summary of all users for the proxy agent's context."""
    summary = []
    for username, state in user_states.items():
        persona = state.get("persona", {})
        summary.append({
            "username": username,
            "name": persona.get("name"),
            "accounts": [{"account_id": acc.get("account_id")} for acc in persona.get("accounts", [])],
            "family_member": persona.get("family_member")
        })
    return summary

async def run_simulation_turn(graph, username, user_states, date_str, all_users_summary, recursion_limit=100):
    """Invokes the graph for a single user's session and persists state fields (e.g. JWT)."""
    usr_state = user_states[username]
    
    # Log the start of this user's session
    persona = usr_state["persona"] 
    persona_summary = f"{persona.get('narrative', 'No narrative')}..." if persona.get('narrative') else ""
    SimulationLogger.user_session_start(username, persona_summary)
    
    # Ensure we have a JWT before entering the graph to avoid repeated login loops
    if usr_state.get("jwt") is None:
        SimulationLogger.auth_flow(username, "Obtaining JWT token", "Pre-session login")
        token = await obtain_jwt(persona["username"], persona["password"])
        if token:
            usr_state["jwt"] = token
            SimulationLogger.auth_flow(username, "JWT obtained", "")
        else:
            SimulationLogger.auth_flow(username, "JWT failed", "")

    # Build the initial state, re-using any cached fields from previous ticks
    # Preserve recent session history from previous sessions (last 10 actions for context)
    previous_session_history = usr_state.get("session_history", [])
    recent_history = previous_session_history[-10:] if len(previous_session_history) > 10 else previous_session_history
    
    initial_state = {
        "persona": usr_state["persona"],
        "current_date": date_str,
        "transaction_history": usr_state.get("transaction_history", []),
        "session_history": [],  # Start fresh for this session
        "recent_session_history": recent_history,  # Provide context from previous sessions
        "all_users_summary": all_users_summary,
        "all_user_states": user_states,
        # Persisted fields for router chronology
        "jwt": usr_state.get("jwt"),
        "last_ids": usr_state.get("last_ids", {}),
    }
    # The graph will now loop internally until the 'end_session' action is chosen
    config = {"recursion_limit": recursion_limit}
    try:
        final_state = await graph.ainvoke(initial_state, config)
        # --- Persist selected fields back to the master user_states dict ---
        usr_state["jwt"] = final_state.get("jwt")
        usr_state["last_ids"] = final_state.get("last_ids", usr_state.get("last_ids", {}))
        usr_state["transaction_history"] = final_state.get("transaction_history", usr_state.get("transaction_history", []))
        
        # Persist session history (append new session to previous ones, keep last 20 for context)
        new_session_history = final_state.get("session_history", [])
        combined_history = (usr_state.get("session_history", []) + new_session_history)[-20:]
        usr_state["session_history"] = combined_history
        
        # Log the end of the session
        action_count = len(new_session_history)
        SimulationLogger.session_end(username, action_count)
        
        return final_state
    except Exception as e:
        SimulationLogger.error("Simulation turn execution", str(e), username)
        return initial_state

async def main():
    """
    The main orchestrator for a real-time, continuous multi-agent simulation.
    It runs in an infinite loop, invoking the scheduler at each tick.
    """
    print("--- Starting Real-Time Banking Simulation with Dynamic Balances ---")
    
    graph = build_graph()
    HUMANITY_SCORE = int(os.getenv("HUMANITY_SCORE", "5"))
    print(f"HUMANITY_SCORE: {HUMANITY_SCORE}")
    scheduler = SchedulerAgent(humanity_score=HUMANITY_SCORE)
    
    # Configuration for simulation
    RECURSION_LIMIT = 100  # Increased limit for complex agent interactions
    
    # user_states is now the master record of all user data, including balances
    user_states = load_all_personas()
    print(f"Loaded {len(user_states)} user personas.")

    # --- Main Simulation Loop (Continuous) ---
    while True:
        current_datetime = datetime.now()
        datetime_str = current_datetime.strftime("%Y-%m-%d %H:%M:%S")
        
        # Clean, structured logging for simulation tick
        SimulationLogger.simulation_tick(datetime_str)
        
        users_to_activate, activation_reasons, rejection_reasons = scheduler.select_users_for_turn(datetime_str, user_states)
        
        # Create a summary of all users to provide global context to the agents
        all_users_summary = create_user_summary(user_states)
        
        # Log scheduler decision summary
        SimulationLogger.scheduler_summary(users_to_activate, len(user_states), scheduler.humanity_score)
        
        # Log each user's activation/rejection with LLM-provided reasoning
        all_users = set(user_states.keys())
        activated_users = set(users_to_activate)
        rejected_users = all_users - activated_users
        
        # Show activated users first with actual LLM reasoning
        for username in users_to_activate:
            activation_reason = activation_reasons.get(username, "Selected for banking activity (no specific reason provided)")
            SimulationLogger.user_activation(username, activation_reason, is_activated=True)
        
        # Show rejected users with detailed LLM reasoning
        for username in rejected_users:
            rejection_reason = rejection_reasons.get(username, "No compelling banking activity scheduled at this time")
            SimulationLogger.user_activation(username, rejection_reason, is_activated=False)
            
        if users_to_activate:
            tasks = []
            for username in users_to_activate:
                if username in user_states:
                    # Pass the whole user_states dictionary to each turn
                    task = run_simulation_turn(
                        graph,
                        username,
                        user_states,
                        datetime_str,
                        all_users_summary,
                        RECURSION_LIMIT
                    )
                    tasks.append(task)
            
            results = await asyncio.gather(*tasks)

            # We no longer need to process results here for logging or balance changes,
            # as it's all handled within the agents and graph state now,
            # using the shared `user_states` dictionary. This prevents race conditions.

        # Wait for the next tick
        await asyncio.sleep(TICK_INTERVAL_SECONDS)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n--- Simulation stopped manually ---") 