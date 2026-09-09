from langchain_openai import ChatOpenAI
import json
import re
from utils.logging_utils import SimulationLogger
import os 

# Try importing ChatOllama (handle case where it's not installed)
try:
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None

class ProxyAgent:
    """
    A stateful agent that uses a rich persona and global context (like family)
    to decide on a sequence of actions.
    """
    def __init__(self):
        # Check environment variable to determine backend (openai vs ollama)
        llm_backend = os.getenv("PROXY_LLM_BACKEND", "openai").lower()

        if llm_backend == "ollama":
            if ChatOllama is None:
                raise ImportError("langchain_ollama is not installed. Please run `pip install langchain-ollama`.")
            
            # Default to llama3, but allow override
            model_name = os.getenv("PROXY_OLLAMA_MODEL", "llama3")
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            
            print(f"--- ProxyAgent using Local Ollama Model: {model_name} ---")
            self.llm = ChatOllama(
                model=model_name,
                temperature=0.7,
                base_url=base_url
            )
        else:
            # Fallback to original OpenAI implementation
            self.llm = ChatOpenAI(temperature=0.7, model=os.getenv("OPENAI_MODEL_NAME", ""))
    
    def get_available_actions(self):
        """Get dynamically generated list of available actions from the graph."""
        try:
            from graph.bank_state_graph import build_graph
            if hasattr(build_graph, 'action_agents'):
                actions = list(build_graph.action_agents.keys())
                actions.append("end_session")
                return actions
        except ImportError:
            pass
        
        # Fallback to basic actions if graph not available
        return [
            "check_balance",
            "transfer_funds", 
            "pay_bill",
            "transaction_history",
            "user_logout",
            "end_session"
        ]
    
    def get_action_descriptions(self):
        """Generate action descriptions dynamically from registered agents."""
        descriptions = {}
        
        try:
            from graph.bank_state_graph import build_graph
            if hasattr(build_graph, 'action_agents'):
                for action_name, agent_instance in build_graph.action_agents.items():
                    # Try to get description from agent class docstring or method docstring
                    agent_class = agent_instance.__class__
                    
                    # Look for invoke method docstring first
                    if hasattr(agent_instance, 'invoke') and agent_instance.invoke.__doc__:
                        descriptions[action_name] = agent_instance.invoke.__doc__.strip().split('\n')[0]
                    # Then class docstring
                    elif agent_class.__doc__:
                        descriptions[action_name] = agent_class.__doc__.strip().split('\n')[0]
                    else:
                        # Generate description from action name
                        descriptions[action_name] = self._generate_description_from_name(action_name)
        except ImportError:
            pass
            
        # Add special actions
        descriptions["end_session"] = "End your banking session"
        
        # Fill in any missing descriptions with generated ones
        for action in self.get_available_actions():
            if action not in descriptions:
                descriptions[action] = self._generate_description_from_name(action)
                
        return descriptions
    
    def _generate_description_from_name(self, action_name: str) -> str:
        """Generate a human-readable description from action name."""
        # Convert snake_case to readable format
        words = action_name.replace('_', ' ').split()
        
        # Handle common patterns
        if action_name.startswith('admin_'):
            return f"Admin: {' '.join(words[1:]).title()}"
        elif action_name.startswith('get_'):
            return f"Get {' '.join(words[1:])}"
        elif action_name.startswith('create_'):
            return f"Create {' '.join(words[1:])}"
        elif action_name.startswith('update_'):
            return f"Update {' '.join(words[1:])}"
        elif action_name.startswith('list_'):
            return f"List {' '.join(words[1:])}"
        elif 'transaction' in action_name:
            return f"Transaction: {' '.join(words).title()}"
        elif 'notification' in action_name:
            return f"Notification: {' '.join(words).title()}"
        elif 'account' in action_name:
            return f"Account: {' '.join(words).title()}"
        elif 'debit' in action_name or 'card' in action_name:
            return f"Debit Card: {' '.join(words).title()}"
        else:
            return ' '.join(words).title()
    
    def _categorize_actions(self, available_actions, action_descriptions, parameter_hints):
        """Organize actions into logical categories for better UX."""
        categories = {
            "Core Banking": [],
            "Account Management": [],
            "Transactions": [],
            "Notifications": [],
            "Debit Cards": [],
            "Session Management": [],
            "Admin Operations": []
        }
        
        for action in sorted(available_actions):
            desc = action_descriptions.get(action, 'Perform banking operation')
            param_hint = parameter_hints.get(action, '')
            
            if action in ['check_balance', 'transfer_funds', 'pay_bill']:
                categories["Core Banking"].append((action, desc, param_hint))
            elif 'account' in action and not action.startswith('admin'):
                categories["Account Management"].append((action, desc, param_hint))
            elif 'transaction' in action and not action.startswith('admin'):
                categories["Transactions"].append((action, desc, param_hint))
            elif 'notification' in action and not action.startswith('admin'):
                categories["Notifications"].append((action, desc, param_hint))
            elif 'debit' in action or 'card' in action and not action.startswith('admin'):
                categories["Debit Cards"].append((action, desc, param_hint))
            elif action in ['user_login', 'user_logout', 'end_session', 'get_user_profile', 'update_user_profile']:
                categories["Session Management"].append((action, desc, param_hint))
            elif action.startswith('admin_'):
                categories["Admin Operations"].append((action, desc, param_hint))
            else:
                # Default to Core Banking for uncategorized actions
                categories["Core Banking"].append((action, desc, param_hint))
        
        return categories

    def decide_action(self, persona, current_date, session_history, all_users_summary, recent_session_history=None):
        """Generates the next action based on persona, session, and relationships."""
        session_summary = "\n".join([f"- Performed '{s.get('action')}', Result: {s.get('result')}" for s in session_history])
        
        # Include context from recent previous sessions if available
        recent_context = ""
        if recent_session_history:
            recent_actions = [s.get('action') for s in recent_session_history[-5:]]
            if recent_actions:
                recent_context = f"\n**Recent activity from previous sessions:** You recently performed: {', '.join(recent_actions)}. This context may help inform your current banking needs."
        
        # Get dynamic list of available actions and their descriptions
        available_actions = self.get_available_actions()
        action_descriptions = self.get_action_descriptions()
        
        # Add parameter hints for all non-admin actions that need them
        parameter_hints = {
            # Core Banking
            "check_balance": "(no params needed - uses your first account)",
            "transfer_funds": "(provide 'to_account_id' and 'amount' in params)",
            "pay_bill": "(provide 'bill_name' and 'amount' in params)",
            
            # Account Management
            "account_detail": "(optional: 'account_id' in params, defaults to first account)",
            "account_list": "(no params needed)",
            "get_account_details": "(optional: 'account_id' in params, defaults to first account)",
            
            # Transactions
            "transaction_history": "(no params needed)",
            "transaction_detail": "(provide 'identifier' in params)",
            "get_transactions": "(optional: 'page' and 'size' in params for pagination)",
            
            # Deposits
            "deposit_creation": "(provide 'amount' in params, optional: 'description')",
            "deposit_list": "(no params needed)",
            "create_deposit": "(provide 'amount' in params, optional: 'account_id' and 'description')",
            
            # Notifications
            "notification_list": "(no params needed)",
            "notification_detail": "(provide 'id' in params)",
            "get_notifications": "(no params needed)",
            
            # Debit Cards
            "debit_card_transactions": "(no params needed)",
            "get_debit_cards": "(no params needed)",
            "create_debit_card": "(provide 'card_data' dict in params)",
            "get_debit_card_details": "(optional: 'card_id' or 'id' in params)",
            
            # Session Management
            "user_login": "(no params needed - uses persona credentials)",
            "user_logout": "(no params needed)",
            "get_user_profile": "(no params needed)",
            "update_user_profile": "(provide 'update_data' dict in params with fields to update)",
        }
        
        # Categorize actions for better organization
        action_categories = self._categorize_actions(available_actions, action_descriptions, parameter_hints)
        
        # Format actions list with categories
        actions_list = ""
        for category, actions in action_categories.items():
            if actions:  # Only show categories that have actions
                actions_list += f"\n**{category}:**\n"
                actions_list += "\n".join([
                    f"- {action}: {desc} {param_hint}"
                    for action, desc, param_hint in actions
                ]) + "\n"

        prompt = f"""
You are simulating a bank user. Your personality and situation are described below.
---
**NARRATIVE:** {persona.get("narrative", "No narrative provided.")}
**FAMILY:** {json.dumps(persona.get("family_member"), indent=2)}
**GOALS:** {persona.get("goals")}
---
Current Time: {current_date}

Here is a list of other people in the simulation, including potential family members:
{json.dumps(all_users_summary, indent=2)}

You are in an active banking session. Here's what you've done so far:
{session_summary if session_summary else "You have just started your session."}
{recent_context}

Based on your narrative, family relationships, current session activity, and your recent banking history, what is your very next action?
Consider what makes sense given your persona's needs, goals, and typical banking behavior. Real users engage with various banking features naturally - checking balances, transferring funds, paying bills, managing cards, viewing transactions, checking notifications, and updating profiles.

If your narrative suggests it, consider transferring money to a family member. Use their account ID from the list above.

Choose ONE action from the categories below that aligns with your persona's needs and current situation. If you are finished with your banking tasks, choose 'end_session'.

Available Actions ({len(available_actions)} total):
{actions_list}

Your JSON response (action and params):
"""
        response = self.llm.invoke(prompt)
        try:
            # The response might be wrapped in ```json ... ```, so we extract it.
            match = re.search(r'\{.*\}', response.content, re.DOTALL)
            if match:
                decision = json.loads(match.group(0))
                # Ensure params is always a dict
                if 'params' not in decision:
                    decision['params'] = {}
                return decision
        except (json.JSONDecodeError, AttributeError) as e:
            print(f"Error parsing LLM response: {e}\nResponse was: {response.content}")
        
        # Fallback if parsing fails
        return {"action": "end_session", "params": {}}

    def __call__(self, state):
        persona = state["persona"]
        current_date = state["current_date"]
        session_history = state.get("session_history", [])
        all_users_summary = state["all_users_summary"]
        recent_session_history = state.get("recent_session_history", [])
        
        # Preserve extended state fields used for chronological constraints
        jwt = state.get("jwt")
        last_ids = state.get("last_ids", {})
        required_action = state.get("required_action")
        
        username = persona.get('username')
        
        decision = self.decide_action(persona, current_date, session_history, all_users_summary, recent_session_history)
        action = decision.get("action", "end_session")
        params = decision.get("params", {})
        
        # Extract reasoning from the decision if available
        reasoning = decision.get("reasoning", "Based on persona and current session context")
        SimulationLogger.action_decision(username, action, reasoning)
        
        params["persona"] = persona
        # Inject the shared global user state directly into params for downstream action agents
        params["all_user_states"] = state.get("all_user_states")
        
        if state.get("result"):
            session_history.append({
                "action": state.get("action"),
                "result": state.get("result")
            })
        
        # If the previous step was a successful login, cache the JWT
        if state.get("action") == "user_login":
            login_result = state.get("result", {})
            if login_result.get("success") and login_result.get("token"):
                jwt = login_result.get("token")

        return {
            "action": action,
            "params": params,
            "session_history": session_history,
            "recent_session_history": recent_session_history,  # Preserve recent history context
            "persona": persona, # Pass persona through
            "current_date": current_date, # Pass date through
            "all_users_summary": all_users_summary, # Pass summary through
            "llm_decision": decision, # Pass the full decision for logging
            "all_user_states": state.get("all_user_states"), # Persist the global state
            # --- NEW: Persist extended fields ---
            "jwt": jwt,
            "last_ids": last_ids,
            "required_action": required_action,
        } 