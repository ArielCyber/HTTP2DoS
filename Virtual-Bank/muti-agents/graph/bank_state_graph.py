import json
from agents.proxy_agent import ProxyAgent
from utils.logging_utils import SimulationLogger
from agents.action_agents import (
    # User-level agents
    CheckBalanceAgent,
    TransferFundsAgent,
    AccountDetailAgent,
    AccountListAgent,
    PayBillAgent,
    DebitCardTransactionsAgent,
    DepositCreationAgent,
    DepositListAgent,
    TransactionHistoryAgent,
    TransactionDetailAgent,
    NotificationListAgent,
    NotificationDetailAgent,
    UserLoginAgent,
    UserLogoutAgent,
    GetTransactionsAgent,
    GetAccountDetailsAgent,
    CreateDepositAgent,
    GetUserProfileAgent,
    UpdateUserProfileAgent,
    GetDebitCardsAgent,
    CreateDebitCardAgent,
    GetDebitCardDetailsAgent,
    GetNotificationsAgent,

    # Admin-level agents
    AdminListUsersAgent,
    AdminGetUserAgent,
    AdminListAccountsAgent,
    AdminGetAccountAgent,
    AdminListDebitCardsAgent,
    AdminGetDebitCardAgent,
    AdminListNotificationsAgent,
    AdminGetNotificationAgent,
    AdminListTransactionsAgent,
    AdminGetTransactionAgent,
)
from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableConfig
from typing import Dict, Any, TypedDict, Optional, List
from agents.db import SessionLocal, AgentAction
from datetime import datetime

class GraphState(TypedDict):
    # Fields passed in and preserved
    persona: Dict[str, Any]
    current_date: str
    transaction_history: Optional[List[dict]]
    all_users_summary: Optional[List[dict]] # Summary of all users for context
    
    # Fields for session tracking
    session_history: Optional[List[dict]]
    recent_session_history: Optional[List[dict]]  # Recent actions from previous sessions for context
    
    # Fields populated by the graph
    action: str
    params: Dict[str, Any]
    result: Optional[Dict[str, Any]]
    # --- NEW: Fields used for enforcing chronological constraints ---
    jwt: Optional[str]
    last_ids: Optional[Dict[str, str]]
    required_action: Optional[str]

def route_action(state: GraphState) -> str:
    """
    Inspects the 'action' key in the state, validates it against known actions,
    and returns it as the next edge. Defaults to 'end_session' if the action is invalid.
    Also enforces minimal chronological constraints (e.g., login before actions
    that require authentication).
    """
    # 1. If a previous agent explicitly requested the very next action, honour it.
    forced = state.get("required_action")
    if forced:
        # Clear the flag so it only fires once and route there.
        state["required_action"] = None
        return forced

    action = state.get("action")

    username = state.get("persona", {}).get("username", "unknown")
    
    # 2. Basic auth prerequisite: if no JWT has been stored yet, always force a login
    if action != "user_login" and state.get("jwt") is None:
        SimulationLogger.auth_flow(username, "JWT missing - forcing login", "")
        return "user_login"

    # 3. Validate that the chosen action actually exists in the graph
    if action not in build_graph.all_agents:
        SimulationLogger.error("Invalid action", f"'{action}' not in available actions: {sorted(build_graph.all_agents)}", username)
        return "end_session"

    # Log the action being routed
    SimulationLogger.action_execution(username, action)
    return action


def build_graph(config: RunnableConfig = None):
    """
    Builds a graph that processes a stateful, multi-step user session.
    The graph loops until the proxy agent decides to end the session.
    """
    proxy_agent = ProxyAgent()
    # Build comprehensive agent registry once
    action_agents = {
        # User-level operations
        "check_balance": CheckBalanceAgent(),
        "transfer_funds": TransferFundsAgent(),
        "account_detail": AccountDetailAgent(),
        "account_list": AccountListAgent(),
        "pay_bill": PayBillAgent(),
        "debit_card_transactions": DebitCardTransactionsAgent(),
        "deposit_creation": DepositCreationAgent(),
        "deposit_list": DepositListAgent(),
        "transaction_history": TransactionHistoryAgent(),
        "transaction_detail": TransactionDetailAgent(),
        "notification_list": NotificationListAgent(),
        "notification_detail": NotificationDetailAgent(),
        "user_login": UserLoginAgent(),
        "user_logout": UserLogoutAgent(),
        "get_transactions": GetTransactionsAgent(),
        "get_account_details": GetAccountDetailsAgent(),
        "create_deposit": CreateDepositAgent(),
        "get_user_profile": GetUserProfileAgent(),
        "update_user_profile": UpdateUserProfileAgent(),
        "get_debit_cards": GetDebitCardsAgent(),
        "create_debit_card": CreateDebitCardAgent(),
        "get_debit_card_details": GetDebitCardDetailsAgent(),
        "get_notifications": GetNotificationsAgent(),

        # Admin-level read-only operations
        "admin_list_users": AdminListUsersAgent(),
        "admin_get_user": AdminGetUserAgent(),
        "admin_list_accounts": AdminListAccountsAgent(),
        "admin_get_account": AdminGetAccountAgent(),
        "admin_list_debit_cards": AdminListDebitCardsAgent(),
        "admin_get_debit_card": AdminGetDebitCardAgent(),
        "admin_list_notifications": AdminListNotificationsAgent(),
        "admin_get_notification": AdminGetNotificationAgent(),
        "admin_list_transactions": AdminListTransactionsAgent(),
        "admin_get_transaction": AdminGetTransactionAgent(),
    }

    workflow = StateGraph(GraphState)

    # Define the nodes
    proxy_agent = ProxyAgent()
    workflow.add_node("proxy", proxy_agent)

    # Add all action agents as nodes
    for name, agent in action_agents.items():
        workflow.add_node(name, agent)

    # Store the set of all valid agent names on the function for the router to access
    build_graph.all_agents = set(action_agents.keys())
    build_graph.all_agents.add("proxy")
    build_graph.all_agents.add("end_session")  # Add end_session as valid action
    
    # Store action agents for dynamic prompt generation
    build_graph.action_agents = action_agents


    # --- Define The Graph Flow ---

    # 1. The ProxyAgent is the entry point and the decider for the loop.
    workflow.set_entry_point("proxy")

    # 2. After the proxy agent, we route to the chosen action or end.
    workflow.add_conditional_edges(
        "proxy",
        route_action,
        {
            **{name: name for name in action_agents},
            "end_session": END,
        },
    )

    # 3. After any action agent, we loop back to the proxy to decide the next step.
    for name in action_agents:
        workflow.add_edge(name, "proxy")

    return workflow.compile() 