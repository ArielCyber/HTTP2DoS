# This module will wrap OpenAPI client functions as LangChain tools

from langchain_core.tools import tool
from agents.core_bank_agent import CoreBankAgent

@tool
def check_balance(account_number: str, username: str, password: str):
    """Check the balance of a given account."""
    agent = CoreBankAgent(username, password)
    result = agent.check_balance(account_number)
    return {"messages": [f"Balance for account {account_number}: {result.get('balance', 'N/A')}"]}

@tool
def transfer_funds(from_account: str, to_account: str, amount: float, username: str, password: str):
    """Transfer funds between accounts."""
    agent = CoreBankAgent(username, password)
    result = agent.transfer_funds(from_account, to_account, amount)
    return {"messages": [f"Transferred {amount} from {from_account} to {to_account}. Status: {result.get('status', 'N/A')}"]} 