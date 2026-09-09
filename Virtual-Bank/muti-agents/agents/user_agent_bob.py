from .base_agent import BaseAgent
from langchain_openai import ChatOpenAI
from tools.bank_api_tools import check_balance, transfer_funds
import json

with open("config/accounts_bootstrapped.json") as f:
    accounts = {a["id"]: a for a in json.load(f)}

class UserAgentBob(BaseAgent):
    def __init__(self, persona):
        super().__init__(persona)
        self.llm = ChatOpenAI()
        bob = accounts.get("bob", {})
        self.account_number = bob.get("account_number")
        self.username = bob.get("username")
        self.password = bob.get("password")

    def invoke(self, input: dict, config=None):
        step = input.get("step", 0)
        actions = []
        if step % 2 == 0:
            actions.append(check_balance(self.account_number, self.username, self.password))
        if step % 4 == 1:
            actions.append(transfer_funds(self.account_number, "store_account", 300.0, self.username, self.password))
        self.memory.append({"step": step, "actions": actions})
        return {"agent": "Bob", "step": step, "actions": actions} 