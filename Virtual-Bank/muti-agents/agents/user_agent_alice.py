from .base_agent import BaseAgent
from langchain_openai import ChatOpenAI
from tools.bank_api_tools import check_balance, transfer_funds
import json

with open("config/accounts_bootstrapped.json") as f:
    accounts = {a["id"]: a for a in json.load(f)}

class UserAgentAlice(BaseAgent):
    def __init__(self, persona):
        super().__init__(persona)
        self.llm = ChatOpenAI()
        alice = accounts.get("alice", {})
        self.account_number = alice.get("account_number")
        self.username = alice.get("username")
        self.password = alice.get("password")

    def invoke(self, input: dict, config=None):
        step = input.get("step", 0)
        actions = []
        if step == 0 or step % 3 == 0:
            actions.append(check_balance(self.account_number, self.username, self.password))
        if step == 1:
            actions.append(transfer_funds(self.account_number, "landlord_account", 500.0, self.username, self.password))
        self.memory.append({"step": step, "actions": actions})
        return {"agent": "Alice", "step": step, "actions": actions} 