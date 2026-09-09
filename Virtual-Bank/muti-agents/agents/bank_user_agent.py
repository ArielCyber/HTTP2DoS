from .base_agent import BaseAgent
from langchain_openai import ChatOpenAI
import json
from datetime import datetime

class BankUserAgent(BaseAgent):
    def __init__(self, persona):
        super().__init__(persona)
        # Use a lightweight model for simple profile generation and daily decisions
        self.llm = ChatOpenAI(model="gpt-5-nano") 
        self.persona = persona
        self.username = persona["username"]
        self.password = persona["password"]
        self.accounts = persona.get("accounts", [])
        self.salary_day = None
        self.salary_amount = None
        self.bills = None
        self.transaction_history = []
        self.initialized = False

    def initialize_financial_profile(self):
        prompt = f"""
You are a financial assistant. Given the following user profile, household income, occupation, and demographics, generate a realistic salary payment schedule (day of month and amount) and a list of recurring bills (name, amount, due day) for this user.
User profile:
{json.dumps(self.persona, indent=2)}
Respond with a JSON object: {{"salary_day": int, "salary_amount": float, "bills": [{{"name": str, "amount": float, "due_day": int}}]}}
"""
        response = self.llm.invoke(prompt)
        import re
        try:
            match = re.search(r'\{.*\}', str(response))
            if match:
                data = json.loads(match.group(0))
                self.salary_day = data.get("salary_day", 1)
                self.salary_amount = data.get("salary_amount", 3000.0)
                self.bills = data.get("bills", [])
                self.initialized = True
                return
        except Exception:
            pass
        # Fallback defaults if LLM fails
        self.salary_day = 1
        self.salary_amount = 3000.0
        self.bills = [
            {"name": "rent", "amount": 1000.0, "due_day": 1},
            {"name": "utilities", "amount": 200.0, "due_day": 5}
        ]
        self.initialized = True

    def decide_action(self, current_date):
        if not self.initialized:
            self.initialize_financial_profile()
        # Build transaction history summary
        history_summary = "\n".join([
            f"{t['date']}: {t['action']} {t.get('amount', '')} {t.get('details', '')}" for t in self.transaction_history[-10:]
        ])
        prompt = f"""
You are {self.persona['name']}, a {self.persona.get('age', '?')}-year-old {self.persona.get('occupation', '?')} with the following traits: {', '.join(self.persona.get('traits', []))}.
Your goals: {', '.join(self.persona.get('goals', []))}.
Today is {current_date}. Your salary is paid on the {self.salary_day} of each month (amount: {self.salary_amount}).
Your bills: {self.bills}
Your account(s): {self.accounts}
Recent transaction history:
{history_summary}

What banking action, if any, should you take today? Choose ONE action from this list:
- check_balance: Check your account balance
- transfer_funds: Transfer money between accounts
- account_detail: View detailed account information
- account_list: List all your accounts
- pay_bill: Pay a bill
- debit_card_transactions: View card transactions
- deposit_creation: Make a deposit (e.g., salary)
- deposit_list: View deposit history
- transaction_history: View all transactions
- transaction_detail: View specific transaction
- notification_list: Check notifications
- notification_detail: View specific notification
- user_login: Log into account
- user_logout: Log out of account
- noop: Do nothing

Respond with a JSON object: {{"action": str (one of the above actions), "reason": string, "params": dict (if needed, e.g., for transfer: {{"to_account_id": str, "amount": float}}, for pay_bill: {{"bill_name": str, "amount": float}})}}
"""
        response = self.llm.invoke(prompt)
        import re
        try:
            match = re.search(r'\{.*\}', str(response))
            if match:
                return json.loads(match.group(0))
        except Exception:
            pass
        return {"action": "noop", "reason": "Could not parse LLM response."}

    def __call__(self, state):
        """
        Invoked by the coordinator. Decides on an action and returns the updated state.
        """
        current_date = state.get("current_date", "2024-01-01") # Get date from state
        decision = self.decide_action(current_date)
        
        action = decision.get("action", "noop")
        params = decision.get("params", {})
        
        # Add core user info needed by the action agent
        params["username"] = self.username
        params["password"] = self.persona.get("password")
        params["accounts"] = self.persona.get("accounts", [])
        
        print(f"--- User Agent {self.username}: Decided action '{action}' ---")

        # Return the chosen action for the user_router to direct the graph
        return {
            "action": action,
            "params": params
        } 