import os
from utils.http_utils import HTTP2Client

class CoreBankAgent:
    def __init__(self, username=None, password=None):
        self.username = username
        self.password = password
        self.token = None
        if username and password:
            self.login()
    
    def login(self):
        status_code, response_data = HTTP2Client.make_request(
            'POST', 
            '/auth/login/', 
            {"username": self.username, "password": self.password},
            username=self.username
        )
        
        if status_code == 200:
            self.token = response_data.get("access")
        else:
            raise Exception(f"Login failed: {status_code} - {response_data}")

    def _headers(self):
        if not self.token:
            raise Exception("Not authenticated")
        return [f"Authorization: Bearer {self.token}"]

    def check_balance(self, account_number):
        status_code, response_data = HTTP2Client.make_request(
            'GET', 
            f'/accounts/{account_number}/', 
            headers=self._headers(),
            username=self.username
        )
        
        if status_code == 200:
            return response_data
        else:
            raise Exception(f"Check balance failed: {status_code} - {response_data}")

    def transfer_funds(self, from_account, to_account, amount, currency="USD"):
        data = {
            "payer_account_number": from_account,
            "payee_account_number": to_account,
            "amount": int(amount),
        }
        status_code, response_data = HTTP2Client.make_request(
            'POST', 
            '/transfers/create/', 
            data=data,
            headers=self._headers(),
            username=self.username
        )
        
        if status_code == 200:
            return response_data
        else:
            raise Exception(f"Transfer failed: {status_code} - {response_data}")

    def invoke(self, input: dict, config=None):
        action = input.get("action")
        if action == "check_balance":
            return self.check_balance(input["account_number"])
        elif action == "transfer_funds":
            return self.transfer_funds(
                input["from_account"], input["to_account"], input["amount"]
            )
        else:
            return {"error": "Unknown action"} 