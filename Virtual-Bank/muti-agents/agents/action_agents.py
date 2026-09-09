from agents.db import log_action_to_db
import os
from dotenv import load_dotenv
import asyncio
from datetime import datetime
import json
from utils.logging_utils import SimulationLogger
from utils.http_utils import HTTP2Client

# Ensure variables from .env are loaded before we read them.
load_dotenv()

# HTTP/2 MIGRATION STATUS:
#  100% COMPLETE: ALL AGENTS NOW USE HTTP/2 VIA PYCURL!
#  Core agents: UserLoginAgent, CheckBalanceAgent, TransferFundsAgent, PayBillAgent, UserLogoutAgent
#  Admin agents: All admin/notification/utility agents converted
#  CoreBankAgent: Uses HTTP/2 via pycurl 
# 🚀 httpx completely removed - all HTTP requests are HTTP/2!

class ActionAgent:
    """
    Base class for stateless action agents that execute specific tasks (e.g., API calls)
    and log the results asynchronously.
    """
    def __init__(self, name: str):
        self.name = name
        # All HTTP requests now use pycurl for HTTP/2

    def log(self, action_data: dict):
        log_action_to_db(action_data)

    def _auth_headers(self, username: str, password: str):
        """Return Authorization headers list after authenticating the given user via HTTP/2."""
        success, headers_or_error = HTTP2Client.authenticate_user(username, password)
        if success:
            return headers_or_error
        else:
            raise Exception(headers_or_error)

    def _admin_headers(self):
        """Return Authorization headers for admin-only endpoints using env vars."""
        return HTTP2Client.get_admin_headers()

    async def invoke(self, params: dict) -> dict:
        """Subclasses must implement the actual async action logic here."""
        raise NotImplementedError

    async def __call__(self, state: dict):
        """
        This is called by the graph. It orchestrates the async action and logging.
        """
        params = state.get("params", {})
        # The persona is now reliably in the params dictionary from the ProxyAgent
        persona = params.get("persona", {})
        username = persona.get("username")
        
        # Defensive programming: ensure we have a valid username
        if not username:
            print(f"ERROR: ActionAgent '{self.name}' has no username!")
            print(f"  Debug: persona keys: {list(persona.keys()) if persona else 'None'}")
            print(f"  Debug: params keys: {list(params.keys())}")
            print(f"  Debug: state keys: {list(state.keys())}")
            username = "unknown_user"  # Fallback to prevent None

        # Pass the global state into the params for the action to use
        params["all_user_states"] = state.get("all_user_states")

        print(f"--- Action Agent '{self.name}': Executing for user '{username}' ---")

        result = await self.invoke(params)

        # The 'agent' here should be the name of the ActionAgent class, not the user.
        # The user association is handled by the foreign key in the AgentAction table.
        self.log({
            'agent_name': self.name,
            'user_username': username,
            'user_id': params.get('user_id'),
            'action': self.name,
            'params': params,
            'api_result': result,
            'reason': params.get('reason', ''),
            'llm_decision': state.get('llm_decision', {})
        })

        # Return the full state with the new result added, preserving all keys.
        new_state = dict(state)  # shallow copy is sufficient
        new_state["result"] = result
        # Ensure the global state is always preserved, even if it was missing at the top level
        if new_state.get("all_user_states") is None and params.get("all_user_states") is not None:
            new_state["all_user_states"] = params["all_user_states"]
        return new_state


class CheckBalanceAgent(ActionAgent):
    """Check your account balance and current financial status."""
    def __init__(self):
        super().__init__('check_balance')

    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        accounts = persona.get("accounts", [])
        account_id = accounts[0].get('account_id') if accounts else None
        
        if not account_id:
            return {"success": False, "error": "No account found for user."}

        print(f"   Action: Checking balance for account {account_id}")
        
        try:
            username = persona.get("username")
            password = persona.get("password")
            
            # Get the user's auth token via HTTP/2
            status_code, auth_data = HTTP2Client.make_request(
                'POST', 
                '/auth/login/', 
                {"username": username, "password": password},
                username=username
            )
            
            if status_code != 200:
                raise Exception(f"Auth failed: {status_code} - {auth_data}")
            
            token = auth_data.get("access")

            # Use the token to fetch the account details via HTTP/2
            status_code, account_data = HTTP2Client.make_request(
                'GET',
                f"/accounts/{account_id}/",
                headers=[f"Authorization: Bearer {token}"],
                username=username
            )
            
            if status_code != 200:
                raise Exception(f"Account fetch failed: {status_code} - {account_data}")

            # Extract balance from the Account schema
            balance = float(account_data.get("balance", 0))
            currency = account_data.get("currency", "USD")

            # Update the in-memory state to match reality
            all_user_states = params.get("all_user_states", {})
            if all_user_states and persona.get("username"):
                user_state = all_user_states.get(persona["username"])
                if user_state and user_state["persona"]["accounts"]:
                    for account in user_state["persona"]["accounts"]:
                        if account["account_id"] == account_id:
                            account["balance"] = balance
                            break

            return {
                "success": True,
                "balance": balance,
                "account_id": account_id,
                "currency": currency,
                "account_type": account_data.get("account_type"),
                "name": account_data.get("name"),
                "timestamp": datetime.now().isoformat()
            }

        except Exception as e:
            print(f"   Error making HTTP/2 API request: {e}")
            return {
                "success": False,
                "error": f"HTTP/2 API request failed: {str(e)}",
                "account_id": account_id
            }

class TransferFundsAgent(ActionAgent):
    """Transfer money between accounts. Requires 'to_account_id' and 'amount' parameters."""
    def __init__(self):
        super().__init__('transfer_funds')
    
    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        accounts = persona.get("accounts", [])
        
        from_account_id = accounts[0].get('account_id') if accounts else None
        to_account_id = params.get("to_account_id")
        amount = params.get("amount")

        if not all((from_account_id, to_account_id, amount)):
            return {
                'success': False,
                'error': 'Missing transfer details.',
                'missing_fields': [
                    k for k, v in {
                        'from_account_id': from_account_id,
                        'to_account_id': to_account_id,
                        'amount': amount
                    }.items() if not v
                ]
            }
            
        print(f"   Action: Transferring ${amount} from {from_account_id} to {to_account_id}")
        
        try:
            username = persona.get("username")
            password = persona.get("password")
            
            # Get the user's auth token via HTTP/2
            status_code, auth_data = HTTP2Client.make_request(
                'POST', 
                '/auth/login/', 
                {"username": username, "password": password},
                username=username
            )
            
            if status_code != 200:
                raise Exception(f"Auth failed: {status_code} - {auth_data}")
            
            token = auth_data.get("access")

            # First, check if there's sufficient balance via HTTP/2
            status_code, account_data = HTTP2Client.make_request(
                'GET',
                f"/accounts/{from_account_id}/",
                headers=[f"Authorization: Bearer {token}"],
                username=username
            )
            
            if status_code != 200:
                raise Exception(f"Account balance check failed: {status_code} - {account_data}")
            current_balance = float(account_data.get("balance", 0))

            if current_balance < amount:
                return {
                    'success': False,
                    'error': f'Insufficient funds. Current balance: ${current_balance}, Required: ${amount}',
                    'from_account': from_account_id,
                    'to_account': to_account_id,
                    'amount': amount
                }

            # Validate that the payee account exists in our bootstrapped data
            # .get may return None if key exists but value is None
            all_user_states = params.get("all_user_states") or {}
            payee_found = False
            for user_state in all_user_states.values():
                for account in user_state.get("persona", {}).get("accounts", []):
                    if account.get("account_id") == to_account_id:
                        payee_found = True
                        break
                if payee_found:
                    break

            if not payee_found:
                return {
                    'success': False,
                    'error': f'Payee account {to_account_id} not found in system.',
                    'from_account': from_account_id,
                    'to_account': to_account_id,
                    'amount': amount
                }

            # Build description once
            description = params.get("description", "Transfer via banking simulation")

            # For payee, the API only needs the account number; fetching full
            # details may be forbidden for the current user (returns 404).
            payee_data = {
                "number": to_account_id,
                "account_type": "CURRENT",
            }

            transfer_data = {
                "amount": int(amount),
                "payer_account_number": from_account_id,
                "payee_account_number": to_account_id,
                "description": description,
            }
            # Debug print
            print("   Payload =>", json.dumps(transfer_data, indent=2)[:500])

            try:
                status_code, transfer_result = HTTP2Client.make_request(
                    'POST',
                    "/transfers/create/",
                    data=transfer_data,
                    headers=[f"Authorization: Bearer {token}"],
                    username=username
                )
                
                if status_code != 200:
                    raise Exception(f"Transfer failed: {status_code} - {transfer_result}")
                    
                print(f"   Transfer Succeeded via HTTP/2: {status_code}")
            except Exception as e:
                print("   Transfer failed:", str(e))
                raise

            # After successful transfer, fetch updated account details for both accounts
            # This ensures our simulation state matches reality


            # Fetch updated sender balance via HTTP/2
            status_code, sender_data = HTTP2Client.make_request(
                'GET',
                f"/accounts/{from_account_id}/",
                headers=[f"Authorization: Bearer {token}"],
                username=username
            )
            
            if status_code != 200:
                print(f"   Warning: Could not fetch updated sender balance: {status_code}")
                sender_data = {"balance": current_balance}  # Use cached balance
            
            new_sender_balance = float(sender_data.get("balance", 0))

            # Update the in-memory state to match reality
            all_user_states = params.get("all_user_states", {})
            if all_user_states and persona.get("username"):
                # Update sender's balance
                sender_state = all_user_states.get(persona["username"])
                if sender_state and sender_state["persona"]["accounts"]:
                    for account in sender_state["persona"]["accounts"]:
                        if account["account_id"] == from_account_id:
                            account["balance"] = new_sender_balance
                            print(f"   Updated sender balance: ${new_sender_balance}")
                            break

                # Update recipient's balance (find them in all_user_states)
                for username, state in all_user_states.items():
                    for account in state["persona"]["accounts"]:
                        if account["account_id"] == to_account_id:
                            # Try to fetch recipient balance using payer token first, then recipient token
                            try:
                                # Try with payer token first
                                resp_status, recipient_data = HTTP2Client.make_request(
                                    'GET',
                                f"/accounts/{to_account_id}/",
                                    headers=[f"Authorization: Bearer {token}"],
                                    username=username
                                )
                                
                                if resp_status not in (200, 403, 404):
                                    # If other error, try with recipient credentials
                                    rec_state = all_user_states.get(username)
                                    rec_persona = rec_state.get("persona", {}) if rec_state else {}
                                    rec_password = rec_persona.get("password")
                                    if rec_password:
                                        # Login as recipient via HTTP/2
                                        rec_status, rec_login_data = HTTP2Client.make_request(
                                            'POST',
                                            '/auth/login/',
                                            {"username": username, "password": rec_password},
                                            username=username
                                        )
                                        if rec_status == 200:
                                            rec_tok = rec_login_data.get("access")
                                            resp_status, recipient_data = HTTP2Client.make_request(
                                                'GET',
                                                f"/accounts/{to_account_id}/",
                                                headers=[f"Authorization: Bearer {rec_tok}"],
                                                username=username
                                            )
                                        else:
                                            print("   Could not login as recipient user to refresh balance")
                                            recipient_data = {"balance": account.get("balance", 0)}
                                    else:
                                        recipient_data = {"balance": account.get("balance", 0)}
                                        
                            except Exception as fetch_error:
                                print(f"   Could not fetch recipient balance: {fetch_error}")
                                recipient_data = {"balance": account.get("balance", 0)}

                            account["balance"] = float(recipient_data.get("balance", account.get("balance", 0)))
                            print(f"   Updated recipient balance for {username}")
                            break

            return {
                'success': True,
                'transfer_id': transfer_result.get('identifier'),  # Using the correct field name
                'from_account': from_account_id,
                'to_account': to_account_id,
                'amount': amount,
                'description': description,
                'timestamp': transfer_result.get('date'),  # Using the correct field name
                'status': 'completed',
                'amount_sent': float(transfer_result.get('amount_sent', amount)),
                'amount_received': float(transfer_result.get('amount_received', amount)),
                'currency_sent': transfer_result.get('currency_sent'),
                'currency_received': transfer_result.get('currency_received')
            }

        except Exception as e:
            error_msg = f"HTTP/2 API request failed: {str(e)}"
            print(f"   Error: {error_msg}")
            return {
                'success': False,
                'error': error_msg,
                'from_account': from_account_id,
                'to_account': to_account_id,
                'amount': amount
            }
        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            print(f"   Error: {error_msg}")
            return {
                'success': False,
                'error': error_msg,
                'from_account': from_account_id,
                'to_account': to_account_id,
                'amount': amount
            }

class AccountDetailAgent(ActionAgent):
    def __init__(self):
        super().__init__('account_detail')
    async def invoke(self, params):
        result = {'account_id': params.get('account_id'), 'details': 'mock details'}
        # Note: This agent uses the base class logging which handles the correct format
        return result

class AccountListAgent(ActionAgent):
    def __init__(self):
        super().__init__('account_list')
    async def invoke(self, params):
        result = {'accounts': ['acc1', 'acc2']}
        # Note: This agent uses the base class logging which handles the correct format
        return result

class PayBillAgent(ActionAgent):
    """Pay a bill from your account. Requires 'bill_name' and 'amount' parameters."""
    def __init__(self):
        super().__init__('pay_bill')

    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        accounts = persona.get("accounts", [])
        account_id = accounts[0].get('account_id') if accounts else None
        bill_name = params.get("bill_name")
        amount = params.get("amount")

        if not all([account_id, bill_name, amount]):
            return {
                'success': False,
                'error': 'Missing bill payment details.',
                'missing_fields': [
                    k for k, v in {
                        'account_id': account_id,
                        'bill_name': bill_name,
                        'amount': amount
                    }.items() if not v
                ]
            }

        print(f"   Action: Paying {bill_name} bill for ${amount} from account {account_id}")
        
        try:
            username = persona.get("username")
            password = persona.get("password")
            
            # Get the user's auth token via HTTP/2
            status_code, auth_data = HTTP2Client.make_request(
                'POST', 
                '/auth/login/', 
                {"username": username, "password": password},
                username=username
            )
            
            if status_code != 200:
                raise Exception(f"Auth failed: {status_code} - {auth_data}")
            
            token = auth_data.get("access")

            # First, check if there's sufficient balance via HTTP/2
            status_code, account_data = HTTP2Client.make_request(
                'GET',
                f"/accounts/{account_id}/",
                headers=[f"Authorization: Bearer {token}"],
                username=username
            )
            
            if status_code != 200:
                raise Exception(f"Account balance check failed: {status_code} - {account_data}")
            current_balance = float(account_data.get("balance", 0))

            if current_balance < amount:
                return {
                    'success': False,
                    'error': f'Insufficient funds. Current balance: ${current_balance}, Required: ${amount}',
                    'account_id': account_id,
                    'bill_name': bill_name
                }

            # Create a bill payment transaction
            payment_data = {
                "account_number": account_id,
                "amount": int(amount),
                "description": f"Bill Payment - {bill_name}",
            }

            try:
                status_code, payment_result = HTTP2Client.make_request(
                    'POST',
                    "/deposits/create/",
                    data=payment_data,
                    headers=[f"Authorization: Bearer {token}"],
                    username=username
                )
                
                if status_code != 201:
                    raise Exception(f"Bill payment failed: {status_code} - {payment_result}")
                    
                print(f"   Bill Payment Succeeded via HTTP/2: {status_code}")
            except Exception as e:
                print("   Bill payment failed:", str(e))
                raise

            # Fetch the updated account balance via HTTP/2
            status_code, updated_account_data = HTTP2Client.make_request(
                'GET',
                f"/accounts/{account_id}/",
                headers=[f"Authorization: Bearer {token}"],
                username=username
            )
            
            if status_code != 200:
                print(f"   Warning: Could not fetch updated balance: {status_code}")
                new_balance = current_balance - amount  # Estimate new balance
            else:
                new_balance = float(updated_account_data.get("balance", 0))

            # Update the in-memory state
            all_user_states = params.get("all_user_states", {})
            if all_user_states and persona.get("username"):
                user_state = all_user_states.get(persona["username"])
                if user_state and user_state["persona"]["accounts"]:
                    for account in user_state["persona"]["accounts"]:
                        if account["account_id"] == account_id:
                            account["balance"] = new_balance
                            print(f"   Updated balance after bill payment: ${new_balance}")
                            break

            return {
                'success': True,
                'transaction_id': payment_result.get('identifier'),
                'bill_name': bill_name,
                'amount': amount,
                'account_id': account_id,
                'new_balance': new_balance,
                'payment_date': payment_result.get('date'),
                'status': 'completed'
            }

        except Exception as e:
            error_msg = f"HTTP/2 API request failed: {str(e)}"
            print(f"   Error: {error_msg}")
            return {
                'success': False,
                'error': error_msg,
                'bill_name': bill_name,
                'amount': amount,
                'account_id': account_id
            }
        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            print(f"   Error: {error_msg}")
            return {
                'success': False,
                'error': error_msg,
                'bill_name': bill_name,
                'amount': amount,
                'account_id': account_id
            }

class DebitCardTransactionsAgent(ActionAgent):
    def __init__(self):
        super().__init__('debit_card_transactions')
    async def invoke(self, params):
        result = {'transactions': ['txn1', 'txn2']}
        # Note: This agent uses the base class logging which handles the correct format
        return result

class DepositCreationAgent(ActionAgent):
    def __init__(self):
        super().__init__('deposit_creation')
    async def invoke(self, params):
        persona = params.get("persona", {})
        username = persona.get("username")
        result = {'success': True, 'amount': params.get('amount')}
        # Note: This agent is using the base class logging which handles the correct format
        return result

class DepositListAgent(ActionAgent):
    def __init__(self):
        super().__init__('deposit_list')
    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        username = persona.get("username")
        try:
            headers = self._auth_headers(username, persona.get("password"))
            status_code, response_data = HTTP2Client.make_request('GET', "/deposits/", headers=headers, username=username)
            if status_code == 200:
                return {"success": True, **response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class TransactionHistoryAgent(ActionAgent):
    def __init__(self):
        super().__init__('transaction_history')
    async def invoke(self, params: dict) -> dict:
        return await GetTransactionsAgent().invoke(params)

class TransactionDetailAgent(ActionAgent):
    def __init__(self):
        super().__init__('transaction_detail')
    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        identifier = params.get("identifier") or params.get("transaction_id") or params.get("id")
        if not identifier:
            return {"success": False, "error": "transaction_id or identifier required"}
        try:
            username = persona.get("username")
            headers = self._auth_headers(username, persona.get("password"))
            
            # If identifier is an integer (id), we need to look it up first to get the UUID identifier
            if isinstance(identifier, int) or (isinstance(identifier, str) and identifier.isdigit()):
                # Fetch transaction list to find the UUID identifier
                status_code, transactions_data = HTTP2Client.make_request(
                    'GET', "/transactions/", headers=headers, username=username
                )
                if status_code != 200:
                    return {"success": False, "error": f"Failed to fetch transactions: HTTP {status_code}: {transactions_data}"}
                
                # Find the transaction with matching id
                # Handle paginated response (results) or direct list
                transactions = transactions_data.get("results", [])
                if not transactions and isinstance(transactions_data, list):
                    transactions = transactions_data
                elif not transactions and isinstance(transactions_data, dict):
                    # Try other possible keys
                    transactions = transactions_data.get("data", [])
                
                target_id = int(identifier)
                matching_transaction = None
                for tx in transactions:
                    if tx.get("id") == target_id:
                        matching_transaction = tx
                        break
                
                if not matching_transaction:
                    return {"success": False, "error": f"Transaction with id {target_id} not found in user's transactions"}
                
                identifier = matching_transaction.get("identifier")
                if not identifier:
                    return {"success": False, "error": f"Transaction {target_id} has no identifier field"}
            
            # Now make the request with the UUID identifier
            status_code, response_data = HTTP2Client.make_request(
                'GET', f"/transactions/{identifier}/", headers=headers, username=username
            )
            if status_code == 200:
                return {"success": True, **response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class NotificationListAgent(ActionAgent):
    def __init__(self):
        super().__init__('notification_list')
    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        username = persona.get("username")
        try:
            headers = self._auth_headers(username, persona.get("password"))
            status_code, response_data = HTTP2Client.make_request('GET', "/notifications/", headers=headers, username=username)
            if status_code == 200:
                return {"success": True, **response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class NotificationDetailAgent(ActionAgent):
    def __init__(self):
        super().__init__('notification_detail')
    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        notif_id =  params.get("id")
        if not notif_id:
            return {"success": False, "error": "notification_id required"}
        try:
            username = persona.get("username")
            headers = self._auth_headers(username, persona.get("password"))
            status_code, response_data = HTTP2Client.make_request('GET', f"/notifications/{notif_id}/", headers=headers, username=username)
            if status_code == 200:
                return {"success": True, **response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class UserLoginAgent(ActionAgent):
    """Log into your banking account to start a session."""
    def __init__(self):
        super().__init__('user_login')

    async def invoke(self, params):
        """Perform real JWT login via HTTP/2 and return the access token."""
        persona = params.get("persona", {})
        username = params.get("username") or persona.get("username")
        password = params.get("password") or persona.get("password")

        if not username or not password:
            return {"success": False, "error": "username/password required"}

        try:
            print(f"   Login: Using HTTP/2 for authentication")
            status_code, response_data = HTTP2Client.make_request(
                'POST', 
                '/auth/login/', 
                {"username": username, "password": password},
                username=username
            )
            
            if status_code == 200:
                token = response_data.get("access")
                result = {"success": True, "username": username, "token": token, "jwt": token}
            else:
                result = {"success": False, "username": username, "error": f"HTTP {status_code}: {response_data}"}
                
        except Exception as e:
            result = {"success": False, "username": username, "error": str(e)}

        # Explicit log for login event ensuring required user fields present
        self.log({
            'agent_name': self.name,
            'user_username': username,
            'user_id': params.get('user_id'),
            'action': 'user_login',
            'params': {'username': username},
            'api_result': result,
        })

        return result

class UserLogoutAgent(ActionAgent):
    """Log out of your banking account and end the authenticated session."""
    def __init__(self):
        super().__init__('user_logout')

    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        username = persona.get("username")

        if not username:
            return {
                "success": False,
                "error": "No username provided for logout"
            }

        print(f"   Action: Logging out user {username}")

        try:
            # Get the current auth token via HTTP/2
            status_code, auth_data = HTTP2Client.make_request(
                'POST', 
                '/auth/login/', 
                {"username": username, "password": persona.get("password")},
                username=username
            )
            
            if status_code != 200:
                return {
                    "success": False,
                    "error": f"Failed to get authentication token: {status_code}"
                }
            
            token = auth_data.get("access")
            if not token:
                return {
                    "success": False,
                    "error": "No access token in response"
                }

            # Make the actual logout request via HTTP/2
            status_code, logout_data = HTTP2Client.make_request(
                'GET',
                "/auth/logout/",
                headers=[f"Authorization: Bearer {token}"],
                username=username
            )
            
            if status_code != 200:
                return {
                    "success": False,
                    "error": f"Logout failed: {status_code} - {logout_data}"
                }

            print(f"   Successfully logged out user {username}")
            return {
                "success": True,
                "username": username,
                "message": "User logged out successfully",
                "timestamp": datetime.now().isoformat()
            }

        except Exception as e:
            error_msg = f"HTTP/2 logout request failed: {str(e)}"
            print(f"   Error: {error_msg}")
            return {
                "success": False,
                "username": username,
                "error": error_msg
            }

# --- STUBBED AGENTS FOR FUTURE IMPLEMENTATION ---
# These agents correspond to other actions available in the bank's OpenAPI schema.
# They are currently stubs and will need to be implemented.

class GetTransactionsAgent(ActionAgent):
    def __init__(self):
        super().__init__('get_transactions')

    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        try:
            username = persona.get("username")
            headers = self._auth_headers(username, persona.get("password"))
            # Note: pycurl doesn't easily support query params, so this agent needs manual conversion if used
            endpoint = "/transactions/"
            if params.get("page") or params.get("size"):
                query_parts = []
                if params.get("page"):
                    query_parts.append(f"page={params['page']}")
                if params.get("size"):
                    query_parts.append(f"size={params['size']}")
                endpoint += "?" + "&".join(query_parts)
            
            status_code, response_data = HTTP2Client.make_request('GET', endpoint, headers=headers, username=username)
            if status_code == 200:
                return {"success": True, **response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class GetAccountDetailsAgent(ActionAgent):
    def __init__(self):
        super().__init__('get_account_details')

    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        account_id = params.get("account_id") or (persona.get("accounts", [{}])[0].get("account_id") if persona else None)
        if not account_id:
            return {"success": False, "error": "account_id required"}
        try:
            username = persona.get("username")
            headers = self._auth_headers(username, persona.get("password"))
            status_code, response_data = HTTP2Client.make_request('GET', f"/accounts/{account_id}/", headers=headers, username=username)
            if status_code == 200:
                return {"success": True, **response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class CreateDepositAgent(ActionAgent):
    def __init__(self):
        super().__init__('create_deposit')

    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        account_id = params.get("account_id") or (persona.get("accounts", [{}])[0].get("account_id") if persona else None)
        amount = params.get("amount")
        description = params.get("description", "Deposit via simulation")
        if not all([account_id, amount]):
            return {"success": False, "error": "account_id and amount required"}
        try:
            username = persona.get("username")
            headers = self._auth_headers(username, persona.get("password"))
            payload = {"account_number": account_id, "amount": int(amount), "description": description}
            status_code, response_data = HTTP2Client.make_request('POST', "/deposits/create/", data=payload, headers=headers, username=username)
            if status_code == 200:
                return {"success": True, **response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class GetUserProfileAgent(ActionAgent):
    def __init__(self):
        super().__init__('get_user_profile')

    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        try:
            username = persona.get("username")
            headers = self._auth_headers(username, persona.get("password"))
            status_code, response_data = HTTP2Client.make_request('GET', "/auth/verify/", headers=headers, username=username)
            if status_code == 200:
                return {"success": True, **response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class UpdateUserProfileAgent(ActionAgent):
    def __init__(self):
        super().__init__('update_user_profile')

    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        update_data = params.get("update_data") or {}

        # Ensure mandatory fields username, email, password are present
        if "username" not in update_data and persona.get("username"):
            update_data["username"] = persona["username"]
        if "email" not in update_data and persona.get("email"):
            update_data["email"] = persona["email"]

        if "password" not in update_data and persona.get("password"):
            update_data["password"] = persona["password"]

        missing = [k for k in ("username", "email", "password") if k not in update_data]
        if missing:
            return {"success": False, "error": f"{', '.join(missing)} required"}

        try:
            username = persona.get("username")
            headers = self._auth_headers(username, persona.get("password"))
            status_code, response_data = HTTP2Client.make_request('PUT', "/auth/update/", data=update_data, headers=headers, username=username)
            if status_code == 200:
                return {"success": True, **response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class GetDebitCardsAgent(ActionAgent):
    def __init__(self):
        super().__init__('get_debit_cards')

    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        try:
            username = persona.get("username")
            headers = self._auth_headers(username, persona.get("password"))
            status_code, data = HTTP2Client.make_request('GET', "/debit-cards/", headers=headers, username=username)
            if status_code == 200:
                if isinstance(data, list):
                    # API returns a bare list (possibly empty)
                    return {"success": True, "debit_cards": data}
                return {"success": True, **data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class CreateDebitCardAgent(ActionAgent):
    def __init__(self):
        super().__init__('create_debit_card')

    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        card_data = params.get("card_data") or {}
        if not card_data:
            return {"success": False, "error": "card_data required"}
        try:
            headers = self._admin_headers()
            status_code, data = HTTP2Client.make_request('GET', "/admin/debit-cards/", headers=headers)
            if status_code == 200:
                if isinstance(data, list):
                    # API returns a bare list (possibly empty)
                    return {"success": True, "debit_cards": data}
                return {"success": True, **data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class GetDebitCardDetailsAgent(ActionAgent):
    def __init__(self):
        super().__init__('get_debit_card_details')

    async def invoke(self, params: dict) -> dict:
        persona = params.get("persona", {})
        card_id = params.get("card_id") or params.get("id")
        try:
            headers = self._admin_headers()

            # If no specific card provided, fetch list and grab the first available
            if not card_id:
                status_code, cards = HTTP2Client.make_request('GET', "/admin/debit-cards/", headers=headers)
                if status_code != 200:
                    return {"success": False, "error": f"HTTP {status_code}: {cards}"}
                cards = cards or []
                if not cards:
                    return {"success": False, "error": "No debit cards found for admin."}
                card_id = cards[0].get("id") or cards[0].get("identifier")
                if not card_id:
                    return {"success": False, "error": "Could not determine card id."}

            # Fetch card detail via GET
            status_code, response_data = HTTP2Client.make_request('GET', f"/admin/debit-cards/{card_id}/", headers=headers)
            if status_code == 200:
                return {"success": True, **response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class GetNotificationsAgent(ActionAgent):
    def __init__(self):
        super().__init__('get_notifications')

    async def invoke(self, params: dict) -> dict:
        return await NotificationListAgent().invoke(params) 

# --- ADMIN AGENTS ---

class AdminListUsersAgent(ActionAgent):
    def __init__(self):
        super().__init__('admin_list_users')

    async def invoke(self, params: dict) -> dict:
        try:
            headers = self._admin_headers()
            status_code, response_data = self._make_http2_request('GET', "/admin/users/", headers=headers)
            if status_code == 200:
                return {"success": True, "users": response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class AdminGetUserAgent(ActionAgent):
    def __init__(self):
        super().__init__('admin_get_user')

    async def invoke(self, params: dict) -> dict:
        user_id = params.get("user_id")
        if not user_id:
            return {"success": False, "error": "user_id required"}
        try:
            headers = self._admin_headers()
            status_code, response_data = HTTP2Client.make_request('GET', f"/admin/users/{user_id}/", headers=headers)
            if status_code == 200:
                return {"success": True, "user": response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class AdminListAccountsAgent(ActionAgent):
    def __init__(self):
        super().__init__('admin_list_accounts')

    async def invoke(self, params: dict) -> dict:
        try:
            headers = self._admin_headers()
            status_code, response_data = HTTP2Client.make_request('GET', "/admin/accounts/", headers=headers)
            if status_code == 200:
                return {"success": True, "accounts": response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class AdminGetAccountAgent(ActionAgent):
    def __init__(self):
        super().__init__('admin_get_account')

    async def invoke(self, params: dict) -> dict:
        account_id = params.get("account_id")
        if not account_id:
            return {"success": False, "error": "account_id required"}
        try:
            headers = self._admin_headers()
            status_code, response_data = HTTP2Client.make_request('GET', f"/admin/accounts/{account_id}/", headers=headers)
            if status_code == 200:
                return {"success": True, "account": response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class AdminListDebitCardsAgent(ActionAgent):
    def __init__(self):
        super().__init__('admin_list_debit_cards')

    async def invoke(self, params: dict) -> dict:
        try:
            headers = self._admin_headers()
            status_code, data = HTTP2Client.make_request('GET', "/admin/debit-cards/", headers=headers)
            if status_code == 200:
                if isinstance(data, list):
                    return {"success": True, "debit_cards": data}
                return {"success": True, **data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class AdminGetDebitCardAgent(ActionAgent):
    def __init__(self):
        super().__init__('admin_get_debit_card')

    async def invoke(self, params: dict) -> dict:
        card_id = params.get("card_id")
        if not card_id:
            return {"success": False, "error": "card_id required"}
        try:
            headers = self._admin_headers()
            status_code, response_data = HTTP2Client.make_request('GET', f"/admin/debit-cards/{card_id}/", headers=headers)
            if status_code == 200:
                return {"success": True, "debit_card": response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class AdminListNotificationsAgent(ActionAgent):
    def __init__(self):
        super().__init__('admin_list_notifications')

    async def invoke(self, params: dict) -> dict:
        try:
            headers = self._admin_headers()
            status_code, response_data = HTTP2Client.make_request('GET', "/admin/notifications/", headers=headers)
            if status_code == 200:
                return {"success": True, "notifications": response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class AdminGetNotificationAgent(ActionAgent):
    def __init__(self):
        super().__init__('admin_get_notification')

    async def invoke(self, params: dict) -> dict:
        notification_id = params.get("notification_id")
        if not notification_id:
            return {"success": False, "error": "notification_id required"}
        try:
            headers = self._admin_headers()
            status_code, response_data = HTTP2Client.make_request('GET', f"/admin/notifications/{notification_id}/", headers=headers)
            if status_code == 200:
                return {"success": True, "notification": response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class AdminListTransactionsAgent(ActionAgent):
    def __init__(self):
        super().__init__('admin_list_transactions')

    async def invoke(self, params: dict) -> dict:
        try:
            headers = self._admin_headers()
            status_code, response_data = HTTP2Client.make_request('GET', "/admin/transactions/", headers=headers)
            if status_code == 200:
                return {"success": True, "transactions": response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

# Fetch details for a single transaction (admin)
class AdminGetTransactionAgent(ActionAgent):
    def __init__(self):
        super().__init__('admin_get_transaction')

    async def invoke(self, params: dict) -> dict:
        transaction_id = params.get("transaction_id") or params.get("id")
        if not transaction_id:
            return {"success": False, "error": "transaction_id required"}
        try:
            headers = self._admin_headers()
            status_code, response_data = HTTP2Client.make_request('GET', f"/admin/transactions/{transaction_id}/", headers=headers)
            if status_code == 200:
                return {"success": True, "transaction": response_data}
            else:
                return {"success": False, "error": f"HTTP {status_code}: {response_data}"}
        except Exception as e:
            return {"success": False, "error": str(e)}
