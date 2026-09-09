import asyncio
import json
import os
from datetime import datetime
import socket
import httpx
from dotenv import load_dotenv

load_dotenv()

# Configuration
BASE_URL = os.getenv("VIRTUAL_BANK_API_URL", "https://api-localhost:444")
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")

# Get current IP address
try:
    hostname = socket.gethostname()
    ip_address = socket.gethostbyname(hostname)
except Exception:
    ip_address = None

async def bootstrap():
    print(f"--- Bootstrapping Accounts (Async HTTP/2) ---")
    print(f"Target API: {BASE_URL}")
    print(f"Admin User: {ADMIN_USERNAME}")

    # Use a single session for connection pooling with HTTP/2 enabled
    async with httpx.AsyncClient(base_url=BASE_URL, http2=True, verify=False, timeout=60.0) as client:
        
        # 1. Authenticate as Admin
        print("\n[1/5] Authenticating as Admin...")
        try:
            resp = await client.post("/auth/login/", json={
                "username": ADMIN_USERNAME,
                "password": ADMIN_PASSWORD
            })
            resp.raise_for_status()
            admin_token = resp.json().get("access")
            if not admin_token:
                 print("CRITICAL: No access token returned for admin.")
                 return
            
            admin_headers = {"Authorization": f"Bearer {admin_token}"}
            print(" Admin login successful.")
        except Exception as e:
            print(f"CRITICAL: Admin login failed: {e}")
            return

        # 2. Cleanup Existing Users
        print("\n[2/5] Cleaning up existing users...")
        try:
            resp = await client.get("/admin/users/", headers=admin_headers)
            if resp.status_code == 200:
                users = resp.json()
                for user_obj in users:
                    username = user_obj.get("username")
                    if username not in ["adminuser"]:
                        print(f"  - Deleting user: {username} (ID: {user_obj['id']})")
                        del_resp = await client.delete(f"/admin/users/{user_obj['id']}/", headers=admin_headers)
                        if del_resp.status_code == 204:
                            print(f"     Deleted.")
                        else:
                            print(f"     Failed: {del_resp.status_code}")
            else:
                 print(f"Warning: Could not list users. Status: {resp.status_code}")
        except Exception as e:
            print(f"Error cleaning up users: {e}")

        # 3. List Remaining State
        print("\n[3/5] Current System State:")
        try:
            resp = await client.get("/admin/users/", headers=admin_headers)
            if resp.status_code == 200:
                remaining_users = resp.json()
                print(f"Found {len(remaining_users)} users remaining.")
                
                # Fetch all accounts once to avoid N+1
                acc_resp = await client.get("/admin/accounts/", headers=admin_headers)
                all_accounts = acc_resp.json() if acc_resp.status_code == 200 else []
                
                for user_obj in remaining_users:
                    print(f"  • {user_obj['username']} (ID: {user_obj['id']})")
                    user_accs = [a for a in all_accounts if a.get("user", {}).get("id") == user_obj["id"]]
                    for acc in user_accs:
                         print(f"    - Acc: {acc.get('number')} | {acc.get('account_type')} | ${acc.get('balance')}")
            else:
                print("Could not retrieve user list.")
        except Exception as e:
            print(f"Error listing state: {e}")

        # 4. Bootstrap New Users/Accounts
        print("\n[4/5] Creating Users and Accounts from Profile Config...")

        try:
            with open("config/agent_profiles.json") as f:
                agents = json.load(f)
        except FileNotFoundError:
            print(" Error: config/agent_profiles.json not found.")
            return

        bootstrapped_accounts = []
        stats = {"users_created": 0, "accounts_created": 0, "failures": 0}

        for agent in agents:#[:50]:
            username = agent["username"]
            print(f"\nProcessing User: {username}")

            user_data = {
                "username": username,
                "password": agent["password"],
                "email": agent.get("email",""),
                "first_name": agent.get("first_name", ""),
                "last_name": agent.get("last_name", ""),
                "address": agent.get("address"),
                "city": agent.get("city"),
                "state": agent.get("state"),
                "country": agent.get("country"),
                "date_of_birth": agent.get("date_of_birth"),
                "phone_number": agent.get("phone_number"),
                "ip_address": ip_address,
                "date_joined": datetime.now().isoformat(),
            }

            # Register
            try:
                r_resp = await client.post("/auth/register/", json=user_data, headers=admin_headers)
                if r_resp.status_code not in [200, 201]:
                     # Ignore "already exists" errors if we failed to delete
                     if "already exists" not in r_resp.text:
                         print(f"   Registration failed: {r_resp.status_code} - {r_resp.text}")
                         stats["failures"] += 1
                         continue
                     else:
                         print(f"   User already exists.")
                else:
                    print(f"   Registered.")
                    stats["users_created"] += 1
            except Exception as e:
                print(f"   Registration error: {e}")
                stats["failures"] += 1
                continue

            # Login as User
            try:
                l_resp = await client.post("/auth/login/", json={
                    "username": username,
                    "password": agent["password"]
                })
                if l_resp.status_code != 200:
                    print(f"   Login failed for {username}: {l_resp.text}")
                    stats["failures"] += 1
                    continue
                
                user_token = l_resp.json().get("access")
                user_headers = {"Authorization": f"Bearer {user_token}"}
            except Exception as e:
                print(f"   Login error: {e}")
                continue

            # Create Accounts
            accounts_to_create = agent.get("accounts", [])[:10]
            if not accounts_to_create:
                print("   No accounts defined.")

            for account_profile in accounts_to_create:
                account_data = {
                    "name": f"{agent['name']}'s {account_profile.get('account_type', 'Default')} Account",
                    "account_type": account_profile.get("account_type", "SAVINGS"),
                    "balance": str(account_profile.get("balance", "0.00")),
                    "currency": account_profile.get("currency", "USD")
                }
                
                try:
                    a_resp = await client.post("/accounts/create/", json=account_data, headers=user_headers)
                    if a_resp.status_code in [200, 201]:
                        print(f"   Created {account_profile.get('account_type')} account.")
                        stats["accounts_created"] += 1
                    else:
                        print(f"   Account creation failed: {a_resp.status_code} - {a_resp.text}")
                except Exception as e:
                    print(f"   Account creation error: {e}")

            # Fetch Real Account Details
            try:
                acc_resp = await client.get("/accounts/", headers=user_headers)
                accounts_list = []
                if acc_resp.status_code == 200:
                    accounts_list_raw = acc_resp.json()
                    for acc in accounts_list_raw:
                        if acc.get("user", {}).get("username") == username:
                            accounts_list.append({
                                "account_id": acc["number"],
                                "account_type": acc["account_type"],
                                "currency": acc["currency"],
                                "balance": float(acc["balance"])
                            })
            except Exception as e:
                print(f"   Error fetching accounts: {e}")
                accounts_list = []

            agent_copy = dict(agent)
            agent_copy["accounts"] = accounts_list
            bootstrapped_accounts.append(agent_copy)

        # 5. Save & Summary
        print("\n[5/5] Saving Bootstrap Config...")
        with open("config/accounts_bootstrapped.json", "w") as outf:
            json.dump(bootstrapped_accounts, outf, indent=2)

        print("\n=== Bootstrap Complete ===")
        print(f"Users Created: {stats['users_created']}")
        print(f"Accounts Created: {stats['accounts_created']}")
        print(f"Failures: {stats['failures']}")
        print("Config saved to config/accounts_bootstrapped.json")

if __name__ == "__main__":
    asyncio.run(bootstrap())
