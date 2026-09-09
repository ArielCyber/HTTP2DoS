"""
Centralized logging utilities for clean, structured simulation logs.
"""
from datetime import datetime
from typing import Dict, List, Optional

class SimulationLogger:
    """Clean, structured logging for the banking simulation."""
    
    @staticmethod
    def simulation_tick(datetime_str: str):
        """Log the start of a new simulation tick."""
        print("\n" + "="*80)
        print(f"🕐 SIMULATION TICK: {datetime_str}")
        print("="*80)
    
    @staticmethod
    def scheduler_summary(users_to_activate: List[str], total_users: int, humanity_score: int):
        """Log scheduler activation summary."""
        activation_rate = len(users_to_activate) / total_users * 100 if total_users > 0 else 0
        print(f"\n📊 SCHEDULER DECISION (Humanity Score: {humanity_score})")
        print(f"   ├─ Total Users: {total_users}")
        print(f"   ├─ Activated: {len(users_to_activate)} ({activation_rate:.1f}%)")
        print(f"   └─ Inactive: {total_users - len(users_to_activate)}")
    
    @staticmethod
    def user_activation(username: str, reason: str, is_activated: bool = True):
        """Log individual user activation/rejection with reason."""
        if is_activated:
            status = " ACTIVATED" if is_activated else " REJECTED"
            icon = "🎯" if is_activated else "💤"
            print(f"   {icon} {username}: {status}")
            print(f"      └─ Reason: {reason}")
    
    @staticmethod
    def user_session_start(username: str, persona_summary: str = ""):
        """Log the start of a user's session."""
        print(f"\n{'='*20} 👤 USER SESSION: {username} {'='*20}")
        if persona_summary:
            print(f"   Profile: {persona_summary}")
    
    @staticmethod
    def action_decision(username: str, action: str, reasoning: str = ""):
        """Log ProxyAgent action decision."""
        print(f"\n🧠 DECISION: {username} → {action}")
        if reasoning:
            print(f"   └─ Reasoning: {reasoning}")
    
    @staticmethod
    def action_execution(username: str, action: str, step_num: int = 1, total_steps: int = 1):
        """Log action execution step."""
        progress = f"({step_num}/{total_steps})" if total_steps > 1 else ""
        print(f"⚙️  EXECUTING: {username} {progress} {action}")
    
    @staticmethod
    def action_result(username: str, action: str, success: bool, message: str = "", details: Dict = None):
        """Log action execution result."""
        status = " SUCCESS" if success else " FAILED"
        print(f"📋 RESULT: {username} {action} → {status}")
        if message:
            print(f"   └─ {message}")
        if details and isinstance(details, dict):
            for key, value in details.items():
                print(f"      • {key}: {value}")
    
    @staticmethod
    def session_end(username: str, total_actions: int, session_duration: str = ""):
        """Log the end of a user's session."""
        print(f"🏁 SESSION END: {username} (Actions: {total_actions}) {session_duration}")
        print(f"{'='*60}")
    
    @staticmethod
    def error(context: str, error_message: str, username: str = ""):
        """Log errors with context."""
        user_info = f" [{username}]" if username else ""
        print(f" ERROR{user_info}: {context}")
        print(f"   └─ {error_message}")
    
    @staticmethod
    def auth_flow(username: str, step: str, status: str = ""):
        """Log authentication flow steps."""
        print(f"🔐 AUTH: {username} → {step} {status}")
    
    @staticmethod
    def api_request(username: str, method: str, endpoint: str, status_code: int, protocol: str = "HTTP/2"):
        """Log API requests with protocol information."""
        status_icon = "" if status_code < 400 else ""
        print(f"🌐 API: {username} {status_icon} {method} {endpoint} ({status_code}) via {protocol}")
    
    @staticmethod
    def balance_change(username: str, old_balance: float, new_balance: float, change_reason: str = ""):
        """Log balance changes."""
        change = new_balance - old_balance
        change_icon = "📈" if change > 0 else "📉" if change < 0 else "➡️"
        change_str = f"{change:+.2f}" if change != 0 else "0.00"
        print(f"💰 BALANCE: {username} {change_icon} ${old_balance:.2f} → ${new_balance:.2f} ({change_str})")
        if change_reason:
            print(f"   └─ {change_reason}")
    
    @staticmethod
    def separator(title: str = ""):
        """Log a visual separator."""
        if title:
            print(f"\n{'─'*20} {title} {'─'*20}")
        else:
            print("─" * 60)
