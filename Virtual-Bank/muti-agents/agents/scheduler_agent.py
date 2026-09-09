from langchain_openai import ChatOpenAI
import json
import re
from datetime import datetime
import os

class SchedulerAgent:
    """
    An intelligent, real-time scheduler that uses rich persona details, including
    family relationships, to decide which users should be activated.
    """
    def __init__(self, humanity_score: int = 5):
        """Create a SchedulerAgent.

        humanity_score ranges from 1 (bot-like, many actions) to 10 (very human, few actions).
        The score influences how selective the agent is when choosing users to activate.
        """
        self.humanity_score = max(1, min(humanity_score, 10))
        # Raise temperature a bit for lower humanity to make decisions more erratic / frequent
        temp = 0.8 + (1 - self.humanity_score / 10) * 0.4
        
        # Scheduler needs high reasoning capabilities
        scheduler_model = os.getenv("SCHEDULER_MODEL_NAME", "gpt-4o") 
        self.llm = ChatOpenAI(temperature=temp, model=scheduler_model)

    def select_users_for_turn(self, current_datetime_str, all_user_states):
        """
        Uses an LLM to decide which users should act at the current moment.
        """
        current_datetime = datetime.fromisoformat(current_datetime_str.replace(" ", "T"))
        current_day_of_week = current_datetime.strftime('%A')

        user_summary = []
        for username, state in all_user_states.items():
            persona = state.get("persona", {})
            last_action_time_str = state["transaction_history"][-1]["datetime"] if state["transaction_history"] else "Never"
            time_since_last_action = "N/A"
            if last_action_time_str != "Never":
                last_action_time = datetime.fromisoformat(last_action_time_str.replace(" ", "T"))
                time_since_last_action = str(current_datetime - last_action_time)

            user_summary.append({
                "username": username,
                "narrative": persona.get("narrative"),
                "monthly_income": persona.get("monthly_income"),
                "family_member": persona.get("family_member"), # Include family relationship
                "time_since_last_action": time_since_last_action
            })

        prompt = f"""
 You are a highly realistic scheduler for a multi-agent banking simulation.
 Your goal is to activate users only when it feels authentic.

 Humanity parameter (1-10): {self.humanity_score}
 • 1 = low humanity – frequent actions acceptable
 • 10 = high humanity – be very selective; most people act rarely

 Current date and time: {current_datetime_str} ({current_day_of_week}).

 Here are the individuals you are monitoring:
{json.dumps(user_summary, indent=2)}

Analyze each person's narrative, income, and relationships. Who has a genuine reason to act RIGHT NOW?

Consider these deep factors (weight them stronger when humanity_score is high):
- Payday Proximity: Is it someone's payday?
- Family Relationships: Do two related users have a reason to interact? (e.g., one might send money to the other). Activating them in the same turn increases the chance of this.
- Narrative Cues: Does their story suggest certain behaviors?
- Inactivity: Has it been a long time since they've logged in?
- Current Time Context: Does the time of day/week align with their behavior patterns?

Realism is key. Most people do not interact with their bank daily. It is perfectly normal for NO ONE to be active. Be highly selective.
When humanity_score is low (1-3), be more permissive - regular banking activities like checking balances, viewing transactions, or managing accounts and debit cards are common and acceptable.

IMPORTANT: For each activated user, provide a SPECIFIC, DETAILED reason explaining exactly WHY they need to use their bank account right now. Include details from their narrative, financial situation, family relationships, or timing. Be precise and compelling.

Return a JSON object with three keys (the higher the humanity_score the smaller the list should generally be):
{{
  "users_to_activate": ["sophia4508d933", "liam2740af6b"],
  "activation_reasons": {{
    "sophia4508d933": "Elementary teacher - Friday evening after school, likely checking weekend budget and paying bills. Her narrative suggests responsibility with finances.",
    "liam2740af6b": "College student and sophia's son - Friday evening, might need money for weekend activities or just received allowance from mother."
  }},
  "rejection_reasons": {{
    "maya_bbde1ddc": "Marketing executive - no pressing financial events, recently active, well-established routine doesn't suggest urgent banking needs.",
    "ethan_e2b1a3d4": "Software developer - completed recent transactions, no family dependencies or urgent financial obligations at this time."
  }}
}}

Your JSON response:
"""
        response = self.llm.invoke(prompt)
        try:
            match = re.search(r'\{.*\}', response.content, re.DOTALL)
            if match:
                decision = json.loads(match.group(0))
                users = decision.get("users_to_activate", [])
                activation_reasons = decision.get("activation_reasons", {})
                rejection_reasons = decision.get("rejection_reasons", {})
                
                # Debug: Log what the LLM actually returned
                if users:
                    print(f"[Scheduler] LLM activated {len(users)} users with detailed reasoning:")
                    for user in users:
                        reason = activation_reasons.get(user, "No reason provided")
                        print(f"  • {user}: {reason}")
                
                # Fallback deterministic/random activation if LLM returns none
                if not users and self.humanity_score < 10:
                    import random
                    activation_prob = (11 - self.humanity_score) / 10  # 0.9 .. 0.1
                    fallback_users = [
                        uname for uname in all_user_states.keys()
                        if random.random() < activation_prob
                    ]
                    # Ensure at least one user when humanity very low
                    if not fallback_users and activation_prob > 0.5:
                        fallback_users = [random.choice(list(all_user_states.keys()))]
                    # Avoid flooding: cap to 30% of users
                    cap = max(1, int(len(all_user_states) * 0.3))
                    fallback_users = fallback_users[:cap]
                    if fallback_users:
                        users = fallback_users
                        # Generate fallback reasons
                        for user in fallback_users:
                            activation_reasons[user] = f"Fallback activation (humanity_score={self.humanity_score})"
                        print(f"[Scheduler] Fallback activated {len(users)} user(s) due to humanity_score={self.humanity_score}")
                
                return users, activation_reasons, rejection_reasons
        except (json.JSONDecodeError, AttributeError) as e:
            print(f"Error parsing SchedulerAgent response: {e}\nResponse was: {response.content}")
        
        return [], {}, {} 