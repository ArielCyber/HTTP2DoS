from .base_agent import BaseAgent

class CoordinatorAgent(BaseAgent):
    """
    The coordinator agent orchestrates the multi-agent simulation.
    It decides which user agent should act next in a round-robin fashion.
    """
    def __init__(self, user_agents):
        self.user_agents = user_agents
        # No persona needed for the coordinator
        super().__init__(persona={})

    def __call__(self, state):
        """
        Determines the next user agent to run.
        """
        # On the first turn, the index isn't in the state, so we start at 0.
        # On subsequent turns, we increment the index, looping back to the start.
        current_user_index = (state.get("current_user_index", -1) + 1) % len(self.user_agents)
        
        # Get the user agent for the current turn.
        next_user_agent_node = self.user_agents[current_user_index].username
        
        print(f"--- Coordinator: Handing off to {next_user_agent_node} (Turn {current_user_index + 1}) ---")

        # Update the state with the new index and the name of the next node to run.
        return {
            "current_user_index": current_user_index,
            "next_agent_to_invoke": next_user_agent_node,
        } 