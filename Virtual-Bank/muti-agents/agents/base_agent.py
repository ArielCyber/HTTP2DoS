from langchain_core.runnables import Runnable
from langchain_core.messages import BaseMessage
from agents.db import log_action_to_db

class BaseAgent(Runnable):
    def __init__(self, persona: dict):
        self.persona = persona
        self.memory = []

    def log_action(self, action_data):
        log_action_to_db(action_data)

    def invoke(self, input: dict, config=None):
        # To be implemented by subclasses
        raise NotImplementedError 