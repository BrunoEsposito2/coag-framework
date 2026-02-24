import os
from dotenv import load_dotenv
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelFamily

# Load environment variables
load_dotenv("config/.env")

# Model configuration constants
DEFAULT_MODEL = "gemini-2.5-flash-lite"

def get_model_client() -> OpenAIChatCompletionClient:
    """
    Create and return configured model client.
    """
    return OpenAIChatCompletionClient(
        model=DEFAULT_MODEL,
        api_key=os.getenv("API_KEY"),
        model_info={
            "function_calling": True,
            "json_output": True,
            "vision": False,
            "family": "unknown",
            "structured_output": False,
            "multiple_system_messages": True, # allows to send to the model multiple AutoGen SystemMessage
        },
    )

def get_think_model_client() -> OpenAIChatCompletionClient:
    """
    Create and return configured model client.
    """
    return OpenAIChatCompletionClient(
        model=DEFAULT_MODEL,
        api_key=os.getenv("API_KEY"),
        model_info={
            "function_calling": True,
            "json_output": True,
            "vision": False,
            "family": "unknown",
            "structured_output": False,
            "multiple_system_messages": True, # allows to send to the model multiple AutoGen SystemMessage
            
            "thinkingBudget": -1 # enable thinking mode of gemini models
        },
    )
