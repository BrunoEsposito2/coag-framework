import os
from dotenv import load_dotenv
from autogen_core.models import ModelFamily
from autogen_ext.models.ollama import OllamaChatCompletionClient

# Load environment variables
load_dotenv("config/.env")

# Model configuration constants
DEFAULT_MODEL = "gpt-oss:120b-cloud" # "gemma3:4b"

def get_openai_model_via_ollama() -> OllamaChatCompletionClient:
    """
    Create and return configured model client.
    """
    return OllamaChatCompletionClient(
        model=DEFAULT_MODEL,
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "family": ModelFamily.GPT_4O,
            "structured_output": False,
        },
        parallel_tool_calls=True, # gpt-oss family don't support parallel tool calls
    )
