import os
from dotenv import load_dotenv
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Load environment variables
load_dotenv("config/.env")

# Model configuration constants
DEFAULT_MODEL = "gemini-2.5-flash" # gemini model able to get multiple function call per result
# DEFAULT_MODEL = "gemini-2.5-pro" # other gemini model able to get multiple function call per result

def get_model_client_parallel() -> OpenAIChatCompletionClient:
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
        },
        # parallel_tool_calls=False, # useful to declar if you want your DEFAULT_MODEL 
                                     # to get only a single function call per result
        # NOTE: 
        # "parallel_tool_calls" assumes that the model is configurable for parallel tool calls. 
        # WARNING**: it may not work properly with models other than OpenAI 
    )


"""
Example of alternative model configuration for parallel tool calls using
openai-compatible configuration parameters with Ollama serving.
"""
# def get_model_client_parallel() -> OpenAIChatCompletionClient:
#     """
#     Create and return configured model client.
#     """
#     return OpenAIChatCompletionClient(
#             model="qwen3-coder:480b-cloud",
#             base_url="http://127.0.0.1:11434/v1",
#             api_key="",
#             #api_key=os.getenv("API_KEY"),
#             model_info={
#                 "function_calling": True,
#                 "json_output": True,
#                 "vision": False,
#                 "family": "unknown",
#                 "structured_output": False
#             },
#             parallel_tool_calls=True,
#         )
