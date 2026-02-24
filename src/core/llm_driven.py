from __future__ import annotations

from abc import abstractmethod

from typing import Any, AsyncGenerator, Awaitable, Callable, List, Sequence, Union

from autogen_core import CancellationToken
from autogen_agentchat.base import Response
from autogen_core.tools import BaseTool, Workbench
from autogen_core.model_context import ChatCompletionContext
from autogen_ext.models.openai import OpenAIChatCompletionClient 
from autogen_agentchat.messages import (
    BaseChatMessage,
    BaseAgentEvent,
)

from .base import AbstractToolAgent

class LLMDrivenAgent(AbstractToolAgent):
    """
    A LLM-based agent that autonomously decides and acts using tools via LLM. 

    Args:
        name: Name of the agent
        description: Description of the agent
        context: Context of the agent 
        model_client: Language model client for generating responses
        tools: List of tools or functions the agent can use
        system_prompt: System prompt to guide the agent's behavior
        execute_tools_in_parallel: Whether to execute tools in parallel
        workbench: Workbench or list of workbenches for tool management
        max_tool_iterations: Maximum number of tool executions per turn

        .. note:: 
            if `workbench` is provided, tools cannot be passed directly and vice versa.

            When `execute_tools_in_parallel` is True, the used model must support multiple function calling 
            per answer as well.

            `execute_tools_in_parallel` is useful when the agent needs to call multiple tools in a single turn
            and you want to speed up the execution by running them concurrently.
            For instance, the agent has to get data from multiple APIs (e.g. weather, news, stock prices, etc.)
            and aggregate the results in a single response. In this case, parallel execution can be much faster
            then sequential execution.

            `max_tool_iterations` is useful when the agent needs to work on previous tool results in the same turn,
            so each step depends strictly on the previous one (for example, Plan → Execute → Check → Correct).
            For instance, the agent must call one or more tools to obtain certain data, then process the data obtained 
            with one or more tools, and finally generate a response based on the processed data.
            **Scenario:
            1. Model calls get_weather(location) tool to get weather data
            2. Model gets the 'it's raining' result and calls get_traffic(location) tool to get traffic data
            3. Model gets the 'heavy traffic' result and calls calculate_route(location) tool to get best route
            4. Model generates a response based on the weather, traffic and route data
            In this case, the agent needs to be able to call tools multiple times in the same turn.

    """

    def __init__(
        self,
        name: str,
        description: str,
        context: ChatCompletionContext,
        model_client: OpenAIChatCompletionClient,
        tools: List[BaseTool | Callable[..., Any] | Callable[..., Awaitable[Any]]],
        system_prompt: str = """You are a helpful AI assistant. You have access to tools. 
                                Use them when necessary to answer the user's request. 
                                Reply with TERMINATE when the task is done.""",
        execute_tools_in_parallel: bool = False,
        workbench: Workbench | Sequence[Workbench] | None = None,
        max_tool_iterations: int = 1,
        reflect_on_tool_use: bool = False,
        debug: bool = False,
    ):
        super().__init__(
            name=name, 
            description=description,
            context=context,
            model_client=model_client,
            tools=tools,
            system_prompt=system_prompt,
            execute_tools_in_parallel=execute_tools_in_parallel,
            workbench=workbench,
            max_tool_iterations=max_tool_iterations,
            reflect_on_tool_use=reflect_on_tool_use,
            debug=debug,
        )
        
    @abstractmethod
    async def on_messages_stream(
        self, 
        messages: Sequence[BaseChatMessage], 
        cancellation_token: CancellationToken
    ) -> AsyncGenerator[Union[BaseAgentEvent, BaseChatMessage, Response], None]:
        """
        Main logic of the agent - to be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement on_messages_stream")

    async def _prepare_llm_messages(self, all_prev_messages: List) -> List:
        return self._system_prompt + all_prev_messages