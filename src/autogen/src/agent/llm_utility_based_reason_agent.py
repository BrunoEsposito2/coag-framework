import asyncio
from typing import Any, AsyncGenerator, Awaitable, Callable, List, Mapping, Sequence, Union

from autogen_core import CancellationToken
from autogen_core.models import SystemMessage
from autogen_agentchat.base import Response
from autogen_core.tools import BaseTool, Workbench
from autogen_core.model_context import ChatCompletionContext
from autogen_ext.models.openai import OpenAIChatCompletionClient 
from autogen_agentchat.messages import (
    BaseChatMessage,
    BaseAgentEvent,
    UserMessage,
    TextMessage,
)
from autogen_agentchat.state import BaseState
from pydantic import Field

from core.base import DELAY_SEC
from core.llm_driven import LLMDrivenAgent
from examples.vacuum_cleaner.common.api.HooverEnvironmentAPI import HooverEnvAPI
from ..prompts.v1.system_prompts import LLM_UTILITY_BASED_PROMPT_STRICT
from ..contexts.llm_utility_based_raw_data import LLMUtilityContextRawData

INIT_DELAY_SEC=3
MAX_TOOL_ITERATIONS = 1

class UtilityBasedAgentState(BaseState):
    """State for an assistant agent."""

    llm_context: Mapping[str, Any] = Field(default_factory=lambda: dict([("messages", [])]))
    type: str = Field(default="UtilityBasedAgentState")

class LLMUtilityBasedReasonVacuumCleaner(LLMDrivenAgent):

    def __init__(
            self, 
            name: str,
            api: HooverEnvAPI,
            context: LLMUtilityContextRawData,
            model_client: OpenAIChatCompletionClient,
            tools: List[BaseTool | Callable[..., Any] | Callable[..., Awaitable[Any]]],
            system_prompt: str = LLM_UTILITY_BASED_PROMPT_STRICT,
            execute_tools_in_parallel: bool = False,
            workbench: Workbench | Sequence[Workbench] | None = None,
            max_tool_iterations: int = MAX_TOOL_ITERATIONS,
            reflect_on_tool_use: bool = False,
            debug: bool = False,
    ):
        super().__init__(
            name=name, 
            description="A LLM-enhanced Utility-based Agent",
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
        self._api = api

    async def on_messages_stream(
        self,
        messages: Sequence[BaseChatMessage],
        cancellation_token: CancellationToken
    ) -> AsyncGenerator[Union[BaseAgentEvent, BaseChatMessage, Response], None]:
        """
        Utility-Based via LLM:
        1. Get the current status of the internal model 
        2. LLM reasoning about the state to decide action that maximizes expected utility
        3. Execute Action
        4. The internal model will automatically be updated
        """
        await asyncio.sleep(INIT_DELAY_SEC)

        llm_messages = self._system_prompt.copy()
        
        # Initial task
        if messages:
            llm_messages.append(messages[0].to_model_message())

        # Current status of the world 
        world_state = await self._model_context.get_messages()
        llm_messages.extend(world_state)  # A single UserMessage with the status

        self._debug_log(f"Messages provided to LLM \n", "INFO")
        debug_str = ""
        for msg in llm_messages:
            if isinstance(msg, UserMessage) or isinstance(msg, SystemMessage):
                debug_str += msg.content + "\n"
            else:
                debug_str += msg + "\n"
        self._debug_log(f"{debug_str}", "INFO")

        # LLM decides based on current status
        model_result = await self._model_client.create(
            messages=llm_messages,
            tools=self._tools,
            cancellation_token=cancellation_token
        )

        # NOTE: In examples/llm_utility_based_reasoning.py, LLM thoughts are enabled by config at the time of creation.
        # So, here the LLM decision process is tracked via its thoughts generated
        if hasattr(model_result, 'thought') and model_result.thought:
            self._debug_log(f"Model produced a thought: \n '{model_result.thought}'", "INFO")

        self._debug_log(f"Model answer is: \n {model_result.content}")
        await asyncio.sleep(5) # (DELAY_SEC)

        final_response = await self._process_model_result(
            model_result.content,
            cancellation_token
        )

        yield final_response

    async def save_state(self) -> Mapping[str, Any]:
        """Save API history state (optional - typically not used between episodes)."""
        self._debug_log("Saving agent state...", "INFO")
        context_state = await self._model_context.save_state()
        return {"context_state": context_state}
    
    async def load_state(self, state: Mapping[str, Any]) -> None:
        """Load API history state."""
        self._debug_log("Loading agent state...", "INFO")
        context_state = state.get("context_state", {})
        await self._model_context.load_state(context_state)