import asyncio
import json
from typing import Any, AsyncGenerator, Awaitable, Callable, List, Mapping, Sequence, Tuple, Union

from autogen_core import CancellationToken, FunctionCall
from autogen_core.models import SystemMessage, FunctionExecutionResult, FunctionExecutionResultMessage
from autogen_agentchat.base import Response
from autogen_core.tools import BaseTool
from autogen_ext.models.openai import OpenAIChatCompletionClient 
from autogen_agentchat.messages import (
    BaseChatMessage,
    BaseAgentEvent,
    UserMessage,
    TextMessage,
)
from autogen_agentchat.state import BaseState
from autogen_ext.memory.chromadb import ChromaDBVectorMemory, PersistentChromaDBVectorMemoryConfig
from pydantic import Field

from ...core.base import DELAY_SEC
from ...core.llm_driven import LLMDrivenAgent
from ....prompts.v1.system_prompts import DEFAULT_PROMPT
from ....contexts.coala_context import CoalaContext
from ....prompts.v1.coala_prompts import COALA_PROMPTS
from autogen_core.tools import FunctionTool

INIT_DELAY_SEC=3

class CoalaAgentState(BaseState):
    """State for Coala-inspired agent architecture."""

    llm_context: Mapping[str, Any] = Field(default_factory=lambda: dict([("messages", [])]))
    type: str = Field(default="CoalaAgentState")

class LLMDrivenCoalaAgent(LLMDrivenAgent):

    def __init__(
            self, 
            name: str,
            model_client: OpenAIChatCompletionClient,
            tools: List[BaseTool | Callable[..., Any] | Callable[..., Awaitable[Any]]],
            system_prompt: str = DEFAULT_PROMPT,
            debug: bool = False,
    ):
        self._init_long_term_memories()

        super().__init__(
            name=name, 
            description="A CoALA-inspired Agent Architecture",
            model_client=model_client,
            # init working memory passing LTMs references
            context=CoalaContext(
                        episodic_mem=self._episodic_memory,
                        semantic_mem=self._semantic_memory,
                        procedural_mem=self._procedural_memory,
                        debug=debug
                    ),
            tools=tools,
            system_prompt=system_prompt,
            debug=debug,
        )
        
        internal_tools=[
            FunctionTool(
                self._model_context.tool_update_semantic_memory,
                description="Stores general and important knowledge about the environment and the agent itself in semantic memory"
            ),
            FunctionTool(
                self._model_context.tool_update_procedural_memory,
                description="Update a procedure or rule in procedural memory to try to improve decision-making"
            ),
            FunctionTool(
                self._model_context.tool_update_episodic_memory,
                description="Stores summaries of specific and most important experiences that have been encountered in episodic memory"
            )
        ]
        # extend external tools with internal ones
        self._tools.extend(internal_tools)
        self._model_context.current_phase = "RETRIEVAL"

    def _init_long_term_memories(self):
        # Long-Term Memories
        self._episodic_memory = ChromaDBVectorMemory(
            config=PersistentChromaDBVectorMemoryConfig(
                collection_name="coala_episodic_mem",
                persistence_path="src/data/memory/coala/.coala_memory_db/episodic", # Save the vectors here
                k=5, # top 5 episodic memories
                score_threshold=0.4, # Minimum similarity score required
            )
        )
        
        self._semantic_memory = ChromaDBVectorMemory(
            config=PersistentChromaDBVectorMemoryConfig(
                collection_name="coala_semantic_mem",
                persistence_path="src/data/memory/coala/.coala_memory_db/semantic", # Save the vectors here
                k=5, # top 5 episodic memories
                score_threshold=0.4, # Minimum similarity score required
            )
        )
        self._procedural_memory = COALA_PROMPTS # Procedural memory: prompts that guide the decision-making cycle

    async def on_messages_stream(
        self, 
        messages: Sequence[BaseChatMessage], 
        cancellation_token: CancellationToken
    ) -> AsyncGenerator[Union[BaseAgentEvent, BaseChatMessage, Response], None]:
        await asyncio.sleep(INIT_DELAY_SEC)

        system_prompts = self._system_prompt.copy()

        # 1. MAIN DECISION-MAKING CYCLE 
        # This loop first performs Retrieval and Reasoning, and then each sub-phase of planning (Proposal, Evaluation, Selection)
        # until Selection returns an internal (LEARNING) or external (GROUNDING) action to be executed (Execution phase).
        while self._model_context.current_phase != "EXECUTION":
            phase = self._model_context.current_phase
            self._debug_log("=" * 60, "INFO")
            self._debug_log(f"Start of Phase {phase}", "INFO")
            self._debug_log("=" * 60, "INFO")

            # takes the prompt with all context data for the current phase
            working_memory = await self._model_context.get_messages()
            current_llm_messages = system_prompts + working_memory

            self._debug_log("=" * 60, "INFO")
            self._debug_log(f"Information provided to LLM for {phase} \n", "INFO")
            self._debug_log("=" * 60, "INFO")
            debug_str = ""
            for msg in current_llm_messages:
                if isinstance(msg, UserMessage) or isinstance(msg, SystemMessage):
                    debug_str += msg.content + "\n"
                else:
                    debug_str += msg + "\n"
            self._debug_log(f"{debug_str}", "INFO")
            
            if "RETRIEVAL" not in phase:
                # LLM call without tools
                model_result = await self._model_client.create(
                    messages=current_llm_messages,
                    tool_choice="none",
                    cancellation_token=cancellation_token,
                    # initialize with {"format": "json"} when use ollama cloud model provider
                    extra_create_args={"response_format": {"type": "json_object"}} if phase in ["PROPOSAL", "EVALUATION", "SELECTION"] else {} 
                )
        
                # Send the result to the context, which will update the WM and advance the phase
                await self._model_context.add_message(model_result)
                
                if hasattr(model_result, 'thought') and model_result.thought:
                    self._debug_log("=" * 60, "INFO")
                    self._debug_log(f"Model produced a thought: \n '{model_result.thought}'", "INFO")
                    self._debug_log("=" * 60, "INFO")

                self._debug_log("=" * 60, "INFO")
                self._debug_log(f"Model {phase} answer is: \n {model_result.content}")
                self._debug_log("=" * 60, "INFO")

            await asyncio.sleep(DELAY_SEC)


        # 2. EXECUTION PHASE (External or Internal Action)
        # action_to_run = self._model_context.selected_action

        # if not action_to_run:
        #     self._debug_log("No actions selected for execution", "WARNING")
        #     yield Response(chat_message=TextMessage(content="Reflecting...", source=self.name))
        #     return
        
        self._debug_log("=" * 60, "INFO")
        self._debug_log(f"Start of EXECUTION phase: {self._model_context.selected_action['action_name']}", "INFO")
        self._debug_log("=" * 60, "INFO")
        
        # takes the prompt with all context data for the current phase
        working_memory = await self._model_context.get_messages()
        current_llm_messages = system_prompts + working_memory

        await asyncio.sleep(DELAY_SEC)
        
        # LLM call with all tools for internal or external actions
        model_result = await self._model_client.create(
            messages=current_llm_messages,
            tools=self._tools,
            cancellation_token=cancellation_token
        )

        # action execution and context update
        response = await self._process_model_result(
            response_content=model_result.content,
            cancellation_token=cancellation_token
        )
        
        self._debug_log(f"Tool Calls executed and their results: {response}", "DEBUG")

        # Reset for the next cycle, returning to the retrieval/reasoning phase
        self._model_context.current_phase = "RETRIEVAL"
        self.proposed_actions = []
        self.evaluated_actions = []
        self.selected_action = None
        
        yield response

    async def _process_model_result(
        self, 
        response_content: list, 
        cancellation_token: CancellationToken
    ) -> Response:
        """Process the response content from the model"""

        self._debug_log(f"EXECUTION phase requested tool", "INFO")
        
        function_call = response_content
        executed_calls_and_results: List[Tuple[FunctionCall, FunctionExecutionResult]] = []
        inner_messages: List[BaseAgentEvent | BaseChatMessage] = []

        self._debug_log(f"Starting tool execution...", "INFO")

        # Execute function calls 
        func_call_results = await self._execute_calls_sequential(
            function_calls=function_call, 
            cancellation_token=cancellation_token,
        )
        executed_calls_and_results.extend(func_call_results)

        self._debug_log(f"Tool executed", "INFO")

        iteration_results = [result for _, result in func_call_results]
        # update context data with function call results
        await self._model_context.add_message(FunctionExecutionResultMessage(content=iteration_results))
        
        for func, res in executed_calls_and_results:
            self._model_context.log_to_raw_episode_buffer(func, res)

        await asyncio.sleep(DELAY_SEC) # slow down the execution for LLM API calls

        self._debug_log(f"Summarising Response after using tools...")
        
        result_msg = self._summarize_tool_use(
            executed_calls_and_results=executed_calls_and_results,
            agent_name=self.name,
        )
        self._debug_log(f"Summary of Response completed.")    
        return Response(
            chat_message=result_msg,
            inner_messages=inner_messages
        )

    async def save_state(self) -> Mapping[str, Any]:
        """Save state"""
        self._debug_log("=" * 60, "INFO")
        self._debug_log("Saving agent state...", "INFO")
        self._debug_log("=" * 60, "INFO")
        context_state = await self._model_context.save_state()
        return {"context_state": context_state}

    async def load_state(self, state: Mapping[str, Any]) -> None:
        """Load state."""
        self._debug_log("=" * 60, "INFO")
        self._debug_log("Loading agent state...", "INFO")
        self._debug_log("=" * 60, "INFO")
        context_state = state.get("context_state", {})
        await self._model_context.load_state(context_state)