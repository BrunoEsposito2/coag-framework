from __future__ import annotations

from abc import abstractmethod
import asyncio
import json
import logging

from typing import Any, AsyncGenerator, Awaitable, Callable, List, Optional, Sequence, Tuple, Union
import uuid
import warnings

from autogen_core import CancellationToken, FunctionCall
from autogen_agentchat.base import Response
from autogen_core.models import (
    FunctionExecutionResult,
    SystemMessage,
    CreateResult,
    AssistantMessage,
    FunctionExecutionResultMessage,    
)
from autogen_core.tools import BaseTool, FunctionTool, ToolResult, Workbench, StaticStreamWorkbench
from autogen_core.model_context import ChatCompletionContext, UnboundedChatCompletionContext
from autogen_ext.models.openai import OpenAIChatCompletionClient 

from autogen_agentchat.agents import BaseChatAgent
from autogen_agentchat.messages import (
    BaseChatMessage,
    TextMessage,
    ToolCallSummaryMessage,
    BaseAgentEvent,
    ThoughtEvent,
    UserMessage,
)

from utils.debuggable import Debuggable

DELAY_SEC = 2

class AbstractToolAgent(BaseChatAgent, Debuggable):
    """
    An abstract tool-enabled agent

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
            if `workbench` is provided, tools cannot be passed directly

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
        BaseChatAgent.__init__(self, name=name, description=description)

        self._setup_debug(
            module_name=self.__class__.__module__,
            class_name=self.__class__.__name__,
            instance_name=name,
            debug=debug,
        )

        self._model_client = model_client
        self._system_prompt = [SystemMessage(content=system_prompt)]

        self._parallel_tool_exec = execute_tools_in_parallel

        if context is not None:
            self._model_context = context
        else:
            self._model_context = UnboundedChatCompletionContext()

        # Convert all functions into FunctionTool objects
        self._tools: List[BaseTool[Any, Any]] = []
        if tools is not None:
            if model_client.model_info["function_calling"] is False:
                raise ValueError("The model does not support function calling.")
            for tool in tools:
                if isinstance(tool, BaseTool):
                    self._tools.append(tool)
                elif callable(tool):
                    if hasattr(tool, "__doc__") and tool.__doc__ is not None:
                        description = tool.__doc__
                    else:
                        description = ""
                    self._tools.append(FunctionTool(tool, description=description))
                else:
                    raise ValueError(f"Unsupported tool type: {type(tool)}")
            
        # Check if tool names are unique
        tool_names = [tool.name for tool in self._tools]
        if len(tool_names) != len(set(tool_names)):
            raise ValueError(f"Tool names must be unique: {tool_names}")
        
        if workbench is not None:
            if self._tools:
                raise ValueError("Tools cannot be used with a workbench.")
            if isinstance(workbench, Sequence):
                self._workbench = workbench
            else:
                self._workbench = [workbench]
        else:
            self._workbench = [StaticStreamWorkbench(self._tools)]

        # Tool call loop
        self._max_tool_iterations = max_tool_iterations
        if self._max_tool_iterations < 1:
            raise ValueError(
                f"Maximum number of tool iterations must be greater than or equal to 1, got {max_tool_iterations}"
            )
        
        self._reflect_on_tool_use = reflect_on_tool_use

    @property
    def produced_message_types(self) -> Sequence[type[BaseChatMessage]]:
        """The types of messages this agent can produce"""
        return [TextMessage, ToolCallSummaryMessage]

    async def _percept(self) -> Union[UserMessage, dict]:
        """Percept method to be implemented by subclasses if needed"""
        return UserMessage(content="")

    async def on_reset(self, cancellation_token: CancellationToken) -> None:
        """Resets its context"""
        await self._model_context.clear()

    async def on_messages(
        self,
        messages: Sequence[BaseChatMessage],
        cancellation_token: CancellationToken,
    ) -> Response:
        """Process incoming messages and generate a response."""
        async for message in self.on_messages_stream(messages, cancellation_token):
            if isinstance(message, Response):
                return message
        raise AssertionError("The stream should have returned the final result")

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

    async def _process_model_result(
            self, 
            response_content: str | list, 
            cancellation_token: CancellationToken
        ) -> Response:
        """Process the response content from the model"""
        
        # CASE A: The model responded with plain text
        if isinstance(response_content, str):
            self._debug_log(f"Model returned text: {response_content}...")

            final_message = TextMessage(
                content=response_content, 
                source=self.name, 
            )
            return Response(chat_message=final_message)
        
        # CASE B: The model required to execute one or more functions/tools
        if isinstance(response_content, list):
            tool_names = [call.name for call in response_content]
            self._debug_log(f"Model requested tools: {tool_names}", "INFO")

            if self._parallel_tool_exec:
                return await self._execute_with_strategy(
                    response_content=response_content,
                    cancellation_token=cancellation_token,
                    max_iterations=self._max_tool_iterations,
                    parallel=True,
                )
            else:
                return await self._execute_with_strategy(
                    response_content=response_content,
                    cancellation_token=cancellation_token,
                    max_iterations=self._max_tool_iterations,
                    parallel=False,
                )

        # CASE C: Unexpected response type
        raise ValueError(f"Unexpected response content type: {type(response_content)}")

    async def _execute_with_strategy(
        self,
        response_content: list,
        cancellation_token: CancellationToken,
        max_iterations: int,
        parallel: bool
    ) -> Response:
        """
        Common execution logic for both sequential and parallel strategies.

        Steps:
            1. Execute each function call (either sequentially or in parallel)
            2. After all calls are executed, send the results back to the model
            3. If the model returns more function calls, repeat up to max_iterations
            4. If the model returns text, return it as the final response
            5. If max_iterations is reached, return a summary of the tool calls executed so far
            6. If at any point the model returns an unexpected response type, raise an error
        
        """
        current_function_calls = response_content
        executed_calls_and_results: List[Tuple[FunctionCall, FunctionExecutionResult]] = []
        inner_messages: List[BaseAgentEvent | BaseChatMessage] = []

        self._debug_log(f"Starting tool iterations...", "INFO")

        for loop_iteration in range(max_iterations):
            self._debug_log(f"Executing tool iteration {loop_iteration+1}/{max_iterations}")

            # Execute function calls (different strategy)
            current_iteration_results = await self._execute_function_calls(
                function_calls=current_function_calls,
                cancellation_token=cancellation_token,
                parallel=parallel,
                inner_messages=inner_messages
            )
            executed_calls_and_results.extend(current_iteration_results)

            self._debug_log(f"Tool iteration {loop_iteration+1}/{max_iterations} executed")

            # Code line added aligned to autogen AssistantAgent implementation
            iteration_results = [result for _, result in current_iteration_results]
            await self._model_context.add_message(FunctionExecutionResultMessage(content=iteration_results))

            # Early exit on last iteration
            if loop_iteration == max_iterations - 1:
                self._debug_log(f"Max tool iterations reached {loop_iteration + 1}/{max_iterations}", "WARNING")
                break

            await asyncio.sleep(DELAY_SEC) # slow down the execution for LLM API calls

            # Check if we should continue or terminate
            continue_execution, final_response = await self._handle_iteration_result(
                current_iteration_results=current_iteration_results,
                executed_calls_and_results=executed_calls_and_results,
                cancellation_token=cancellation_token,
                inner_messages=inner_messages
            )

            if not continue_execution:
                self._debug_log(f"Tool iterations completed: model returned text", "WARNING")
                return final_response

            # Update function calls for next iteration
            current_function_calls = final_response

        self._debug_log(f"Tool iterations completed", "INFO")

        if self._reflect_on_tool_use:
            self._debug_log(f"Starting reflection on tools used...", "WARNING")
            result_msg = await self._reflect_on_tool_used(
                executed_calls_and_results=executed_calls_and_results,
                cancellation_token=cancellation_token,
                inner_messages=inner_messages,
            )
            self._debug_log(f"Reflection completed", "WARNING")
            return result_msg
        else:
            self._debug_log(f"Summarising Response after using tools...")
            # Reached max iterations - return summary
            result_msg = self._summarize_tool_use(
                executed_calls_and_results=executed_calls_and_results,
                agent_name=self.name,
            )
            self._debug_log(f"Summary of Response completed.")    
            return Response(
                chat_message=result_msg,
                inner_messages=inner_messages
            )

    async def _execute_function_calls(
            self,
            function_calls: List[FunctionCall],
            cancellation_token: CancellationToken,
            parallel: bool,
            inner_messages: List[BaseAgentEvent | BaseChatMessage]
        ) -> List[Tuple[FunctionCall, FunctionExecutionResult]]:
        """
        Execute function calls either sequentially or in parallel.
        """
        if parallel:
            self._debug_log("Executing function calls in parallel...")
            return await self._execute_calls_parallel(function_calls, cancellation_token, inner_messages)
        else:
            self._debug_log("Executing function calls sequentially...")
            return await self._execute_calls_sequential(function_calls, cancellation_token)

    async def _execute_calls_sequential(
            self,
            function_calls: List[FunctionCall],
            cancellation_token: CancellationToken
        ) -> List[Tuple[FunctionCall, FunctionExecutionResult]]:
        """Execute function calls sequentially."""
        results = []
        for i, call in enumerate(function_calls):
            if isinstance(call, FunctionCall):
                self._debug_log(f"Executing tool {i+1}/{len(function_calls)}: {call.name}")
                result = await self._execute_tool_call_simple(
                    tool_call=call,
                    workbench=self._workbench,
                    cancellation_token=cancellation_token,
                )
                self._debug_log(f"Tool {call.name} result: {result[1].content}...") 
                results.append(result)
        
        self._debug_log("Sequential function calls completed.")

        return results

    async def _execute_calls_parallel(
            self,
            function_calls: List[FunctionCall],
            cancellation_token: CancellationToken,
            inner_messages: List[BaseAgentEvent | BaseChatMessage]
        ) -> List[Tuple[FunctionCall, FunctionExecutionResult]]:
        """Execute function calls in parallel with streaming support."""
        stream = asyncio.Queue[BaseAgentEvent | BaseChatMessage | None]()

        async def _execute_tool_calls_batch(
            calls: List[FunctionCall],
            stream_queue: asyncio.Queue[BaseAgentEvent | BaseChatMessage | None],
        ) -> List[Tuple[FunctionCall, FunctionExecutionResult]]:
            results = await asyncio.gather(
                *[
                    self._execute_tool_call(
                        tool_call=call,
                        workbench=self._workbench,
                        cancellation_token=cancellation_token,
                        stream=stream_queue,
                    )
                    for call in calls
                ]
            )
            stream_queue.put_nowait(None)
            return results

        task = asyncio.create_task(_execute_tool_calls_batch(function_calls, stream))

        # Consume streaming events
        while True:
            event = await stream.get()
            if event is None:
                break
            if isinstance(event, (BaseAgentEvent, BaseChatMessage)):
                inner_messages.append(event)
            else:
                raise RuntimeError(f"Unexpected event type: {type(event)}")

        self._debug_log("Function calls in parallel completed.")
        return await task

    async def _handle_iteration_result(
            self,
            current_iteration_results: List[Tuple[FunctionCall, FunctionExecutionResult]],
            executed_calls_and_results: List[Tuple[FunctionCall, FunctionExecutionResult]],
            cancellation_token: CancellationToken,
            inner_messages: List[BaseAgentEvent | BaseChatMessage]
        ) -> Tuple[bool, Union[Response, List[FunctionCall]]]:
        """
        Handle the result of an iteration and determine if execution should continue.
        
        Returns:
            Tuple of (should_continue, next_function_calls_or_final_response)

        NOTE: 
            If you want to use the response history, remember to use a model context capable of 
            adding and getting messages.
        """

        # Get next model response
        all_prev_messages = await self._model_context.get_messages() # depends on the context implemented for the agent
        llm_messages = await self._prepare_llm_messages(all_prev_messages)

        tools = []
        for wb in self._workbench:
            tools.extend(await wb.list_tools())

        await asyncio.sleep(DELAY_SEC) # slow down the execution for LLM API calls

        next_model_result = await self._model_client.create(
            messages=llm_messages,
            tools=tools,
            cancellation_token=cancellation_token,
        )

        # Handle thought if present
        if hasattr(next_model_result, 'thought') and next_model_result.thought:
            self._debug_log(f"Model produced a thought: '{next_model_result.thought}'")
            thought_event = ThoughtEvent(content=next_model_result.thought, source=self.name)
            inner_messages.append(thought_event)

        # Add assistant message to context
        await self._model_context.add_message(
            AssistantMessage(
                content=next_model_result.content,
                source=self.name,
                thought=getattr(next_model_result, "thought", None),
            )
        )

        # Check response type
        if isinstance(next_model_result.content, str):
            # The model has returned text, no more function calls
            # Create the summary of the tool calls executed so far
            self._debug_log(f"Model returned text: {next_model_result.content}...")

            summary_msg = self._summarize_tool_use(
                executed_calls_and_results=executed_calls_and_results,
                agent_name=self.name,
            )
            
            # Return the final response including the summary and the final text
            final_content = f"{summary_msg.content}\n\n{next_model_result.content}"
            final_message = TextMessage(
                content=final_content,
                source=self.name,
                models_usage=getattr(next_model_result, 'usage', None)
            )
            return False, Response(chat_message=final_message, inner_messages=inner_messages)
        elif isinstance(next_model_result.content, list):
            # Model returned more function calls - continue
            tool_names = [call.name for call in next_model_result.content]
            self._debug_log(f"Model requested other tools: {tool_names}", "INFO")
            return True, next_model_result.content
        
        else:
            raise ValueError(f"Unexpected response content type: {type(next_model_result.content)}")

    @abstractmethod
    async def _prepare_llm_messages(self, all_prev_messages: List) -> List:
        """Hook method to prepare paradigm-specific messages"""
        pass

    async def _reflect_on_tool_used(
            self, 
            executed_calls_and_results: List[Tuple[FunctionCall, FunctionExecutionResult]],
            cancellation_token: CancellationToken,
            inner_messages: List[BaseAgentEvent | BaseChatMessage],
    ) -> Response:
        tool_call_results = [result for _, result in executed_calls_and_results]
        await self._model_context.add_message(
            FunctionExecutionResultMessage(content=tool_call_results)
        )

        all_prev_messages = await self._model_context.get_messages() # depends on the context implemented for the agent

        # Deliberately bypass _prepare_llm_messages during reflection
        # as it only need to reflect on past actions, not current environment state
        llm_messages = self._system_prompt + all_prev_messages

        self._debug_log(f"Reflection is based on: \n {[msg.content for msg in llm_messages]}")

        reflection_result: Optional[CreateResult] = None

        # Generate a message ID for correlation between chunks and final message in reflection flow
        reflection_message_id = str(uuid.uuid4())

        reflection_result = await self._model_client.create(
            llm_messages,
            cancellation_token=cancellation_token,
            tool_choice="none",  # Do not use tools in reflection flow.
        )

        if not reflection_result or not isinstance(reflection_result.content, str):
            raise RuntimeError("Reflect on tool use produced no valid text response.")

        # If the reflection produced a thought, save it
        if hasattr(reflection_result, 'thought') and reflection_result.thought:
            self._debug_log(f"Model produced a reflection thought: '{reflection_result.thought}'")
            thought_event = ThoughtEvent(content=reflection_result.thought, source=self.name)
            inner_messages.append(thought_event)

        # Add to context (including thought if present)
        await self._model_context.add_message(
            AssistantMessage(
                content=reflection_result.content,
                source=self.name,
                thought=getattr(reflection_result, "thought", None),
            )
        )

        return Response(
            chat_message=TextMessage(
                content=reflection_result.content,
                source=self.name,
                models_usage=reflection_result.usage,
                id=reflection_message_id,
            ),
            inner_messages=inner_messages,
        )

    @staticmethod
    async def _execute_tool_call_simple(
        tool_call: FunctionCall,
        workbench: Sequence[Workbench],
        cancellation_token: CancellationToken,
    ) -> Tuple[FunctionCall, FunctionExecutionResult]:
        """Execute a single tool call without streaming support."""
        try:
            arguments = json.loads(tool_call.arguments)
        except json.JSONDecodeError as e:
            return (
                tool_call,
                FunctionExecutionResult(
                    content=f"Error: {e}",
                    call_id=tool_call.id,
                    is_error=True,
                    name=tool_call.name,
                ),
            )
        
        for wb in workbench:
            tools = await wb.list_tools()
            if any(t["name"] == tool_call.name for t in tools):
                tool_result = await wb.call_tool(
                    name=tool_call.name,
                    arguments=arguments,
                    cancellation_token=cancellation_token,
                    call_id=tool_call.id,
                )
                return (
                    tool_call,
                    FunctionExecutionResult(
                        content=tool_result.to_text(),
                        call_id=tool_call.id,
                        is_error=tool_result.is_error,
                        name=tool_call.name,
                    ),
                )
        
        return (
            tool_call,
            FunctionExecutionResult(
                content=f"Error: tool '{tool_call.name}' not found",
                call_id=tool_call.id,
                is_error=True,
                name=tool_call.name,
            ),
        )

    @staticmethod
    async def _execute_tool_call(
        tool_call: FunctionCall,
        workbench: Sequence[Workbench],
        cancellation_token: CancellationToken,
        stream: asyncio.Queue[BaseAgentEvent | BaseChatMessage | None],
    ) -> Tuple[FunctionCall, FunctionExecutionResult]:
        """Execute a single tool call and return the result."""
        # Load the arguments from the tool call.
        try:
            arguments = json.loads(tool_call.arguments)
        except json.JSONDecodeError as e:
            return (
                tool_call,
                FunctionExecutionResult(
                    content=f"Error: {e}",
                    call_id=tool_call.id,
                    is_error=True,
                    name=tool_call.name,
                ),
            )

        # Handle normal tool call using workbench.
        for wb in workbench:
            tools = await wb.list_tools()
            if any(t["name"] == tool_call.name for t in tools):
                if isinstance(wb, StaticStreamWorkbench):
                    tool_result: ToolResult | None = None
                    async for event in wb.call_tool_stream(
                        name=tool_call.name,
                        arguments=arguments,
                        cancellation_token=cancellation_token,
                        call_id=tool_call.id,
                    ):
                        if isinstance(event, ToolResult):
                            tool_result = event
                        elif isinstance(event, BaseAgentEvent) or isinstance(event, BaseChatMessage):
                            await stream.put(event)
                        else:
                            warnings.warn(
                                f"Unexpected event type: {type(event)} in tool call streaming.",
                                UserWarning,
                                stacklevel=2,
                            )
                    assert isinstance(tool_result, ToolResult), "Tool result should not be None in streaming mode."
                else:
                    tool_result = await wb.call_tool(
                        name=tool_call.name,
                        arguments=arguments,
                        cancellation_token=cancellation_token,
                        call_id=tool_call.id,
                    )
                return (
                    tool_call,
                    FunctionExecutionResult(
                        content=tool_result.to_text(),
                        call_id=tool_call.id,
                        is_error=tool_result.is_error,
                        name=tool_call.name,
                    ),
                )

        return (
            tool_call,
            FunctionExecutionResult(
                content=f"Error: tool '{tool_call.name}' not found in any workbench",
                call_id=tool_call.id,
                is_error=True,
                name=tool_call.name,
            ),
        )
    
    @staticmethod
    def _summarize_tool_use(
        executed_calls_and_results: List[Tuple[FunctionCall, FunctionExecutionResult]],
        agent_name: str,
    ) -> Response:
        # Filter out calls which were actually handoffs
        normal_tool_calls = [(call, result) for call, result in executed_calls_and_results]

        tool_call_summary = "\n".join(
            f"Tool: {call.name}, Result: {result.content}" for call, result in normal_tool_calls
        )
        return ToolCallSummaryMessage(
                content=tool_call_summary,
                source=agent_name,
                tool_calls=[call for call, _ in normal_tool_calls],
                results=[result for _, result in normal_tool_calls],
            )