from __future__ import annotations
import json
from abc import ABC, abstractmethod
from typing import Any, List, Mapping, Dict, Optional, Literal, Type

from pydantic import BaseModel

from ..prompts.v1.coag_prompts import STANDARD_INTERNAL_ACTIONS, PROMPT_SELECTION
from autogen_core import FunctionCall
from autogen_core.model_context import ChatCompletionContext
from autogen_core.models import LLMMessage, FunctionExecutionResult, UserMessage, SystemMessage, FunctionExecutionResultMessage
from autogen_core.memory import Memory, MemoryContent, MemoryMimeType
from utils.debuggable import Debuggable

# Stages of CoAG's decision-making cycle
CoalaPhase = Literal["RETRIEVAL", "REASONING", "PROPOSAL", "EVALUATION", "SELECTION", "EXECUTION"]

class CoagContext(ChatCompletionContext, Debuggable, ABC):
    """
    Base Class for agent's Working Memory. It handles the cognitive cycle and memory management, while abstracting
    the specific domain logic
    """

    def __init__(
            self, 
            last_n_events: int = 10, # number of recent events to keep in the buffer
            debug: bool = False
        ):
        super().__init__()
        self._setup_debug(
            self.__class__.__module__, 
            self.__class__.__name__, 
            "CoAGContext(WM)", 
            debug
        )
        
        # Long-Term Memory (LTM)
        self.episodic_memory: Memory
        self.semantic_memory: Memory
        self.procedural_memory_prompts: Dict[str, str]

        # Working Memory (WM) - Cognitive State
        self.current_phase: CoalaPhase = "RETRIEVAL"
        self.current_ltm_retrieval: Dict[str, List[str]] = {"episodic": [], "semantic": []}
        self.current_reasoning: Optional[str] = None
        self.proposed_actions: List[Dict] = []
        self.evaluated_actions: List[Dict] = []
        self.selected_action: Optional[Dict] = None

        self.last_n_events: int = last_n_events
        
        # buffer keeps track of the last N actions performed during execution
        self.raw_episode_buffer: List[Dict[str, Any]] = []
        
        # Generic Perceptual State (to be used by subclasses)
        self._perceptual_state: Dict[str, Any] = {}

    @property
    @abstractmethod
    def perceptual_state_schema(self) -> Type[BaseModel] | None:
        """
        Returns:
            the Pydantic class that defines the structure of _perceptual_state
            None if you want to use a simple dictionary
        """
        pass

    @abstractmethod
    def _get_state_description(self) -> str:
        """
        Returns a string representation of the current perceptual state to be injected into the prompt
        Example: "Position: (0,1) | Battery: 50%"
        """
        pass

    @abstractmethod
    def _get_retrieval_query(self) -> str:
        """
        Returns the query string to be used for LTM retrieval
        Example: "dirty floor (0,1)"
        """
        pass
    
    @abstractmethod
    def _get_episodic_context_filter(self) -> str:
        """
        Returns a string to filter episodic memory (e.g. current location coordinates)
        If empty, no contextual filter is applied
        """
        pass

    @abstractmethod
    async def _update_state_from_function_result(self, func_name: str, result: str) -> None:
        """
        Parses the result of an execution tool and updates self._perceptual_state.
        """
        pass

    # Core Logic
  
    async def retrieve_ltms(self, query: str) -> None:
        """
        Retrieves data from LTMs and loads it into WM
        """
        self._debug_log("=" * 60, "INFO")
        self._debug_log(f"LTMs Retrieval query: '{query}'", "INFO")
        self._debug_log("=" * 60, "INFO")
        
        # Episodic Memory Recovery
        context_filter = self._get_episodic_context_filter()
        # "context AND (query)" or just "context" or just "query"
        parts = [p for p in [context_filter, f"({query})" if query else ""] if p]
        episodic_query = " AND ".join(parts)
        
        if episodic_query:
            results = await self.episodic_memory.query(episodic_query)
            # Upload content to WM
            self.current_ltm_retrieval["episodic"] = [m.content for m in results.results] 
            self._debug_log(f"Recovered {len(self.current_ltm_retrieval['episodic'])} episodic memories item(s): \n {[m.content for m in results.results]}", "INFO")
            
        if query:
            semantic_results = await self.semantic_memory.query(query)
            self.current_ltm_retrieval["semantic"] = [m.content for m in semantic_results.results]
            self._debug_log(f"{len(self.current_ltm_retrieval['semantic'])} semantic facts retrieved: \n {[m.content for m in semantic_results.results]}", "INFO")

    def log_to_raw_episode_buffer(self, call: FunctionCall, result: FunctionExecutionResult | str):
        """
        Records the action performed in the WM temporary buffer (represents what just happened)
        """
        state_snapshot = {}
        if hasattr(self._perceptual_state, "model_dump"):
             state_snapshot = self._perceptual_state.model_dump(mode='json')
        elif hasattr(self._perceptual_state, "dict"):
             state_snapshot = self._perceptual_state.dict()
        elif isinstance(self._perceptual_state, dict):
             state_snapshot = self._perceptual_state.copy()
        else:
             state_snapshot = str(self._perceptual_state)
        
        self.raw_episode_buffer.append({
            "state_before": state_snapshot,
            "action": call.name if hasattr(call, 'name') else self.selected_action['action_name'], # function name or raw selected action if not structured
            "arguments": call.arguments if hasattr(call, 'arguments') else None,
            "result": result.content if hasattr(result, 'content') else result,
            "is_error": result.is_error if hasattr(result, 'is_error') else True, # if result is not structured, we assume it's an error (e.g. "action not executed: function not found")
        })
        
        # It only keeps the last N events that have just occurred
        if len(self.raw_episode_buffer) > self.last_n_events: # min number of events to consider
            self.raw_episode_buffer = self.raw_episode_buffer[-self.last_n_events:]

    async def tool_update_semantic_memory(self, fact: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        INTERNAL ACTION (LEARNING): Allows the agent to deliberately learn a fact.
        Metadata can contain any kind of useful data. For example position, timestamp, etc.
        """
        self._debug_log("=" * 60, "INFO")
        self._debug_log(f"Semantic Learning: {fact}", "INFO")
        self._debug_log("=" * 60, "INFO")
        content = {"type": "fact", "content": fact}
        if metadata:
            content.update(metadata)
            
        entry = MemoryContent(content=content, mime_type=MemoryMimeType.JSON)
        await self.semantic_memory.add(entry)
        return f"Fact learned: '{fact}'"

    async def tool_update_procedural_memory(self, phase: Literal['REASONING', 'PROPOSAL', 'EVALUATION'], new_instruction: str) -> str:
        """
        INTERNAL ACTION (LEARNING): Deliberately learns a new rule of behaviour.
        """
        self._debug_log("=" * 60, "INFO")
        self._debug_log(f"Procedural learning: {new_instruction} for phase {phase}", "INFO")
        self._debug_log("=" * 60, "INFO")
        if phase in self.procedural_memory_prompts:
            # Simple check to avoid exact duplicates
            if new_instruction not in self.procedural_memory_prompts[phase]:
                self.procedural_memory_prompts[phase] += f"\n# Learned Instruction:\n{new_instruction}"
                self._debug_log(f"UPDATED Procedural Memory for the phase '{phase}'", "INFO")
                return f"Prompt '{phase}' updated"
            return f"Instruction not added: already present"
        return f"Error: Phase '{phase}' not found"

    async def tool_update_episodic_memory(self, summary: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        INTERNAL ACTION (LEARNING): Deliberately learns a summary of an event.
        This is different from a simple log (log_to_raw_episode_buffer).
        """
        self._debug_log("=" * 60, "INFO")
        self._debug_log(f"Episodic Learning: {summary}", "INFO")
        self._debug_log("=" * 60, "INFO")
        content = {"type": "summary", "content": summary}
        if metadata:
            content.update(metadata)
            
        entry = MemoryContent(content=content, mime_type=MemoryMimeType.JSON)
        await self.episodic_memory.add(entry)
        return f"Learned memory: '{summary}'"

    def _build_prompt_for_phase(self) -> List[LLMMessage]:
        """
        Constructs the prompt (from Procedural Memory) based on the current phase
        """
        phase = self.current_phase

        # retrieves the prompt for the current phase from procedural memory
        if phase == "SELECTION":
            # for SELECTION phase, it uses a specific prompt
            phase_prompt = self.procedural_memory_prompts.get(phase, PROMPT_SELECTION)
        else:
            phase_prompt = self.procedural_memory_prompts.get(phase, f"Error: Prompt not found for phase {phase}")

        # adds the standard internal actions to the PROPOSAL phase prompt
        if phase == "PROPOSAL":
            phase_prompt += "\n\n" + STANDARD_INTERNAL_ACTIONS
        
        # Builds user input by formatting information
        user_input_lines = []
        
        # 1. Perceptual State 
        user_input_lines.append("--- CURRENT STATUS ---")
        user_input_lines.append(self._get_state_description())
        
        # 2. Recent History 
        if self.raw_episode_buffer:
            user_input_lines.append("\n--- RECENT ACTION RESULTS ---")
            for idx, episode in enumerate(self.raw_episode_buffer):
                user_input_lines.append(f"  Episode {idx+1}:")
                
                # A. Restoring the state before the action (if available)
                # "state_before" is the snapshot saved by log_to_raw_episode_buffer
                state_before = episode.get("state_before", {})
                if state_before:
                    for k, v in state_before.items():
                        user_input_lines.append(f"    {k}: {v}")
                
                # B. Add action and result
                user_input_lines.append(f"    Action: {episode['action']}")
                user_input_lines.append(f"    Result: {episode['result']}")
        
        user_input_lines.append(f"  Phase: {self.current_phase}")

        # 3. LTM (if retrieved)
        if self.current_ltm_retrieval["episodic"]:
            user_input_lines.append("\n--- EPISODIC MEMORY (LTM) ---")
            user_input_lines.extend([str(m) for m in self.current_ltm_retrieval["episodic"]])
        if self.current_ltm_retrieval["semantic"]:
            user_input_lines.append("\n--- SEMANTIC MEMORY (LTM) ---")
            user_input_lines.extend([str(m) for m in self.current_ltm_retrieval["semantic"]])
            
        # 4. Specific input for the phase (Cognitive State)
        if phase in ["PROPOSAL", "EVALUATION", "SELECTION"]:
            user_input_lines.append("\n--- CURRENT REASONING ---")
            user_input_lines.append("   " + self.current_reasoning)

        if phase == "EVALUATION":
            user_input_lines.append("\n--- PROPOSED ACTIONS ---")
            user_input_lines.append("   " + json.dumps(self.proposed_actions))
        elif phase == "SELECTION":
            user_input_lines.append("\n--- ACTIONS EVALUATED ---")
            user_input_lines.append("   " + json.dumps(self.evaluated_actions))
        elif phase == "EXECUTION":
            user_input_lines.append("\n--- ACTION TO PERFORM ---")
            user_input_lines.append("   " + json.dumps(self.selected_action))
            
        return [ 
            UserMessage(content="\n".join(user_input_lines), source="current_context"),
            SystemMessage(content=phase_prompt),
        ]

    async def get_messages(self) -> List[LLMMessage]:
        """
        Main method called by the agent that constructs the prompt based on the phase
        """
        if self.current_phase == "RETRIEVAL":
            query = self._get_retrieval_query()
            # Perform retrieval BEFORE constructing the prompt for REASONING
            await self.retrieve_ltms(query=query)
            self.current_phase = "REASONING" # Proceed to the next step
        
        # Now build the prompt for the current phase (e.g. REASONING, etc.)
        return self._build_prompt_for_phase()

    async def add_message(self, message: LLMMessage) -> None:
        """
        Main method called by the agent that parses the output of the LLM, 
        updates the WM and advances the cycle.
        """
        content = message.content
        
        if self.current_phase == "REASONING":
            self.current_reasoning = content
            self.current_phase = "PROPOSAL" # Move forward
            self._debug_log("Phase completed: REASONING -> PROPOSAL", "INFO")
            
        elif self.current_phase == "PROPOSAL":
            try:
                self.proposed_actions = json.loads(content)
                self.current_phase = "EVALUATION" # Move forward
            except json.JSONDecodeError:
                self._debug_log("Error parsing Proposal: trying again...", "WARNING")
                self.current_phase = "PROPOSAL" # Retry
            
        elif self.current_phase == "EVALUATION":
            try:
                self.evaluated_actions = json.loads(content)
                self.current_phase = "SELECTION" # Move forward
            except json.JSONDecodeError:
                self._debug_log("Error parsing Evaluation: trying again...", "WARNING")
                self.current_phase = "EVALUATION" # Retry
                
        elif self.current_phase == "SELECTION":
            try:
                # LLM returns the chosen action or a "no action" message
                selected = json.loads(content)
                if selected.get("action_name"):
                    self.selected_action = selected
                    self.current_phase = "EXECUTION" # Move forward
                    self._debug_log(f"Phase completed: SELECTION -> EXECUTION ({selected.get('action_name')})", "INFO")
                else:
                    # LLM has decided not to take action (as per possible action)
                    self._debug_log(f"Selection: No action chosen. Reason: {selected.get('reasoning_selection')}", "INFO")
                    self.current_reasoning += f"\n[Previous Loop Failure]: {selected.get('reasoning_selection', 'No action selected')}"
                    self.current_phase = "PROPOSAL" # Come back to propose
            except json.JSONDecodeError:
                self._debug_log("Error parsing Selection: trying again...", "WARNING")
                self.current_phase = "SELECTION" # Retry

        elif self.current_phase == "EXECUTION":
            if isinstance(message, FunctionExecutionResultMessage):
                dict_func_name_res = self._extract_function_name(message)
                for func_name_res in dict_func_name_res:
                    func_name = func_name_res['name']
                    func_res = func_name_res['result']
                    # Delegate specific update logic to subclass
                    await self._update_state_from_function_result(
                        func_name, 
                        func_res
                    )
                    self._debug_log(
                        f"Function processed: {func_name} -> {func_res[:50]}...",
                        "DEBUG"
                    )

    def _extract_function_name(self, message: FunctionExecutionResultMessage) -> List[dict]:
        """Extract function name from result message"""
        func_name_results = []
        if hasattr(message, 'content') and message.content:
            for func_exec_res in message.content:
                if hasattr(func_exec_res, 'name') and hasattr(func_exec_res, 'content'):
                    func_name_results.append({
                        'name': func_exec_res.name,
                        'result': func_exec_res.content,
                    })
        return func_name_results

    async def clear(self) -> None:
        """
        Resets the entire WM to its initial conditions.
        Procedural memory (prompts) is NOT reset.
        """
        self._debug_log("=" * 60, "INFO")
        self._debug_log("Clearing Context...", "INFO")
        self._debug_log("=" * 60, "INFO")
        
        # Reset Cognitive State
        self.current_phase = "RETRIEVAL" # Reset to the starting point of the decision-making cycle
        self.current_ltm_retrieval = {"episodic": [], "semantic": []}
        self.current_reasoning = None
        self.proposed_actions = []
        self.evaluated_actions = []
        self.selected_action = None
        self.raw_episode_buffer = []
        
        # Reset Perceptual State
        schema = self.perceptual_state_schema
        if schema:
            self._perceptual_state = schema() 
        else:
            self._perceptual_state = {} 

        self._debug_log("CoAGContext reset.", "INFO")

    async def save_state(self) -> Mapping[str, Any]:
        """
        Serialise the persistent state (WM perceptual state) to allow the simulation to resume execution
        from where it left off previously.
        """
        self._debug_log("=" * 60, "INFO")
        self._debug_log("Saving Context...", "INFO")
        self._debug_log("=" * 60, "INFO")

        p_state_data = {}
        
        if hasattr(self._perceptual_state, "model_dump"):
            try:
                p_state_data = self._perceptual_state.model_dump(mode='json')
            except Exception as e:
                self._debug_log(f"Serialization Error (model_dump): {e}", "WARNING")
                p_state_data = str(self._perceptual_state) # Fallback 
                
        elif hasattr(self._perceptual_state, "dict"):
             try:
                p_state_data = self._perceptual_state.dict()
             except Exception as e:
                self._debug_log(f"Serialization Error (dict): {e}", "WARNING")
                p_state_data = str(self._perceptual_state)

        elif isinstance(self._perceptual_state, dict):
            p_state_data = self._perceptual_state
            
        else:
            self._debug_log(f"Warning: _perceptual_state type {type(self._perceptual_state)} unknown. Trying raw.", "WARNING")
            p_state_data = self._perceptual_state

        state = {
            # LTM
            "procedural_memory_prompts": self.procedural_memory_prompts,
            # the other LTMs are saved automatically using ChromaDBVectorMemory mechanisms (ChromaDBVectorMemory type).

            "_perceptual_state": p_state_data, 
            "_raw_episode_buffer": self.raw_episode_buffer,
            "_current_reasoning": self.current_reasoning,
        }

        self._debug_log(f"Context saved.", "INFO")
        return state

    async def load_state(self, state: Mapping[str, Any]) -> None:
        """
        Load a serialised state into the context, repopulating the perceptual WM
        """
        if not state: 
            self._debug_log("Attempt to load a null status. Ignored.", "WARNING")
            return
        
        self._debug_log("=" * 60, "INFO")
        self._debug_log("Loading Context...", "INFO")
        self._debug_log("=" * 60, "INFO")
        
        # Clear the current status before loading
        await self.clear()
        
        # Procedural Memory Load (any learned changes)
        self.procedural_memory_prompts = state.get("procedural_memory_prompts", self.procedural_memory_prompts)

        raw_p_state = state.get("_perceptual_state", {})
        schema = self.perceptual_state_schema

        if schema and raw_p_state:
            try:
                self._perceptual_state = schema.model_validate(raw_p_state)
                self._debug_log(f"Perceptual State loaded with schema: {schema.__name__}", "INFO")
            except Exception as e:
                self._debug_log(f"Error reconstructing Pydantic object: {e}", "WARNING")
                self._perceptual_state = raw_p_state
        else:
            # If no schema is provided, assume the raw state is a dictionary 
            # or a simple type and load it directly
            self._perceptual_state = raw_p_state

        self.raw_episode_buffer = state.get("_raw_episode_buffer", [])
        self.current_reasoning = state.get("_current_reasoning", None)
    
        self._debug_log(f"Status loaded...", "INFO")