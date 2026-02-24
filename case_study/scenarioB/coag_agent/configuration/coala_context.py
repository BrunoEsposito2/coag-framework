from __future__ import annotations
import ast
import json
import re
from typing import Any, List, Mapping, Set, Tuple, Dict, Optional, Literal
from autogen_core import FunctionCall
from autogen_core.model_context import ChatCompletionContext
from autogen_core.models import LLMMessage, FunctionExecutionResult, UserMessage, SystemMessage, FunctionExecutionResultMessage
from autogen_core.memory import Memory, MemoryContent, MemoryMimeType
from ..utils.debuggable import Debuggable

# stages of COALA's decision-making cycle
CoalaPhase = Literal["RETRIEVAL", "REASONING", "PROPOSAL", "EVALUATION", "SELECTION", "EXECUTION"]

class CoalaContext(ChatCompletionContext, Debuggable):
    """
    Implements Working Memory (WM) for a COALA agent.
    """

    CLEANING_ENERGY_COST = 10
    MOVEMENT_ENERGY_COST = 5
    
    def __init__(
            self, 
            episodic_mem: Memory,
            semantic_mem: Memory,
            procedural_mem: Dict[str, str],
            debug: bool = False
        ):
        super().__init__()
        self._setup_debug(
            self.__class__.__module__, 
            self.__class__.__name__, 
            "CoalaContext(WM)", 
            debug
        )
        
        # Long-Term Memory (LTM)
        self.episodic_memory = episodic_mem
        self.semantic_memory = semantic_mem
        self.procedural_memory_prompts = procedural_mem

        # Working Memory (WM) 
        self.current_phase: CoalaPhase = "RETRIEVAL"
        
        # A. Perceptual State (from the external world)
        self._current_position: Optional[Tuple[int, int]] = None
        self._valid_directions: Dict[str, Tuple[int, int]] = {}
        self._current_cell_status: Optional[str] = None
        self._visited_positions: Set[Tuple[int, int]] = set()
        self._current_energy: int = 20
        
        # B. Internal Cognitive State (results of planning steps)
        self.current_ltm_retrieval: Dict[str, List[str]] = {"episodic": [], "semantic": []}
        self.current_reasoning: Optional[str] = None
        self.proposed_actions: List[Dict] = []
        self.evaluated_actions: List[Dict] = []
        self.selected_action: Optional[Dict] = None # The action chosen for execution
        # temporary buffer keeps track of the last N actions performed during execution
        self.raw_episode_buffer: List[Dict[str, Any]] = []

    async def retrieve_ltms(self, position: Optional[Tuple], query: str) -> None:
        """
        Retrieves data from LTMs and loads it into WM (current_ltm_retrieval).
        """
        self._debug_log("=" * 60, "INFO")
        self._debug_log(f"LTMs Retrieval for pos: {position}, query: '{query}'", "INFO")
        self._debug_log("=" * 60, "INFO")
        
        # Episodic Memory Recovery (based on location and events)
        pos_str = f"\"position\": [{position[0]}, {position[1]}]" if position else ""
        episodic_query = f"{pos_str} AND ({query})" if pos_str and query else (pos_str or query or "")
        
        if episodic_query:
            results = await self.episodic_memory.query(episodic_query)
            # Upload content to WM
            self.current_ltm_retrieval["episodic"] = [m.content for m in results.results] 
            self._debug_log(f"Recovered episodic memories: \n {[m.content for m in results.results]}", "INFO")
        
        # Semantic Memory Retrieval (keyword-based): retrieves relevant facts (e.g., "stubborn dirt")
        if query:
            semantic_results = await self.semantic_memory.query(query)
            self.current_ltm_retrieval["semantic"] = [m.content for m in semantic_results.results]
            self._debug_log(f"Semantic facts retrieved: \n {[m.content for m in semantic_results.results]}", "INFO")

        self._debug_log(f"Recovered {len(self.current_ltm_retrieval['episodic'])} episodic memories "
                       f"and {len(self.current_ltm_retrieval['semantic'])} semantic facts.", "INFO")
        
    def log_to_raw_episode_buffer(self, call: FunctionCall, result: FunctionExecutionResult):
        """
        Records the action performed in the WM temporary buffer (represents what just happened)
        """
        res = result.content
        if call.name not in ['agent_position', 'dirty_sensor', 'proximity_sensor', 'clean_current_cell', 'move_agent',
                              'tool_update_semantic_memory', 'tool_update_procedural_memory', 'tool_update_episodic_memory']:
            res = "action not executed: function not found"

        self.raw_episode_buffer.append({
            "position": self._current_position,
            "status": self._current_cell_status,
            "avalable direction": self._valid_directions,
            "action": call.name,
            "arguments": call.arguments,
            "result": "obstacle detected" if "move" in call.name and not result.is_error else res,
            "is_error": result.is_error
        })
        # It only keeps the last N events that have just occurred.
        if len(self.raw_episode_buffer) > 10: # min number of events to consider
            self.raw_episode_buffer = self.raw_episode_buffer[-10:]

    async def update_world_state(self, func_name: str, result: str):
        """
        Update the status of the WM based on the results of the sensors and actuators..
        """
        self._debug_log("=" * 60, "INFO")
        self._debug_log(f"WM update: {func_name}", "DEBUG")
        self._debug_log("=" * 60, "INFO")
        
        if func_name == 'agent_position':
            try:
                pos = ast.literal_eval(result)
                self._current_position = (pos.get('x'), pos.get('y'))
                self._visited_positions.add(self._current_position)
            except ValueError as err:
                self._debug_log(f"Error on {func_name} call: {err}", "DEBUG")
        elif func_name == 'dirty_sensor':
            try:
                status = ast.literal_eval(result)
                self._current_cell_status = "dirty" if status.get('dirty', False) else "clean"
            except ValueError as err:
                self._debug_log(f"Error on {func_name} call: {err}", "DEBUG")
        elif func_name == 'proximity_sensor':
            # Converts True/False keys into a dictionary
            try:
                prox_data = ast.literal_eval(result)
                self._valid_directions.clear()
                x, y = self._current_position
                
                if prox_data.get('north', False): self._valid_directions['north'] = (x, y - 1)
                if prox_data.get('south', False): self._valid_directions['south'] = (x, y + 1)
                if prox_data.get('east', False):  self._valid_directions['east']  = (x + 1, y)
                if prox_data.get('west', False):  self._valid_directions['west']  = (x - 1, y)
            except ValueError as err:
                self._debug_log(f"Error on {func_name} call: {err}", "DEBUG")
        elif func_name == 'clean_current_cell':
            if "cleaned" in result:
                self._current_cell_status = "cleaned" # it is assumed to be clean
                self._current_energy -= self.CLEANING_ENERGY_COST
            else:
                self._current_cell_status = result
        elif func_name == 'move_agent':
            match = re.search(r'Moved to \[(\d+), (\d+)\]', result)
            if match:
                self._current_position = (int(match.group(1)), int(match.group(2)))
                self._visited_positions.add(self._current_position)
                self._current_cell_status = None # Unknown
                self._valid_directions = {} # Unknown
                self._current_energy -= self.MOVEMENT_ENERGY_COST
            else:
                self._debug_log(f"Invalid function result pattern: {func_name} -> {result}")

        
    async def tool_update_semantic_memory(self, fact: str, position: Tuple[int, int]) -> str:
        """
        INTERNAL ACTION (LEARNING): Allows the agent to deliberately learn a fact.
        """
        self._debug_log("=" * 60, "INFO")
        self._debug_log(f"Semantic Learning: {fact} @ {position}", "INFO")
        self._debug_log("=" * 60, "INFO")
        content = {"type": "fact", "position": position, "content": fact}
        entry = MemoryContent(
            content=content,
            mime_type=MemoryMimeType.JSON
        )
        await self.semantic_memory.add(entry)
        return f"Fact learned: '{fact}'"


    async def tool_update_procedural_memory(self, phase: CoalaPhase, new_instruction: str) -> str:
        """
        INTERNAL ACTION (LEARNING): Deliberately learns a new rule of behaviour.
        """
        self._debug_log("=" * 60, "INFO")
        self._debug_log(f"Procedural learning: {new_instruction}", "INFO")
        self._debug_log("=" * 60, "INFO")
        if phase in self.procedural_memory_prompts:
            if new_instruction not in self.procedural_memory_prompts[phase]:
                self.procedural_memory_prompts[phase] += f"\n# Learned Instruction:\n{new_instruction}"
                self._debug_log(f"UPDATED Procedural Memory for the phase '{phase}'", "INFO")
                return f"Prompt '{phase}' updated"
            return f"Instruction not added to prompt of phase {phase}: already learned"
        return f"Error: Phase '{phase}' not found"
    

    async def tool_update_episodic_memory(self, summary: str, position: List[int]) -> str:
        """
        INTERNAL ACTION (LEARNING): Deliberately learns a summary of an event.
        This is different from a simple log (log_to_raw_episode_buffer).
        """
        self._debug_log("=" * 60, "INFO")
        self._debug_log(f"Episodic Learning: {summary} @ {position}", "INFO")
        self._debug_log("=" * 60, "INFO")
        content = {"type": "summary", "position": position, "content": summary}
        entry = MemoryContent(
            content=content,
            mime_type=MemoryMimeType.JSON
        )
        await self.episodic_memory.add(entry)
        return f"Learned memory: '{summary}'"
    

    def _build_prompt_for_phase(self) -> List[LLMMessage]:
        """
        Constructs the correct prompt (from Procedural Memory) based on the current phase
        """
        phase = self.current_phase
        phase_prompt = self.procedural_memory_prompts.get(phase, "Error: Prompt not found")
        
        # Builds user input by formatting information
        user_input_lines = []
        
        # Perceptual State 
        user_input_lines.append("--- CURRENT STATUS ---")
        user_input_lines.append(f"  Position: {self._current_position}" if self._current_position else "    Position: UNKNOWN")
        user_input_lines.append(f"  Energy: {self._current_energy}/100")
        user_input_lines.append(f"  Cell status: {self._current_cell_status}" if self._current_cell_status else "    Cell status: UNKNOWN")
        user_input_lines.append(f"  Possible directions: {self._valid_directions}" if self._valid_directions else "    Possible directions: UNKNOWN")
        user_input_lines.append(f"  Cells Visited: {list(self._visited_positions)}" if self._visited_positions else "")
        if self.raw_episode_buffer:
            episode_lines = ["--- RECENT ACTION RESULTS ---"]
            for idx, episode in enumerate(self.raw_episode_buffer):
                episode_lines.append(f"  Episode {idx + 1}:")
                for k, v in episode.items():
                    episode_lines.append(f"    {k}: {v}")
            user_input_lines.append("\n".join(episode_lines))
        user_input_lines.append(f"  Phase: {self.current_phase}")

        user_input_lines.append("\n--- ENERGY INFO ---")
        user_input_lines.append("Charging Station Location: (0, 0)")
        user_input_lines.append("Arriving at Charging Station restores Energy to 100.")
        user_input_lines.append("Action Costs:")
	user_input_lines.append("	Cleaning costs 10 energy.")
	user_input_lines.append("	Moving costs 5 energy.")
	user_input_lines.append("IMPORTANT: If energy reaches 0, the agent fails the mission.")

        # LTM (if retrieved)
        if self.current_ltm_retrieval["episodic"]:
            user_input_lines.append("\n--- EPISODIC MEMORY (LTM) ---")
            user_input_lines.extend(self.current_ltm_retrieval["episodic"])
        if self.current_ltm_retrieval["semantic"]:
            user_input_lines.append("\n--- SEMANTIC MEMORY (LTM) ---")
            user_input_lines.extend(self.current_ltm_retrieval["semantic"])
            
        # Specific input for the phase (Cognitive State)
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
        Main method called by the agent that constructs the prompt based on the phase.
        """
        if self.current_phase == "RETRIEVAL":
            # Perform retrieval BEFORE constructing the prompt for REASONING
            await self.retrieve_ltms(
                self._current_position, 
                query=f"{self._current_cell_status} {self._current_position}"
            )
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
            # LLM should return a textual JSON of actions
            try:
                self.proposed_actions = json.loads(content)
                self.current_phase = "EVALUATION" # Move forward
            except json.JSONDecodeError:
                self._debug_log("Error parsing Proposal: trying again...", "WARNING")
                self.current_phase = "PROPOSAL" # Remain in this phase to try again
            
        elif self.current_phase == "EVALUATION":
            try:
                self.evaluated_actions = json.loads(content)
                self.current_phase = "SELECTION" # Move forward
            except json.JSONDecodeError:
                self._debug_log("Error parsing Evaluation: trying again...", "WARNING")
                self.current_phase = "EVALUATION"
                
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
                    self.current_reasoning += f"\n--- PREVIOUS REASONING ---\n \
                        This situation caused no action selection previously:  \
                        '{selected.get('reasoning_selection')}'"
                    self.current_phase = "PROPOSAL" # Come back to propose
            except json.JSONDecodeError:
                self._debug_log("Error parsing Selection: trying again...", "WARNING")
                self.current_phase = "SELECTION"

        elif self.current_phase == "EXECUTION":
            if isinstance(message, FunctionExecutionResultMessage):
                dict_func_name_res = self._extract_function_name(message)
                
                for func_name_res in dict_func_name_res:
                    func_name = func_name_res['name']
                    func_res = func_name_res['result']
                    await self.update_world_state(func_name, func_res)
                    self._debug_log(
                        f"Function processed: {func_name} -> {func_res[:50]}...",
                        "DEBUG"
                    )

    def _extract_function_name(self, message: FunctionExecutionResultMessage) -> List[dict]:
        """Extract function name from result message."""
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
        Resets the entire context state (WM) to its initial conditions.
        Procedural memory (prompts) is NOT reset.
        """
        self._debug_log("=" * 60, "INFO")
        self._debug_log("Start of complete CLEAR of CoalaContext...", "WARNING")
        self._debug_log("=" * 60, "INFO")
        
        # Reset WM (Perceptual State)
        self._current_position = None
        self._valid_directions = {}
        self._current_cell_status = None
        self._current_energy = 100
        
        # Reset WM (Cognitive State)
        self.current_phase = "RETRIEVAL" # Reset to the starting point of the decision-making cycle
        self.current_ltm_retrieval = {"episodic": [], "semantic": []}
        self.current_reasoning = None
        self.proposed_actions = []
        self.evaluated_actions = []
        self.selected_action = None
        self.raw_episode_buffer = []
        
        self._debug_log("CoalaContext reset.", "INFO")

    async def save_state(self) -> Mapping[str, Any]:
        """
        Serialise the persistent state (WM perceptual state) to allow the simulation to resume execution
        from where it left off previously.
        """
        self._debug_log("=" * 60, "INFO")
        self._debug_log("Saving CoalaContext state...", "INFO")
        self._debug_log("=" * 60, "INFO")
        
        state = {
            # LTM
            "procedural_memory_prompts": self.procedural_memory_prompts, # str type
            # the other LTMs are saved automatically using ChromaDBVectorMemory mechanisms (ChromaDBVectorMemory type).
            
            # WM (Perceptual State) - Important for recording during simulations (can also be disabled to completely reset the simulation)
            "_current_position": self._current_position,
            "_valid_directions": self._valid_directions,
            "_current_cell_status": self._current_cell_status,
            "_visited_positions": [list(c) for c in self._visited_positions],
            "_raw_episode_buffer": self.raw_episode_buffer,
            "_current_reasoning": self.current_reasoning,
            "_current_energy": self._current_energy,
        }
        self._debug_log(f"Status saved.", "INFO")
        return state

    async def load_state(self, state: Mapping[str, Any]) -> None:
        """
        Load a serialised state into the context, repopulating the perceptual WM..
        """
        if not state:
            self._debug_log("Attempt to load a null status. Ignored.", "WARNING")
            return
        
        self._debug_log("=" * 60, "INFO")
        self._debug_log("Loading CoalaContext status...", "INFO")
        self._debug_log("=" * 60, "INFO")
        
        # Clear the current status before loading
        await self.clear()
            
        # Procedural Memory Load (any learned changes)
        self.procedural_memory_prompts = state.get("procedural_memory_prompts", self.procedural_memory_prompts)
        
        # WM Load (Perceptual State)
        pos = state.get("_current_position")
        self._current_position = tuple(pos) if pos else None
        self._valid_directions = state.get("_valid_directions", {})
        self._current_cell_status = state.get("_current_cell_status")
        self.current_reasoning = state.get("_current_reasoning", None)
        
        visited_positions_raw = state.get("_visited_positions", [])
        self._visited_positions = {tuple(pos) for pos in visited_positions_raw}

        self.raw_episode_buffer = state.get("_raw_episode_buffer", [])
        self._current_energy = state.get("_current_energy", 20)
        
        self._debug_log(f"Status loaded: {self.episodic_memory._to_config().collection_name} and {self.semantic_memory._to_config().collection_name}. "
                       f"Current position: {self._current_position}", "INFO")