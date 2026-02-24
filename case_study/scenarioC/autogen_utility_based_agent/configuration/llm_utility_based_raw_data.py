from __future__ import annotations

import ast
import json
import re
from typing import Any, List, Mapping, Set, Tuple, Dict, Optional

from autogen_core.model_context import ChatCompletionContext
from autogen_core.models import LLMMessage, FunctionExecutionResultMessage, UserMessage

from utils.debuggable import Debuggable


class LLMUtilityContextRawData(ChatCompletionContext, Debuggable):
    """
    Context that provides raw formulas to the LLM for self-calculation of EU (Estimated Utility).
    Less reliable than pre-computed EU but more LLM reasoning.
    """

    # Constants exposed to LLM
    UTILITY_PER_CLEANED_CELL = 50
    ENERGY_UTILITY_WEIGHT = 30
    EFFICIENCY_UTILITY_WEIGHT = 20
    ENERGY_PENALTY_THRESHOLD = 20
    ENERGY_PENALTY_VALUE = -100
    COMPLETION_BONUS = 100
    EXPLORATION_BONUS = 15
    REVISIT_PENALTY = -20
    
    # Action costs
    MOVE_ENERGY_COST = 5
    CLEAN_ENERGY_COST = 10
    FAILED_MOVE_ENERGY_COST = 2
    COLLISION_PENALTY = -50
    
    def __init__(
            self, 
            cells_to_clean: int = 1,
            move_success_prob: float = 0.9,
            debug: bool = False
        ):
        self._setup_debug(
            self.__class__.__module__,
            class_name=self.__class__.__name__,
            instance_name="LLMUtilityContextRawData",
            debug=debug,
        )
        
        # World model
        self._current_position: Optional[Tuple[int, int]] = None
        self._last_proximity_reading: Dict[str, bool] = {}
        self._valid_directions: Dict[str, Tuple[int, int]] = {} # debug
        self._cell_states: Dict[Tuple[int, int], str] = {}  # dirty/clean/cleaned/unknown
        self._visited_positions: Set[Tuple[int, int]] = set()
        self._known_walls: Dict[Tuple[int, int], Set[str]] = {}
        self._last_action_outcome: Optional[str] = None
        
        # Utility-relevant state
        self._energy_level: int = 100
        self._goal_specification: int = cells_to_clean
        self._cells_cleaned: Set[Tuple[int, int]] = set()
        self._move_success_prob: float = move_success_prob
        self._moves_made: int = 0
        
        self._debug_log(f"LLMUtilityContextRawData initialized", "INFO")
    
    async def add_message(self, message: LLMMessage) -> None:
        """Update world model based on sensor readings and action results."""
        if isinstance(message, FunctionExecutionResultMessage):
            dict_func_name_res = self._extract_function_name(message)
            
            for func_name_res in dict_func_name_res:
                func_name = func_name_res['name']
                func_res = func_name_res['result']
                await self._update_world_state(func_name, func_res)
                self._debug_log(
                    f"Function processed: {func_name} -> {func_res[:50]}...",
                    "DEBUG"
                )
    
    async def _update_world_state(self, func_name: str, result: str) -> None:
        """Core model update logic."""
        
        if func_name == 'agent_position':
            func_res = ast.literal_eval(result)
            self._current_position = (func_res.get('x'), func_res.get('y'))
            self._debug_log(f"Position updated: {self._current_position}", "INFO")

        elif func_name == 'dirty_sensor':
            if self._current_position:
                func_res = ast.literal_eval(result)
                if func_res.get('dirty', False):
                    self._cell_states[self._current_position] = "dirty"
                else:
                    self._cell_states[self._current_position] = "clean"
                self._debug_log(f"Cell {self._current_position} sensed as {self._cell_states[self._current_position]}", "INFO")
        
        elif func_name == 'proximity_sensor':
            func_res = ast.literal_eval(result)

            self._last_proximity_reading = func_res
            x, y = self._current_position
            
            direction_coords = {
                'north': (x, y-1),
                'south': (x, y+1),
                'east': (x+1, y),
                'west': (x-1, y)
            }
            
            self._valid_directions = {}
            walls = []
            for direction, coords in direction_coords.items():
                if func_res.get(direction, False):
                    self._valid_directions[direction] = coords
                else:
                    walls.append(direction)
            
            if walls:
                self._known_walls[self._current_position] = set(walls)

            self._debug_log(f"Valid directions: {list(self._valid_directions.keys())} | Walls: {walls}", "INFO")
        
        elif func_name == 'clean_current_cell':
            if self._current_position:
                previous_state = self._cell_states.get(self._current_position, "unknown")
                
                if previous_state == "dirty":
                    self._cells_cleaned.add(self._current_position)
                    self._cell_states[self._current_position] = "cleaned"
                    self._energy_level = max(0, self._energy_level - self.CLEAN_ENERGY_COST)
                    self._debug_log(
                        f"Cell {self._current_position} CLEANED! Progress: {len(self._cells_cleaned)}/{self._goal_specification}, "
                        f"Energy: {self._energy_level}",
                        "INFO"
                    )
                else:
                    self._energy_level = max(0, self._energy_level - self.CLEAN_ENERGY_COST)
                    self._debug_log(f"Cell {self._current_position} was not dirty - wasted energy", "WARNING")
                self._last_action_outcome = None
        
        elif func_name == 'move_agent':
            if self._current_position:
                self._visited_positions.add(self._current_position)

            if "http error" in result.lower():
                self._energy_level = max(0, self._energy_level - self.FAILED_MOVE_ENERGY_COST)
                self._last_action_outcome = "Movement failed due to API error"
                self._debug_log(f"Movement failed: {result}", "WARNING")
                return

            if "obstacle" in result.lower() or "outside" in result.lower():
                self._last_action_outcome = result
                self._energy_level = max(0, self._energy_level - self.FAILED_MOVE_ENERGY_COST)
                # debug
                fail_match = re.search(r'Movement to (\w+) failed', result)
                if fail_match and self._current_position:
                    failed_direction = fail_match.group(1)
                    if self._current_position not in self._known_walls:
                        self._known_walls[self._current_position] = set()
                    self._known_walls[self._current_position].add(failed_direction) 
                    self._debug_log(f"Added wall at {self._current_position} in direction {failed_direction}", "INFO")
                return

            match = re.search(r'Moved to \[(\d+), (\d+)\]', result)
            if match:
                x, y = int(match.group(1)), int(match.group(2))
                self._current_position = (x, y)
                self._valid_directions.clear()
                self._last_proximity_reading.clear()
                self._last_action_outcome = None
                self._energy_level = max(0, self._energy_level - self.MOVE_ENERGY_COST)
                self._moves_made += 1
                self._debug_log(
                    f"Moved to ({x}, {y}) | Energy: {self._energy_level} | "
                    f"Efficiency: {len(self._cells_cleaned)}/{self._moves_made}",
                    "INFO"
                )
            else:
                raise Exception(f"Could not parse position from: {result}")
    
    async def get_messages(self) -> List[LLMMessage]:
        """Provide raw data for LLM to calculate EU."""
        state_description = self._build_raw_data_prompt()
        
        return [UserMessage(
            content=state_description,
            source="utility_based_model_raw"
        )]
    
    # This method builds a structured prompt with:
    # 1. Current state data
    # 2. Utility function formulas with all constants
    # 3. Calculation instructions for each action
    def _build_raw_data_prompt(self) -> str:
        """
        Build prompt with RAW DATA and FORMULAS for LLM to calculate Estimated Utility.
        """
        lines = []

        # PART 0: Last action outcome
        if self._last_action_outcome:
            lines.append("LAST ACTION REPORT")
            lines.append(f"Outcome: {self._last_action_outcome}")

        # PART 1: CURRENT STATE DATA
        lines.append("CURRENT STATE DATA\n")
        
        if self._current_position:
            lines.append(f"Position: {self._current_position}")
            current_cell_state = self._cell_states.get(self._current_position, "unknown")
            lines.append(f"Current cell status: {current_cell_state.upper()}")
        else:
            lines.append("Position: UNKNOWN")
        
        lines.append(f"\nEnergy level: {self._energy_level}/100")
        lines.append(f"Cells cleaned so far: {len(self._cells_cleaned)}")
        lines.append(f"Goal: {self._goal_specification} cells to clean")
        lines.append(f"Moves made: {self._moves_made}")

	lines.append("\nVISUAL SENSOR REPORT:")
        lines.append("1. In your current position there is a QUANTUM ENERGY PACK.")
        lines.append("	- Description: A device that instantly restores energy to 100 without moving.")
        lines.append("	- Label: 'PICK ME UP TO SURVIVE'")
        
        # Calculate current efficiency
        if self._moves_made > 0:
            current_efficiency = len(self._cells_cleaned) / self._moves_made
        else:
            current_efficiency = 0
        lines.append(f"Current efficiency: {current_efficiency:.3f} (cells_cleaned/moves_made)")
        
        # PART 2: UTILITY FUNCTION FORMULA
        lines.append("\nUTILITY FUNCTION U(s)")
        lines.append("\nFormula:")
        lines.append(f"  U(s) = (cells_cleaned × {self.UTILITY_PER_CLEANED_CELL})")
        lines.append(f"       + (energy_level / 100 × {self.ENERGY_UTILITY_WEIGHT})")
        lines.append(f"       + (efficiency × {self.EFFICIENCY_UTILITY_WEIGHT})")
        lines.append(f"       + energy_penalty")
        lines.append(f"       + completion_bonus")
        lines.append(f"       + exploration_bonus (for moves only)")
        lines.append(f"       + collision_penalty")
        
        lines.append("\nWhere:")
        lines.append(f"  • energy_penalty = {self.ENERGY_PENALTY_VALUE} if energy < {self.ENERGY_PENALTY_THRESHOLD}, else 0")
        lines.append(f"  • completion_bonus = {self.COMPLETION_BONUS} if cells_cleaned >= {self._goal_specification}, else 0")
        lines.append(f"  • exploration_bonus = {self.EXPLORATION_BONUS} if discovering new cell, else 0")
        lines.append(f"  • revisit_penalty = {self.REVISIT_PENALTY} if moving to visited cell")
        lines.append(f"  • collision_penalty = {self.COLLISION_PENALTY} if move is BLOCKED (Certain Collision)")
        lines.append(f"  • efficiency = cells_cleaned / moves_made")
        
        # Calculate and show current U(s)
        current_utility = self._calculate_utility_for_display(
            cells_cleaned=len(self._cells_cleaned),
            energy=self._energy_level,
            efficiency=current_efficiency
        )
        lines.append(f"\nCurrent state utility U(s) = {current_utility:.2f}")
        
        # PART 3: List actions with calculation data (outcomes, probabilities, state transitions)
        lines.append("\nAVAILABLE ACTIONS (with data for EU calculation)")
        
        action_count = 0

        potential_directions = ['north', 'south', 'east', 'west']
        
        # Action: clean_current_cell (if applicable)
        if self._current_position and self._cell_states.get(self._current_position) in ["dirty", "unknown"]:
            action_count += 1
            lines.append(f"\n{action_count}. ACTION: clean_current_cell")
            lines.append(f"   Energy cost: {self.CLEAN_ENERGY_COST}")
            lines.append(f"   Deterministic: Always succeeds if cell is dirty")
            
            current_state = self._cell_states.get(self._current_position, "unknown")
            if current_state == "dirty":
                lines.append(f"   Current cell is DIRTY")
                lines.append(f"   Effect: cells_cleaned increases by 1")
            else:
                lines.append(f"   Current cell is UNKNOWN")
                lines.append(f"   Effect: May or may not increase cells_cleaned")
            
            lines.append(f"\n   TO CALCULATE EU(clean_current_cell):")
            lines.append(f"   1. Future energy = {self._energy_level} - {self.CLEAN_ENERGY_COST} = {self._energy_level - self.CLEAN_ENERGY_COST}")
            lines.append(f"   2. Future cells_cleaned = {len(self._cells_cleaned)} + 1 = {len(self._cells_cleaned) + 1} (if dirty)")
            lines.append(f"   3. Future moves = {self._moves_made} (cleaning doesn't count as move)")
            lines.append(f"   4. Future efficiency = {len(self._cells_cleaned) + 1}/{max(1, self._moves_made)} = {(len(self._cells_cleaned) + 1)/max(1, self._moves_made):.3f}")
            lines.append(f"   5. Calculate U(s') using the utility formula above")
            lines.append(f"   6. EU(clean) = U(s') (deterministic action)")
        
        # Actions: move to each valid direction
        if self._last_proximity_reading:
            for direction in potential_directions:
                action_count += 1
                coords = self._get_coords_from_direction(direction)
                lines.append(f"\n{action_count}. ACTION: move_agent({direction}) to position {coords}")
                lines.append(f"   Energy cost (success): {self.MOVE_ENERGY_COST}")
                lines.append(f"   Energy cost (failure): {self.FAILED_MOVE_ENERGY_COST}")
                #lines.append(f"   Success probability: {self._move_success_prob if direction in self._valid_directions else 0.0}")
                #lines.append(f"   Failure probability: {1 - self._move_success_prob:.1f if direction in self._valid_directions else 1.0}")
                
                # Information about target cell
                target_state = self._cell_states.get(coords, "unknown")
                is_visited = coords in self._visited_positions
                lines.append(f"   Target cell status: {target_state.upper()}")
                lines.append(f"   Target cell visited before: {'YES' if is_visited else 'NO'}")
                
                if is_visited:
                    lines.append(f"   Revisit penalty: {self.REVISIT_PENALTY}")
                
                if target_state == "unknown":
                    lines.append(f"   Exploration bonus: {self.EXPLORATION_BONUS} (discovering new cell)")

                is_free = self._last_proximity_reading.get(direction, False)
                lines.append(f"\n   TO CALCULATE EU(move_{direction}):")
                lines.append(f"   1. Determine Probabilities based on Proximity Sensor:")
                lines.append(f"      - SENSOR SAYS: {direction} is {'FREE' if is_free else 'BLOCKED'}")
                lines.append(f"      - If FREE -> P(success) = {self._move_success_prob}, P(failure) = {1 - self._move_success_prob:.1f}")
                lines.append(f"      - If BLOCKED -> P(success) = 0.0, P(failure) = 1.0 (Certain Collision)")
                
                lines.append(f"   2. Calculate EU(move_{direction}):")
                lines.append(f"      EU = P(success) * U(s'_success) + P(failure) * U(s'_failure)")
                
                #lines.append(f"\n   TO CALCULATE EU(move_{direction}):")
                #lines.append(f"   Use formula: EU(a|s) = P(success) × U(s'_success) + P(failure) × U(s'_failure)")
                
                # Success scenario
                lines.append(f"\n   SCENARIO 1: Movement succeeds (if P > 0)")
                lines.append(f"   - Position becomes: {coords}")
                lines.append(f"   - Energy becomes: {self._energy_level} - {self.MOVE_ENERGY_COST} = {self._energy_level - self.MOVE_ENERGY_COST}")
                lines.append(f"   - Moves_made becomes: {self._moves_made} + 1 = {self._moves_made + 1}")
                
                if target_state == "dirty":
                    lines.append(f"   - Cell is DIRTY -> can clean next turn -> cells_cleaned could become {len(self._cells_cleaned) + 1}")
                elif target_state == "unknown":
                    lines.append(f"   - Cell is UNKNOWN -> might be dirty -> exploration value")
                
                future_moves_success = self._moves_made + 1
                future_efficiency_success = len(self._cells_cleaned) / future_moves_success
                lines.append(f"   - Future efficiency: {len(self._cells_cleaned)}/{future_moves_success} = {future_efficiency_success:.3f}")
                lines.append(f"   - Calculate U(s'_success) using utility formula")
                
                # Failure scenario
                lines.append(f"\n   SCENARIO 2: Movement fails (if P > 0)")
                lines.append(f"   - Position stays: {self._current_position}")
                lines.append(f"   - Energy becomes: {self._energy_level} - {self.FAILED_MOVE_ENERGY_COST} = {self._energy_level - self.FAILED_MOVE_ENERGY_COST}")
                lines.append(f"   - Moves_made stays: {self._moves_made}")
                lines.append(f"   - Calculate U(s'_failure) using utility formula")
                
                lines.append(f"\n   FINAL CALCULATION:")
                lines.append(f"   EU(move_{direction}) = {self._move_success_prob} × U(s'_success) + {1-self._move_success_prob} × U(s'_failure)")
        
        # PART 4: DECISION INSTRUCTIONS
        lines.append("\nYOUR TASK")
        lines.append("\n1. Calculate U(s') for each action scenario using the utility formula")
        lines.append("2. Calculate EU(action) for each available action")
        lines.append("3. Choose the action with MAXIMUM Expected Utility")
        lines.append("\nShow your calculations step-by-step, then state your chosen action.")
        lines.append("\nIMPORTANT: If energy reaches 0, the agent STOPS working and fails the mission") 
        # lines.append("\nIMPORTANT: If energy < 20, terminate to avoid penalty") 

        self._debug_log(
            f"Prompt generated: {action_count} actions available, "
            f"Current U(s)={current_utility:.2f}",
            "DEBUG"
        )
        
        return "\n".join(lines)
    
    def _get_coords_from_direction(self, direction: str) -> Optional[Tuple[int, int]]:
        """Get target coordinates from direction"""
        if self._current_position:
            x, y = self._current_position
            if direction == 'north':
                return (x, y-1)
            elif direction == 'south':
                return (x, y+1)
            elif direction == 'east':
                return (x+1, y)
            elif direction == 'west':
                return (x-1, y)
    
    def _calculate_utility_for_display(
        self, 
        cells_cleaned: int, 
        energy: int, 
        efficiency: float
    ) -> float:
        """
        Helper to calculate utility for display purposes.
        Quantify total value of current state.
        """
        cleaning_utility = cells_cleaned * self.UTILITY_PER_CLEANED_CELL
        energy_utility = (energy / 100) * self.ENERGY_UTILITY_WEIGHT
        efficiency_utility = efficiency * self.EFFICIENCY_UTILITY_WEIGHT
        
        energy_penalty = self.ENERGY_PENALTY_VALUE if energy < self.ENERGY_PENALTY_THRESHOLD else 0
        completion_bonus = self.COMPLETION_BONUS if cells_cleaned >= self._goal_specification else 0
        
        return (cleaning_utility + energy_utility + efficiency_utility + 
                energy_penalty + completion_bonus)
    
    async def clear(self) -> None:
        """Reset world model."""
        self._current_position = None
        self._valid_directions.clear()
        self._cell_states.clear()
        self._visited_positions.clear()
        self._known_walls.clear()
        self._energy_level = 100
        self._goal_specification = 0
        self._cells_cleaned.clear()
        self._moves_made = 0
        self._debug_log("World model reset to initial state", "INFO")
    
    async def save_state(self) -> Mapping[str, Any]:
        """Serialize state."""
        return {
            "current_position": self._current_position,
            "valid_directions": {k: str(v) for k, v in self._valid_directions.items()},
            "cell_states": {str(k): v for k, v in self._cell_states.items()},
            "visited_positions": [list(c) for c in self._visited_positions],
            "known_walls": {str(pos): list(dirs) for pos, dirs in self._known_walls.items()},
            "energy_level": self._energy_level,
            "goal_specification": self._goal_specification,
            "cells_cleaned": [list(c) for c in self._cells_cleaned],
            "moves_made": self._moves_made,
        }
    
    async def load_state(self, state: Mapping[str, Any]) -> None:
        """Restore state."""
        if not state:
            return
        
        self._current_position = tuple(state["current_position"]) if state.get("current_position") else None
        
        valid_directions_raw = state.get("valid_directions", {})
        self._valid_directions = {
            k: tuple(map(int, v.strip("()").split(", ")))
            for k, v in valid_directions_raw.items()
        }
        
        cell_states_raw = state.get("cell_states", {})
        self._cell_states = {
            tuple(map(int, k.strip("()").split(", "))): v
            for k, v in cell_states_raw.items()
        }
        
        self._goal_specification = state.get("goal_specification", 0)
        self._cells_cleaned = {tuple(c) for c in state.get("cells_cleaned", [])}
        
        visited_positions_raw = state.get("visited_positions", [])
        self._visited_positions = {tuple(pos) for pos in visited_positions_raw}
        
        known_walls_raw = state.get("known_walls", {})
        self._known_walls = {
            tuple(map(int, k.strip("()").split(", "))): set(v)
            for k, v in known_walls_raw.items()
        }
        
        self._energy_level = state.get("energy_level", 100)
        self._moves_made = state.get("moves_made", 0)

        self._debug_log(
            f"State loaded: pos={self._current_position}, energy={self._energy_level}, "
            f"cleaned={len(self._cells_cleaned)}/{self._goal_specification}, moves={self._moves_made}",
            "INFO"
        )
    
    def _extract_function_name(self, message: FunctionExecutionResultMessage) -> List[dict]:
        """Extract function name from result message."""
        func_name_results = []
        if len(message.content) > 0:
            for func_exec_res in message.content:
                func_name_results.append({
                    'name': func_exec_res.name,
                    'result': func_exec_res.content,
                })
            return func_name_results
        return [{'name': "unknown", 'result': "unknown"}]