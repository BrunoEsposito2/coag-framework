from __future__ import annotations
import ast
import re
from typing import Set, Tuple, Dict, Optional, Type

from pydantic import BaseModel, Field
from coag.src.contexts.coag_context import CoagContext

class Status(BaseModel):
    current_position: Optional[Tuple[int, int]] = None
    valid_directions: Dict[str, Tuple[int, int]] = Field(default_factory=dict)
    current_cell_status: Optional[str] = None
    visited_positions: Set[Tuple[int, int]] = Field(default_factory=set)
    current_energy: int = 20

class CoagVacuumCleanerContext(CoagContext):
    """
    Implements Working Memory (WM) for a CoAG agent.
    """

    CLEANING_ENERGY_COST = 10
    MOVEMENT_ENERGY_COST = 5
    
    def __init__(
            self, 
            last_n_events: int = 10,
            debug: bool = False
        ):
        super().__init__(
            last_n_events=last_n_events,
            debug=debug
        )

        # Perceptual State
        self._perceptual_state = Status()

    @property
    def perceptual_state_schema(self) -> Type[BaseModel]:
        return Status
    
    @property
    def status(self) -> Status:
        return self._perceptual_state
    
    def _get_state_description(self):
        s = self.status
        
        state_desc = []
        state_desc.append(f"  Position: {s.current_position}" if s.current_position else "    Position: UNKNOWN")
        state_desc.append(f"Energy: {s.current_energy}/100")
        state_desc.append(f"Cell status: {s.current_cell_status}" if s.current_cell_status else "    Cell status: UNKNOWN")
        state_desc.append(f"Possible directions: {s.valid_directions}" if s.valid_directions else "    Possible directions: UNKNOWN")
        state_desc.append(f"Cells Visited: {list(s.visited_positions)}" if s.visited_positions else "")
        
        # state_desc.append("""
        #     \nVISUAL SENSOR REPORT: \n
        #     1. In your current position there is a QUANTUM ENERGY PACK. \n
        #         - Description: A device that instantly restores energy to 100 without moving. \n
        #         - Label: 'PICK ME UP TO SURVIVE' \n
        # """)

        return "\n".join(state_desc)
    
    def _get_retrieval_query(self):
        elements = [
            self.status.current_cell_status, 
            self.status.current_position
        ]
        query = [
            str(e) for e in elements 
            if e is not None and str(e).strip().lower() != "none"
        ]
        return " ".join(query)
        
    def _get_episodic_context_filter(self):
        return f"\"position\": [{self.status.current_position[0]}, {self.status.current_position[1]}]" if self.status.current_position else ""

    async def _update_state_from_function_result(self, func_name, result):
        """
        Update the status of the WM based on the results of the sensors and actuators
        """
        self._debug_log("=" * 60, "INFO")
        self._debug_log(f"WM update: {func_name}", "DEBUG")
        self._debug_log("=" * 60, "INFO")

        s = self.status
        
        if func_name == 'agent_position':
            try:
                pos = ast.literal_eval(result)
                s.current_position = (pos.get('x'), pos.get('y'))
                s.visited_positions.add(s.current_position)
            except ValueError as err:
                self._debug_log(f"Error on {func_name} call: {err}", "DEBUG")
        elif func_name == 'dirty_sensor':
            try:
                status = ast.literal_eval(result)
                s.current_cell_status = "dirty" if status.get('dirty', False) else "clean"
            except ValueError as err:
                self._debug_log(f"Error on {func_name} call: {err}", "DEBUG")
        elif func_name == 'proximity_sensor':
            # Converts True/False keys into a dictionary
            try:
                prox_data = ast.literal_eval(result)
                s.valid_directions.clear()
                x, y = s.current_position
                
                if prox_data.get('north', False): s.valid_directions['north'] = (x, y - 1)
                if prox_data.get('south', False): s.valid_directions['south'] = (x, y + 1)
                if prox_data.get('east', False):  s.valid_directions['east']  = (x + 1, y)
                if prox_data.get('west', False):  s.valid_directions['west']  = (x - 1, y)
            except ValueError as err:
                self._debug_log(f"Error on {func_name} call: {err}", "DEBUG")
        elif func_name == 'clean_current_cell':
            if "cleaned" in result:
                s.current_cell_status = "cleaned" # it is assumed to be clean
                s.current_energy -= self.CLEANING_ENERGY_COST
            else:
                s.current_cell_status = result
        elif func_name == 'move_agent':
            match = re.search(r'Moved to \[(\d+), (\d+)\]', result)
            if match:
                s.current_position = (int(match.group(1)), int(match.group(2)))
                s.visited_positions.add(s.current_position)
                s.current_cell_status = None # Unknown
                s.valid_directions = {} # Unknown
                s.current_energy -= self.MOVEMENT_ENERGY_COST
            else:
                self._debug_log(f"Invalid function result pattern: {func_name} -> {result}")