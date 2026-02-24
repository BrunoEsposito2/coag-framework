from typing import List

from autogen_core.tools import FunctionTool
from examples.vacuum_cleaner.common.api.HooverEnvironmentAPI import HooverEnvAPI

def get_main_tools(api: HooverEnvAPI) -> List:
    """
    Get the list of the main tools available for the cleaning robot.
    
    Args:
        api: The cleaning environment API instance
        
    Returns:
        List of FunctionTool objects
    """
    return [
        FunctionTool(
                    api.dirty_sensor,
                    description="Perceive if the current cell is dirty or not"
                    ),
        FunctionTool(
                    api.clean_current_cell,
                    description="Cleans the current cell if it contains dirt",
                    ),
        FunctionTool(
                    api.proximity_sensor,
                    description="Perceive the next possible directions from the current cell"
                    ),
        FunctionTool(
                    api.move_agent, 
                    description="Moves the agent in a possible direction (north, south, east, west)", 
                    ),
    ]

def get_all_main_tools(api: HooverEnvAPI) -> List:
    tools = get_main_tools(api)
    tools.append(
        FunctionTool(
            api.agent_position,
            description="Gets the current agent position in the environment"
        )
    )
    return tools