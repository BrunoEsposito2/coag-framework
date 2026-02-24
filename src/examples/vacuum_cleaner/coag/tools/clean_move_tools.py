from autogen_core.tools import FunctionTool
from api.HooverEnvironmentAPI import HooverEnvAPI


def get_clean_move_tools(api: HooverEnvAPI) -> list:
    """
    Get the list of tools available for the cleaning robot.
    
    Args:
        api: The cleaning environment API instance
        
    Returns:
        List of FunctionTool objects
    """
    return [
        FunctionTool(
            api.move_agent,
            description="Moves the agent in a possible direction (nord, sud, est, ovest)",
        ),
        FunctionTool(
            api.clean_current_cell,
            description="Cleans the current cell if it contains dirt",
        ),
    ]