from __future__ import annotations

import asyncio
import sys
import json
import logging

from pathlib import Path

root_path = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(root_path))

from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console

from examples.vacuum_cleaner.common.api.HooverEnvironmentAPI import HooverEnvAPI

from autogen.src.agent.llm_utility_based_reason_agent import LLMUtilityBasedReasonVacuumCleaner
from autogen.src.contexts.llm_utility_based_raw_data import LLMUtilityContextRawData
from autogen.src.prompts.v1.system_prompts import LLM_UTILITY_BASED_PROMPT_STRICT_CALCULATES_EU
from autogen.src.tools.main_tools import get_all_main_tools
from autogen.src.config.model_config import get_think_model_client
from autogen.src.config.logging_config import setup_hoovers_logging

# Configuration constants
MAX_TURNS = 20
MAX_TOOL_ITERATIONS = 1 # or more
CELLS_TO_CLEAN = 3

FILE_PATH = "autogen/src/data/states/llm_utility_based_reason/llm_utility_based_reason_robot_status.json"

async def main():
    """
    Main execution for LLM utility-based Agent cleaning simulation
    Uses a world model for decision making
    """
    setup_hoovers_logging(
        debug_modules=[
            'autogen.src.agents', 
            'autogen.src.contexts'
        ], 
        log_level=logging.DEBUG,
        log_file="autogen/src/data/logs/utility_reasoning_agent.log"
    )

    state_file = Path(FILE_PATH)
    
    async with HooverEnvAPI() as api:
        try:
            # Initialize model client and tools
            model_client = get_think_model_client() # enable thoughts for gemini LLM
            tools = get_all_main_tools(api)

            # Create Utility-Based context (maintains world model)
            context = LLMUtilityContextRawData(
                cells_to_clean=3,
                move_success_prob=0.9,
                debug=True
            )
            
            # Create Utility-Based cleaning Agent
            robot = LLMUtilityBasedReasonVacuumCleaner(
                name="UtilityBasedReasoningAgent",
                api=api,
                context=context,
                system_prompt=LLM_UTILITY_BASED_PROMPT_STRICT_CALCULATES_EU,
                model_client=model_client,
                tools=tools,
                # workbench=None, # no workbench needed if tools are defined
                # execute_tools_in_parallel=False, # default get_model_client (e.g. 'gemini-2.5-flash-lite') does not support parallel tool calls
                max_tool_iterations=MAX_TOOL_ITERATIONS,
                debug=True,
            )

            # Load persistent world model if available
            if state_file.exists():
                try:
                    with open(state_file, 'r') as f:
                        saved_state = json.load(f)
                    await robot.load_state(saved_state)
                    print(f"Status is loaded from: {state_file}")
                except Exception as e:
                    print(f"Error in loading status: {e}")
                    print("Starting without a previous status...")


            # Set up termination condition
            termination = TextMentionTermination("TERMINATE")

            # Create team for utility-based exploration and cleaning
            team = RoundRobinGroupChat(
                participants=[robot],
                termination_condition=termination,
                max_turns=MAX_TURNS
            )
            
            # Run the utility-based agent
            await Console(team.run_stream(task="Start your cleaning cycle"))
        
        except Exception as e:
            logging.error(f"Error during agent execution: {e}", exc_info=True)
            raise
        
        finally:
            # Save world model for future sessions
            try:
                current_state = await robot.save_state()
                with open(state_file, 'w') as f:
                    json.dump(current_state, f, indent=2)
                print(f"Status found in path: {state_file}")
            except Exception as e:
                print(f"Error in saving status: {e}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nLLM utility-based cleaning Agent execution interrupted")
        print("\nWorld model will be preserved for next session")
    except Exception as e:
        print(f"\nError during Utility-Based Agent execution: {e}")
        import traceback
        traceback.print_exc()