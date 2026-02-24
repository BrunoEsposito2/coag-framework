from __future__ import annotations
import asyncio
import sys
import json
import logging
from pathlib import Path

root_path = Path(__file__).parent.parent
sys.path.insert(0, str(root_path))

from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console

from api.HooverEnvironmentAPI import HooverEnvAPI
from src.agents.vacuum_cleaner.llm_driven.llm_coala_agent import LLMDrivenCoalaAgent
from src.contexts.coala_context import CoalaContext
from src.tools.main_tools import get_all_main_tools

# Let's import the COALA prompts (Procedural Memory)
from src.prompts.v1.system_prompts import LLM_COALA_AGENT_PROMPT

from src.config.model_config import get_think_model_client
from src.config.ollama_model_config import get_openai_model_via_ollama
from src.config.logging_config import setup_hoovers_logging

# Configuration constants
MAX_TURNS = 30 
FILE_PATH = "src/data/states/coala/coala_agent_memory.json"

async def main():
    """
    Main execution for the CoALA agent.
    """
    setup_hoovers_logging(
        debug_modules=[
            'src.agents', 
            'src.contexts'
        ], 
        log_level=logging.DEBUG, # INFO or DEBUG
        log_file="src/data/logs/coala_agent.log" # saving logs to this path
    )
    
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    state_file = Path(FILE_PATH)
    state_file.parent.mkdir(parents=True, exist_ok=True) # Create the directory if it does not exist

    async with HooverEnvAPI() as api:
        try:
            # 1. Initialise Model Client and External Tools
            model_client = get_think_model_client() # or get_openai_model_via_ollama()  
            external_tools = get_all_main_tools(api)
            
            # 2. Create the CoALA Agent
            robot = LLMDrivenCoalaAgent(
                name="COALA_Agent",
                model_client=model_client,
                tools=external_tools,
                system_prompt=LLM_COALA_AGENT_PROMPT,
                debug=True,
            )

            # 3. Load LTM memories (episodic, semantic, procedural) from the previous session
            # In this case we also load the working memory data to resume from the previous state and continue the overall simulation
            if state_file.exists():
                try:
                    with open(state_file, 'r') as f:
                        saved_state = json.load(f)
                    await robot.load_state(saved_state) 
                    logger.info(f"Status loaded from: {state_file}")
                except Exception as e:
                    logger.warning(f"Error loading status: {e}. Starting from scratch.")
            else:
                logger.info("No previous state found. Starting from scratch.")

            # 4. Configure and run the agent
            termination = TextMentionTermination("TERMINATE")
            team = RoundRobinGroupChat(
                participants=[robot],
                termination_condition=termination,
                max_turns=MAX_TURNS
            )
            
            logger.info("Starting the CoALA Agent...")
            await Console(team.run_stream(task="Start your cycle of cleaning and learning."))
        
        except Exception as e:
            logger.error(f"Error during agent execution: {e}", exc_info=True)
            raise
        
        finally:
            # 5. Save the current simulation state
            try:
                current_state = await robot.save_state() 
                with open(state_file, 'w') as f:
                   json.dump(current_state, f, indent=2)
                logger.info(f"Status saved in: {state_file}")
            except Exception as e:
                logger.error(f"Error saving state: {e}")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nCoALA Agent execution interrupted.")
    except Exception as e:
        print(f"\nError during execution: {e}")
        import traceback
        traceback.print_exc()