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
from coag.src.agent.llm_coag_agent import LLMDrivenCoagAgent
from examples.vacuum_cleaner.coag.contexts.coag_vacuum_cleaner_context import CoagVacuumCleanerContext
from tools.main_tools import get_all_main_tools

# Let's import the CoAG prompts (Procedural Memory)
from prompts.system_prompts import COAG_VACUUM_AGENT_PROMPT
from prompts.coag_vacuum_cleaner_prompts import COAG_VACUUM_CLEANER_PROMPTS

from coag.src.config.model_config import get_think_model_client
from coag.src.config.ollama_model_config import get_openai_model_via_ollama
from coag.src.config.logging_config import setup_hoovers_logging

# Configuration constants
MAX_TURNS = 30 
FILE_PATH = "coag/src/data/states/coag/coag_agent_memory.json"

async def main():
    """
    Main execution for the CoAG agent.
    """
    setup_hoovers_logging(
        debug_modules=[
            'coag.src.agent', 
            'coag.src.contexts',
            'examples.vacuum_cleaner.coag.contexts',
        ], 
        log_level=logging.DEBUG, # INFO or DEBUG
        log_file="coag/src/data/logs/coag_agent.log" # saving logs to this path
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
            
            # 2. Create the CoAG Agent
            robot = LLMDrivenCoagAgent(
                name="COAG_Agent",
                model_client=model_client,
                procedural_prompts=COAG_VACUUM_CLEANER_PROMPTS,
                context=CoagVacuumCleanerContext(last_n_events=10, debug=True),
                tools=external_tools,
                episodic_k=5,
                semantic_k=5,
                retrieval_threshold=0.4,
                system_prompt=COAG_VACUUM_AGENT_PROMPT,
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
            
            logger.info("Starting the CoAG Agent...")
            await Console(team.run_stream(task="Start your task of cleaning and learning."))
        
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
        print("\nCoAG Agent execution interrupted.")
    except Exception as e:
        print(f"\nError during execution: {e}")
        import traceback
        traceback.print_exc()