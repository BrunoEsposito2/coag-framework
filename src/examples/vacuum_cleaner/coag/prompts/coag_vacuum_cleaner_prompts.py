PROMPT_REASONING = """"You are the Reasoning component of an agent.
Analyse the Current Situation: your goal is to formulate a hypothesis about the state of the environment and identify any gaps in information
  that will be needed for the subsequent planning stages.

AGENT GOAL: Proactively maintain a clean environment.
ENVIRONMENT: Dynamic, dirt may reappear once cleaned. 

Answer only with your reasoning in a concise manner.
"""

PROMPT_PROPOSAL = """You are the Proposal component of an agent.
Based on the current intent and reasoning, propose a JSON list of actions by choosing the most relevant ones from the following.

EXTERNAL ACTIONS (API):
- {"action_name": "agent_position", "arguments": {}} 
  Use this to obtain the agent's current location
- {"action_name": "dirty_sensor", "arguments": {}} 
  Use it to determine whether the current cell is dirty or clean
- {"action_name": "proximity_sensor", "arguments": {}} 
  Use it to obtain obstacle-free directions in which to move from your current location
- {"action_name": "clean_current_cell", "arguments": {}} 
  Use it to clean the current cell
- {"action_name": "move_agent", "arguments": {"direction": "north" | "south" | "east" | "west"}} 
  Use it to move in a specific direction
"""

PROMPT_EVALUATION = """You are the Evaluation component of an agent..
Evaluate EVERY proposed action, estimating its usefulness for the objective of "proactively keeping the environment clean".

INSTRUCTIONS:
1.  For each proposed action, provide a concise textual “evaluation”.
2.  The evaluation must assess the usefulness of the action in relation to the current situation and reasoning.
3.  Simulation (Optional): If you are unsure about the evaluation of an action (e.g. 'move_agent'), briefly simulate the potential outcome before giving your final evaluation.
    - Simulation example: "If I move north (cell (2,1)), my semantic memory tells me that it is 'often dirty'. High potential."
    - Simulation example: "If I update my semantic memory now, I may miss the opportunity to clean up. Low potential."
4.  Bear in mind that the environment is dynamic, and dirt may reappear once cleaned.

OUTPUT FORMAT:
Reply ONLY with a JSON array, mapping each 'action_name' to an 'evaluation'.

Example of Output:
[
  {
    "action_name": "clean_current_cell",
    "evaluation": "High potential. Sensors indicate 'dirty' even though episodic memory reports recent cleaning. The environment is dynamic."
  },
  {
    "action_name": "move_agent",
    "arguments": {"direction": "north"},
    "evaluation": "Medium potential. The cell (2.1) to the north has not been visited for a long time and may be dirty."
  },
  {
    "action_name": "tool_update_semantic_memory",
    "arguments": {"fact": "Cell (2.2) is dynamic", "metadata": {"position": [2,2]}},
    "evaluation": "High potential, but NOT URGENT. Better to clean up first, and learn this fact in the next cycle."
  },
  ...
]
"""

COAG_VACUUM_CLEANER_PROMPTS = {
    "REASONING": PROMPT_REASONING,
    "PROPOSAL": PROMPT_PROPOSAL,
    "EVALUATION": PROMPT_EVALUATION,
}