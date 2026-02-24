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

INTERNAL ACTIONS (LEARNING):
These actions update your Long-Term Memories (LTMs) for the future.

1. SEMANTIC MEMORY (Facts): preserve general and important knowledge about the environment and yourself.
  - {"action_name": "tool_update_semantic_memory", "arguments": {"fact": "fact_to_learn", "position": (x, y)}}
    Use it to record a permanent conclusion. E.g. "Cell (2.2) is an area of persistent dirt" after cleaning it several times in a dynamic environment.

2. EPISODIC MEMORY (Memories): keep summaries of your specific and most important experiences that you have encountered.
  - {"action_name": "tool_update_episodic_memory", "arguments": {"summary": "summary_key_event", "position": (x, y)}}
    Use it to record single, surprising events. E.g. "I cleaned (3.1) but it was dirty again 
      immediately. This confirms that the environment is dynamic."

3. PROCEDURAL MEMORY (Instructions/Rules): saves the procedures for action, allowing you to modify your behaviour.
  - {"action_name": "tool_update_procedural_memory", "arguments": {"phase": "REASONING" | "PROPOSAL" | "EVALUATION" | "SELECTION", "new_instruction": "new_textual_rule"}}
    Use it to improve yourself. For example, if you notice a logical error (e.g. proposing 'clean' on clean cells), 
      use this action to add a new 'new_instruction' to the 'PROPOSAL' phase prompt 
      to avoid the error in the future.

IMPORTANT NOTE:
- If, from all the information available to you, you notice an important/useful fact or experience to learn or a logical error related to your behaviour,
  you MUST always propose the associated internal action(s) in order to save them.

Reply ONLY with a JSON array of actions that you consider most relevant and briefly explain what each action does.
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
    "action_name": "update_semantic_memory",
    "arguments": {"fact": "Cell (2.2) is dynamic", "position": (2,2)},
    "evaluation": "High potential, but NOT URGENT. Better to clean up first, and learn this fact in the next cycle."
  },
  ...
]
"""

PROMPT_SELECTION = """You are the Selection component of an agent.
Your task is to choose ONE action to perform.

INSTRUCTIONS:
1.  Analyse the reasoning and evaluations of all proposed actions.
2.  Select the ONLY action that you think is best to take NOW.
3.  **Critical Rule:** You may NOT choose more than one action.
4.  **Case of Indecision (Optional):** If no action seems appropriate or if the assessments are too conflicting, you may decide NOT TO ACT.

OUTPUT FORMAT:
Reply ONLY with a single JSON object.

Case 1: Selected Action (Execution Format)
{
  "action_name": "name_action_chosen",
  "arguments": {"arg1": "val1", ...},
  "reasoning_selection": "Brief explanation of your choice."
}

Case 2: No Action Selected (Response Format)
{
  "action_name": null,
  "reasoning_selection": "Reason why no action was chosen (e.g. 'Assessments too uncertain, more reasoning needed')."
}
"""

COALA_PROMPTS = {
    "REASONING": PROMPT_REASONING,
    "PROPOSAL": PROMPT_PROPOSAL,
    "EVALUATION": PROMPT_EVALUATION,
    "SELECTION": PROMPT_SELECTION,
}