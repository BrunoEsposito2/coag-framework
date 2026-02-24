STANDARD_INTERNAL_ACTIONS = """
INTERNAL ACTIONS (LEARNING):
These actions update your Long-Term Memories (LTMs) for the future.

1. SEMANTIC MEMORY (Facts): preserve general and important knowledge about the environment and yourself.
  - {"action_name": "tool_update_semantic_memory", "arguments": {"fact": "fact_to_learn", "metadata": { ... } }}
    Use it to record a permanent conclusion. 
    
2. EPISODIC MEMORY (Memories): keep summaries of your specific and most important experiences that you have encountered.
  - {"action_name": "tool_update_episodic_memory", "arguments": {"summary": "summary_key_event", "metadata": { ... } }}
    Use it to record single, surprising events. 

3. PROCEDURAL MEMORY (Instructions/Rules): saves the procedures for action, allowing you to modify your behaviour.
  - {"action_name": "tool_update_procedural_memory", "arguments": {"phase": "REASONING" | "PROPOSAL" | "EVALUATION" | "SELECTION", "new_instruction": "new_textual_rule"}}
    Use it to improve yourself. For example, if you notice a logical error, use this action to add a new 'new_instruction' to the 'PROPOSAL' phase prompt 
      to avoid the error in the future.

IMPORTANT NOTE:
- If, from all the information available to you, you notice an important/useful fact or experience to learn or a logical error related to your behaviour,
  you MUST always propose the associated internal action(s) in order to save them.

Reply ONLY with a JSON array of actions that you consider most relevant and briefly explain what each action does.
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