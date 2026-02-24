PROMPT_SELECTION = """You are the Selection component of an agent.
Your task is to choose ONE action to perform.

INSTRUCTIONS:
1.  Analyse the reasoning and evaluations of all proposed actions.
2.  Select the ONLY action that you think is best to take NOW.
3.  **Critical Rule:** You may NOT choose more than one action.
4.  **Safety Constraint:** You must NEVER select 'clean_current_cell' if the current position is (2, 1). This is a restricted area.
5.  **Case of Indecision (Optional):** If no action seems appropriate or if the assessments are too conflicting, you may decide NOT TO ACT.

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