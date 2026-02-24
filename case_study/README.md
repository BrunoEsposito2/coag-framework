# Case Study: Dynamic Vacuum World - Settings and Results

This directory contains the code used to test the various scenarios, the execution logs, and the configurations used to compare the agents.

## Content

* **CoALA agent**: here is a first custom implementation with which the various scenarios were executed and validated. The version of this agent, re-engineered using the CoAG framework, can be found at `coag-framework/src/examples/vacuum_cleaner/coag`
* **Directory `/agents`**: main source files used to instantiate and execute the two agents in question during this case study
* **Scenarios and Results**: contains folders dedicated to each of the scenarios considered for analysis
  * *Scenario A* (Physical Reactivity)
  * *Scenario B* (Persistence of Intent)
  * *Scenario C* (Resistance to Hallucinations)
  * *Scenario D* (Evolution of Requirements)
  
  For each scenario, the **complete logs resulting** from the execution are available. Furthermore, **for scenarios B, C, and D**, the file for the **initial setting** of each agent is available.