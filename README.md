# CoAG Framework

This repository contains the code and case study scenarios related to **Cognitive AutoGen (CoAG)**, a prototype framework designed to implement generative agents with principles derived from cognitive architectures. Based on the **CoALA (Cognitive Architectures for Language Agents)** architecture, the framework leverages the foundations and modularity of **Microsoft AutoGen**.

## Repository Structure


* **`src/`**:
  * **CoAG**: the prototype framework (`src/coag/`)
  * **Pure Generative Baseline (Utility-Based Agent)**: AutoGen's standard approach to implement the vacuum cleaner agent, based on expected utility calculation (`src/examples/vacuum_cleaner/autogen/`)
  * **CoAG Agent**: implementation of the vacuum cleaner agent using the framework (`src/examples/vacuum_cleaner/coag/`)
* **`case_study/`**: contains all logs and configurations used to evaluate agent architectures
* **`dynamic_vacuum_world/`**: contains the backend and frontend of the simulated environment


Please refer to the specific README files in each folder for installation instructions.

## Requirements

- Python 3.x
- Node.js 18+