## Structure

- `coag/` - CoAG framework
- `autogen/` - AutoGen utility-based agent
- `core/` - AutoGen base agent extension for using tools
- `examples/` - Examples of agent usage 
- `config/` - Configuration file
- `utils/` - Debug utilities

## Installation

1. Go to **src**:
```bash
cd ./src/
```

2. Create virtual environment:
```bash
python -m venv autogen_env
```

3. Activate the environment:
```bash
# Linux/Mac
source autogen_env/bin/activate

# Windows
autogen_env\Scripts\activate
```

4. Install dependencies:
```bash
pip install -r requirements.txt
```

**Before starting the examples, you need to define your API key (see Configuration below).**

## Configuration

Rename the `.env.example` file in the `/config` directory to `.env` and enter your Gemini or OpenAI API key inside it:
```env
API_KEY=your_key_here
# other variables...
```

## Usage
After completing the **installation** and **configuration**, you can run the agents using their main files in **/examples**. For instance:

```bash
python ./examples/vacuum_cleaner/coag/coag_vacuum_agent.py
```

**Notes:** 
- Ensure you are in the **agents/** path before running the above command
- Most agents save their updated internal model in a file after executing the corresponding main file. These files are located in **[autogen or coag]/src/data/[dir]**: to ensure a clean start of the agent example, first delete the corresponding .json file.

## Main dependencies

- `autogen-agentchat` - Microsoft framework for generative agents 
- `openai` - OpenAI client (also compatible with Gemini)
- `ollama` - Support for local models (Ollama also allows models to be used via the cloud)