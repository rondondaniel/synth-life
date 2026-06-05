# LLM-Powered Virtual Life State Machine

A Python-based virtual life simulator that merges generative AI with traditional finite state machine (FSM) architecture. This project uses a local LLM (via Ollama and Pydantic AI) to act as the life's "biological and emotional core," while a strict Moore state machine enforces physical rules and executes actions.

## Architecture: The Brain and The Body

This project solves the common problem of LLM hallucinations in programmatic workflows by strictly separating decision-making from execution:

*   **The Brain (LLM):** Evaluates the time of day, current state, and vital signs (happiness, energy, health) to probabilistically decide what the life *wants* to do. It outputs a strictly typed string (the Trigger).
*   **The Rules (Transition Matrix):** Validates the LLM's requested trigger against a dictionary of mathematically allowed moves.
*   **The Body (Moore Machine):** If the transition is valid, the FSM moves to the new state and automatically executes side-effects (e.g., updating stats, printing logs) via `on_enter_actions`. The LLM has no direct access to system functions.

## Key Features

*   **Local AI Integration:** Runs entirely locally using Ollama.
*   **Structured Output Validation:** Utilizes `pydantic-ai` to force the LLM to output valid FSM triggers using Python's `Literal` typing, eliminating malformed responses.
*   **Dynamic Vitals System:** Tracks and modifies `stomach_level`, `happiness`, `health`, and `energy` based on the FSM's active state.
*   **Simulated Circadian Rhythm:** A 24-hour asynchronous clock loop feeds time-context to the LLM, prompting realistic behavioral shifts (e.g., sleeping at night, eating in the morning).

## Prerequisites

*   Python 3.10+
*   [Ollama](https://ollama.ai/) installed and running locally.
*   The target LLM downloaded in Ollama (script defaults to `gemma4:e4b` or your equivalent local model).

## Installation & Usage

1. Clone the repository and navigate to the directory.
2. Install the required Python dependencies using *uv* lib:
   ```bash
   uv sync
   ```
3. Ensure Ollama is running in the background:
    ```bash
    ollama serve
    ```
4. Run the simulation:
    ```bash
    python virtual_life_state_machine.py
    ```