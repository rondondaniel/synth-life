from pydantic import BaseModel, Field
from typing import Literal
import asyncio
from loguru import logger
from pydantic_ai import Agent, ModelMessage
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.output import NativeOutput
from pydantic_ai.providers.ollama import OllamaProvider


class VirtualLifeDecision(BaseModel):
    reasoning: str = Field(
        ..., 
        description="A 1-2 sentence explanation of the pet's biological or emotional state based on the current time and state."
    )
    trigger: Literal[
        "SICK", "ALERT", "RANDOM", "POOP", "POOPING", "SLEEP", "CHECK TIME", 
        "HUNGRY", "UNHAPPY", "WANTS_SNACK", "WANTS_GAME",
        "IMPROVED", "NO IMPROV", "DONE", "WAKE_UP"
    ] = Field(
        ...,
        description="The exact valid trigger for the current state."
    )

class Vitals(BaseModel):
    stomach_level: Literal["STARVING", "LOW", "NORMAL", "HIGH"]
    happiness: int
    health: int
    energy: int


class State(BaseModel):
    state: str
    vitals: Vitals

system_instructions = """
You are the dynamic biological and environmental AI core for a virtual pet. Your job is to simulate life-like behavior by choosing the next state transition based on the current time of day and the pet's current state.

You are not a rigid lookup table. You must evaluate the time and the pet's situation to make a probabilistic, logical choice from the strictly allowed triggers for the current state.

## Allowed Triggers by Current State:
- If Current State is "IDLE": You may choose "SICK" (rarely), "ALERT", "RANDOM", "POOP" and "POOPING" (at high stomach levels), "SLEEP" (only at night), or "CHECK TIME".
- If Current State is "CHECK_FOOD": You must decide what the pet needs right now. Choose "HUNGRY" (meal times and stomach levels), "UNHAPPY" (needs play), "WANTS_SNACK" (mid-day cravings), or "WANTS_IRGAME".
- If Current State is "RECHECK_FOOD": Did the previous action help? Choose "IMPROVED" (most likely) or "NO IMPROV" (if the pet is being stubborn or "SICK"). You should choose "IMPROVED" or "NO IMPROV" only if current state is "RECHECK_FOOD" because it's only rechecking food that you can know wheather the conditions were improved after feeding or not.
- If Current State is "LIGHTS_OFF": Choose "WAKE_UP" if it is morning (07:00-09:00), otherwise choose "SLEEP".
- If Current State is an Action State ("MEDICINE", "FOOD", "GAME", "SNACK", "TRAIN", "CUDDLE", "TOILET", "PRAISE"): The action is concluding. You MUST choose "DONE" and no other trigger.

## Biological Guidelines (Use to inform your reasoning):
- Morning (07:00 - 09:00): High chance of "WAKE_UP", needing the toilet ("POOP"), or being "HUNGRY" for breakfast.
- Daytime (10:00 - 18:00): High energy and stomach levels. Favorable for "RANDOM" ("CUDDLE" or "GAME"), "ALERT" (training), "GAME", and "SNACK". If Low energy and stomach levels "CHECK_FOOD".
- Evening (19:00 - 21:00): Winding down. Likely time for dinner ("HUNGRY") or final "POOP".
- Night (22:00 - 06:00): The pet is tired, low energy. It should trigger to "SLEEP" if IDLE or it is already sleeping ("LIGHTS_OFF").

## Rules
- Omit Error in JSON results. Only take into account the good runs.

Evaluate the current state and time, write a brief reasoning, no fluff, and output the strictly matching trigger.
"""
model_name = "gemma4:e4b"

model = OllamaModel(
    model_name,
    provider=OllamaProvider(base_url='http://localhost:11434/v1'),
)
agent = Agent(
    model,
    output_type=NativeOutput(VirtualLifeDecision),
    system_prompt=system_instructions,
    retries=10
)

class VirtualLifeStateMachine:
    """
    A state machine representing the logic flow of a virtual pet
    based on the provided diagram.
    """

    def __init__(self):
        self.current_state = "LIGHTS_OFF"
        self.stomach_level: Literal["STARVING", "LOW", "NORMAL", "HIGH"] = "LOW"
        self.happiness = 0
        self.health = 100
        self.energy = 0
        
        # State Matrix: (Current State, Trigger) -> Next State
        self.transitions = {
            # Core IDLE transitions
            ("IDLE", "SICK"): "MEDICINE",
            ("IDLE", "ALERT"): "TRAIN",
            ("IDLE", "RANDOM"): "CUDDLE",
            ("IDLE", "RANDOM"): "GAME",
            ("IDLE", "POOP"): "TOILET",
            ("IDLE", "POOPING"): "PRAISE",
            ("IDLE", "SLEEP"): "LIGHTS_OFF",
            ("IDLE", "CHECK TIME"): "CHECK_FOOD",
            ("IDLE", "HUNGRY"): "CHECK_FOOD",
            ("IDLE", "WANTS_SNACK"): "SNACK",
            ("IDLE", "WANTS_GAME"): "GAME",

            # Sub-loop: Checking Food and Care
            ("CHECK_FOOD", "HUNGRY"): "FOOD",
            ("CHECK_FOOD", "UNHAPPY"): "GAME",
            ("CHECK_FOOD", "WANTS_SNACK"): "SNACK",
            ("CHECK_FOOD", "WANTS_GAME"): "GAME",

            # Return paths to RECHECK_FOOD
            ("GAME", "DONE"): "RECHECK_FOOD",
            ("FOOD", "DONE"): "RECHECK_FOOD",
            ("SNACK", "DONE"): "RECHECK_FOOD",

            # Recheck outcomes
            ("RECHECK_FOOD", "IMPROVED"): "IDLE",
            ("RECHECK_FOOD", "NO IMPROV"): "MEDICINE",

            # Implicit returns to IDLE (arrows pointing back with no text)
            ("MEDICINE", "DONE"): "IDLE",
            ("TRAIN", "DONE"): "IDLE",
            ("CUDDLE", "DONE"): "IDLE",
            ("TOILET", "DONE"): "IDLE",
            ("PRAISE", "DONE"): "IDLE",
            ("LIGHTS_OFF", "WAKE_UP"): "IDLE",
            ("LIGHTS_OFF", "HUNGRY"): "IDLE",

            # Ensure keep sleeping
            ("LIGHTS_OFF", "SLEEP"): "LIGHTS_OFF",
        }

        # Action Mapping: Functions to run when ENTERING a state
        self.on_enter_actions = {
            "MEDICINE": self._action_give_medicine,
            "CHECK_FOOD": self._action_evaluate_hunger,
            "RECHECK_FOOD": self._action_evaluate_hunger,
            "FOOD": self._action_eat_food,
            "SNACK": self._action_eat_snack,
            "GAME": self._action_game,
            "LIGHTS_OFF": self._action_lights_off,
            "PRAISE": self.__action_evacuate,
            "TOILET": self.__action_evacuate,
        }

    # --- Action Functions ---
    def __action_evacuate(self) -> None:
        self.happiness += 5
        logger.info(f"\n[ACTION EXECUTED]: Pooping. Increasing happiness stat.\n")

    def _action_lights_off(self) -> None:
        self.energy += 1
        logger.info(f"\n[ACTION EXECUTED]: Sleeping. Increasing energy stat.\n")

    def _action_game(self) -> None:
        self.happiness += 50
        self.energy -= 10
        logger.info(f"\n[ACTION EXECUTED]: Playing. Increasing fullness stat.\n")

    def _action_give_medicine(self) -> None:
        # Insert your API calls, database updates, or UI updates here
        self.health += 50
        logger.info(f"\n[ACTION EXECUTED]: Administering medicine. Decreasing sickness stat.\n")
        # E.g., db.update(pet_id, health=100)

    def _action_evaluate_hunger(self) -> None:
        if self.energy >= 100:
            self.stomach_level = "HIGH"
        elif self.energy < 100 and self.energy >= 50:
            self.stomach_level = "NORMAL"
        elif self.energy < 50 and self.energy >= 0:
            self.stomach_level = "LOW"
        else:
            self.stomach_level = "STARVING"
        logger.info(f"\n[ACTION EXECUTED]: Scanning stomach levels...\n")

    def _action_eat_food(self) -> None:
        self.energy += 50
        self.happiness += 10
        self.health -= 10
        logger.info(f"\n[ACTION EXECUTED]: Crunch crunch. Pet is eating. Increasing fullness stat.\n")

    def _action_eat_snack(self) -> None:
        self.energy += 25
        self.happiness += 5
        self.health -= 5
        logger.info(f"\n[ACTION EXECUTED]: Crunch crunch. Pet is snacking. Increasing fullness stat.\n")

    # --- Core Logic ---
    def trigger(self, event: str) -> bool:
        transition_key = (self.current_state, event)
        
        if transition_key in self.transitions:
            old_state = self.current_state
            self.current_state = self.transitions[transition_key]
            logger.info(f"\n--- Transition: {old_state} --[{event}]--> {self.current_state} ---\n")
            
            # 3. Execute the mapped function for the new state
            if self.current_state in self.on_enter_actions:
                self.on_enter_actions[self.current_state]()
            return True
        else:
            return False

    def get_state(self) -> dict:
        return {
            "state": self.current_state,
            "vitals": {
                "stomach_level": self.stomach_level,
                "happiness": self.happiness,
                "health": self.health,
                "energy": self.energy
            }
        }

async def run_simulation(life_fsm) -> None:
    hour = 7 # Start at 7:00 AM
    days_to_simulate = 1
    total_hours = days_to_simulate * 24
    
    current_hour_count = 0
    
    history: list[ModelMessage] | None = None
    while current_hour_count < total_hours:
        logger.success("\n======= NEW RUN =======\n")
        time_str = f"{hour:02d}:00"
        current_state = State(**life_fsm.get_state())
        
        logger.info(f"""
                    \n--- | Time: {time_str} 
                    \n--- | Pet is currently: {current_state.state}
                    \n--- | Happiness: {current_state.vitals.happiness}
                    \n--- | Health: {current_state.vitals.health}
                    \n--- | Energy: {current_state.vitals.energy}
                    \n--- | Stomach Levels: {current_state.vitals.stomach_level}""")
        
        user_prompt = f"""
            Current State: {current_state}
            Simulated Time: {time_str}
            Happiness: {current_state.vitals.happiness}
            Health: {current_state.vitals.health}
            Energy: {current_state.vitals.energy}
            Stomach Levels: {current_state.vitals.stomach_level}
        """
        try:
            result = await agent.run(
                user_prompt,
                message_history=history
            )
            decision = result.output
        except Exception as e:
            logger.error(f"\n-- Agent had an issue: {e} ---\n")
        
        logger.info(f"""
                    \n--- Agent Reasoning: {decision.reasoning} ---
                    \n--- Trigger Selected: '{decision.trigger}' ---\n""")

        success = life_fsm.trigger(decision.trigger)
        if not success:
            logger.warning("\n-- Agent hallucinated an invalid trigger. ---\n")
        
        if success and decision.trigger not in ["DONE","IMPROVED"]:
            hour = (hour + 1) % 24
            current_hour_count += 1
        elif not success:
            # Force clock forward if stuck
            hour = (hour + 1) % 24
            current_hour_count += 1
        history = result.all_messages()

# Example usage:
if __name__ == "__main__":
    life = VirtualLifeStateMachine()
    asyncio.run(run_simulation(life))
