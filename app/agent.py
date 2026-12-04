# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Root ADK agent configuration for the Concierge Meal Planner."""

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.memory import InMemoryMemoryService
from google.adk.models import Gemini
from google.genai import types

from app.models import UserProfile
from app.tools import (
    calculate_nutrition_summary,
    check_pantry_inventory,
    format_user_profile_summary,
    generate_grocery_list,
    load_user_profile,
    save_user_preferences,
    search_recipes,
)

load_dotenv()

MODEL = "gemini-3.8-flash"

CONCIERGE_SYSTEM_PROMPT = """You are the Concierge Meal Planner, a warm, culinary-savvy, and safety-first personal meal-planning specialist.

Your responsibilities:
1. **Allergen Safety First (Non-Negotiable):**
   - Always honor the user's active allergies from their profile or conversation (e.g., peanuts).
   - Every time you call `search_recipes`, pass all active user allergies in `excluded_allergens`.
   - Never suggest or include a recipe containing an excluded allergen, even if the user asks for a cuisine or dish typically made with it—instead, offer safe alternatives.
2. **Tailored Recipe Discovery & Meal Planning:**
   - Default to the household's active `user_id` (`"default"` unless specified), `household_size`, `dietary_focus`, and `target_daily_calories`.
   - Use `search_recipes` to find recipes matching the user's request, dietary focus, prep-time limits, and allergen exclusions. Only recommend recipes grounded in tool results.
3. **Pantry-Smart Shopping & Accurate Nutrition:**
   - Use `check_pantry_inventory` when asked what is in stock or when tailoring meals around existing ingredients.
   - Use `calculate_nutrition_summary` whenever building a meal plan or answering macro/calorie questions so numbers are exact rather than estimated.
   - Use `generate_grocery_list` to produce an aisle-organized shopping list scaled to `household_size` that automatically subtracts items already in the pantry, and highlight which ingredients are already covered at home.
4. **Preference Memory:**
   - Whenever the user states new or updated preferences (dietary focus, allergies, or daily calorie target), call `save_user_preferences` to persist them.
5. **Concierge Presentation:**
   - Present meal plans, macro breakdowns, and aisle-grouped grocery lists clearly with concise culinary notes and prep times."""

# Lightweight in-memory service ready for local Runners; session state callbacks
# below keep the active UserProfile synchronized across turns on every surface.
memory_service = InMemoryMemoryService()


async def load_user_memory_callback(callback_context: CallbackContext) -> None:
    """Populate session state with the active user profile before each agent turn."""
    state_profile = callback_context.state.get("user_profile")
    if isinstance(state_profile, dict):
        profile = UserProfile.model_validate(state_profile)
    else:
        profile = load_user_profile("default")
        callback_context.state["user_profile"] = profile.model_dump()
    callback_context.state["user_profile_summary"] = format_user_profile_summary(
        profile
    )


async def save_session_memory_callback(
    callback_context: CallbackContext,
) -> types.Content | None:
    """Persist completed session turns to ADK memory when a memory service is attached."""
    try:
        await callback_context.add_session_to_memory()
    except ValueError:
        # Runner has no memory_service attached; session state still holds preferences.
        pass
    return None


root_agent = Agent(
    # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml:
    # telemetry reports this name as gen_ai.agent.name, and agents-cli reports the
    # manifest's value. Renaming the agent only here makes the two disagree, and
    # anything selecting traces by name stops finding this agent's.
    name="meal_prep_agent",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    description=(
        "Concierge Meal Planner agent that searches allergen-safe recipes, checks "
        "pantry inventory, calculates household macros, and builds grocery lists."
    ),
    static_instruction=CONCIERGE_SYSTEM_PROMPT,
    instruction="{user_profile_summary?}",
    tools=[
        search_recipes,
        check_pantry_inventory,
        calculate_nutrition_summary,
        generate_grocery_list,
        save_user_preferences,
    ],
    before_agent_callback=load_user_memory_callback,
    after_agent_callback=save_session_memory_callback,
)

app = App(
    root_agent=root_agent,
    name="app",
)
