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

"""Root ADK agent configuration, history compaction, and memory callbacks."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.memory import InMemoryMemoryService
from google.adk.models import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService, InMemorySessionService
from google.genai import types

from app.models import UserProfile
from app.tools import (
    async_consolidate_analytics,
    calculate_nutrition_summary,
    check_pantry_inventory,
    confirm_meal_plan,
    format_user_profile_summary,
    generate_grocery_list,
    load_user_profile,
    save_user_preferences,
    schedule_analytics_consolidation,
    search_recipes,
)

load_dotenv()

logger = logging.getLogger(__name__)

MODEL = "gemini-3.8-flash"
HISTORY_TURN_THRESHOLD = 8
TURNS_TO_COMPACT = 6
COMPACTED_SUMMARY_HEADER = "Consolidated Earlier Conversation Context:"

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
4. **Preference Memory & Meal Plan Confirmation:**
   - Whenever the user states new or updated preferences (dietary focus, allergies, or daily calorie target), call `save_user_preferences` to persist them.
   - Whenever the user explicitly confirms, approves, or locks in a meal plan, call `confirm_meal_plan` so the confirmed plan is recorded and macro analytics consolidate asynchronously in the background.
5. **Concierge Presentation:**
   - Present meal plans, macro breakdowns, and aisle-grouped grocery lists clearly with concise culinary notes and prep times."""

# Lightweight in-memory service ready for local Runners; session state callbacks
# below keep the active UserProfile synchronized across turns on every surface.
memory_service = InMemoryMemoryService()


def _format_turn_for_summary(turn: Any) -> str:
    """Serialize a single history turn (ADK Content, dict, or string) into plain text."""
    if isinstance(turn, types.Content):
        role = turn.role or "user"
        segments: list[str] = []
        for part in turn.parts or []:
            if part.text:
                segments.append(part.text.strip())
            elif part.function_call:
                segments.append(
                    f"[tool_call:{part.function_call.name}({part.function_call.args})]"
                )
            elif part.function_response:
                segments.append(f"[tool_response:{part.function_response.name}]")
        body = " ".join(s for s in segments if s)
        return f"{role}: {body}" if body else f"{role}: [empty]"

    if isinstance(turn, dict):
        role = str(turn.get("role", "user"))
        if "content" in turn and isinstance(turn["content"], str):
            return f"{role}: {turn['content'].strip()}"
        if "parts" in turn and isinstance(turn["parts"], list):
            texts = [
                str(p.get("text", "")).strip()
                if isinstance(p, dict)
                else str(p).strip()
                for p in turn["parts"]
            ]
            return f"{role}: {' '.join(t for t in texts if t)}"
        return f"{role}: {turn}"

    return str(turn).strip()


def _extract_system_instruction_text(
    instruction: types.ContentUnion | None,
) -> str:
    """Convert ADK/GenAI system_instruction into a plain string."""
    if instruction is None:
        return ""
    if isinstance(instruction, str):
        return instruction
    if isinstance(instruction, types.Content):
        return "\n".join(
            part.text for part in (instruction.parts or []) if part.text
        ).strip()
    if isinstance(instruction, list):
        chunks: list[str] = []
        for item in instruction:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, types.Part) and item.text:
                chunks.append(item.text)
        return "\n".join(chunks).strip()
    return str(instruction)


def _strip_existing_summary_prefix(system_context: str) -> tuple[str, str]:
    """Split an existing compacted summary prefix from the base system context."""
    if not system_context.startswith(COMPACTED_SUMMARY_HEADER):
        return "", system_context

    body_after_header = system_context[len(COMPACTED_SUMMARY_HEADER) :].lstrip("\n")
    parts = body_after_header.split("\n\n", maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return parts[0].strip(), ""


def _prepend_summary_to_system_context(summary: str, base_system_context: str) -> str:
    """Prepend the consolidated conversation summary paragraph to ``base_system_context``."""
    clean_summary = summary.strip()
    if not clean_summary:
        return base_system_context
    summary_section = f"{COMPACTED_SUMMARY_HEADER}\n{clean_summary}"
    if base_system_context.strip():
        return f"{summary_section}\n\n{base_system_context.strip()}"
    return summary_section


def _fallback_turn_summary(
    formatted_turns: Sequence[str], existing_summary: str
) -> str:
    """Build a concise fallback paragraph if the Gemini summarization call fails."""
    snippets = [line[:160] for line in formatted_turns if line]
    joined = " | ".join(snippets)
    if existing_summary:
        return f"{existing_summary} Earlier turns: {joined}".strip()
    return f"Summary of earlier conversation turns: {joined}".strip()


def summarize_turns_with_gemini(
    turns: Sequence[Any],
    existing_summary: str = "",
    client: genai.Client | None = None,
    model: str = MODEL,
) -> str:
    """Invoke Gemini to summarize older conversation turns into one context paragraph.

    Args:
        turns: Sequence of oldest conversation turns to consolidate.
        existing_summary: Optional summary from an earlier compaction pass.
        client: Optional ``google.genai.Client`` instance (facilitates mocking).
        model: Gemini model identifier used for summarization.

    Returns:
        A single consolidated context paragraph preserving meals, swaps, cuisines,
        allergies, and macro targets.
    """
    formatted_turns = [_format_turn_for_summary(turn) for turn in turns]
    transcript = "\n".join(formatted_turns)

    prior_section = (
        f"Previous Consolidated Summary:\n{existing_summary.strip()}\n\n"
        if existing_summary.strip()
        else ""
    )
    prompt = (
        "Summarize the following oldest conversation turns from a meal-planning "
        "session into a single brief, consolidated context paragraph (3-5 sentences). "
        "Preserve critical details such as preferred cuisines, dietary restrictions, "
        "allergies, household size, calorie/macro goals, selected recipes, and any "
        "swapped or rejected meals so nothing important is lost.\n\n"
        f"{prior_section}"
        f"Oldest Conversation Turns to Compact:\n{transcript}"
    )

    try:
        genai_client = client if client is not None else genai.Client()
        response = genai_client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
        summary_text = (response.text or "").strip()
        if summary_text:
            return " ".join(summary_text.splitlines())
    except Exception as exc:
        logger.warning(
            "Gemini history summarization failed; using deterministic summary: %s",
            exc,
        )

    return _fallback_turn_summary(formatted_turns, existing_summary)


def compact_conversation_history(
    history: list[Any],
    system_context: str = "",
    *,
    max_turns: int = HISTORY_TURN_THRESHOLD,
    turns_to_summarize: int = TURNS_TO_COMPACT,
    existing_summary: str = "",
    client: genai.Client | None = None,
) -> tuple[list[Any], str]:
    """Compact conversation history when it exceeds ``max_turns`` (default 8).

    When ``len(history) > max_turns``, summarizes the oldest ``turns_to_summarize``
    (default 6) turns into a brief consolidated paragraph with Gemini, removes
    those turns from ``history`` in-place, and prepends the summary to
    ``system_context``.

    Args:
        history: Active list of conversation turns (mutated in-place when compacted).
        system_context: Current system prompt/context string.
        max_turns: Maximum turns allowed before compaction triggers (default 8).
        turns_to_summarize: Number of oldest turns to summarize and remove (default 6).
        existing_summary: Optional prior summary to merge into the new summary.
        client: Optional ``google.genai.Client`` override.

    Returns:
        Tuple of ``(compacted_history, updated_system_context)``.
    """
    prior_in_ctx, clean_base_context = _strip_existing_summary_prefix(system_context)
    combined_prior = existing_summary.strip() or prior_in_ctx

    if len(history) <= max_turns:
        updated_ctx = (
            _prepend_summary_to_system_context(combined_prior, clean_base_context)
            if combined_prior
            else system_context
        )
        return history, updated_ctx

    cut_index = min(turns_to_summarize, len(history))
    # Avoid leaving an orphaned ADK function_response at index 0 of remaining turns.
    while cut_index < len(history) and isinstance(history[cut_index], types.Content):
        parts = history[cut_index].parts or []
        if parts and any(part.function_response is not None for part in parts):
            cut_index += 1
        else:
            break

    oldest_turns = list(history[:cut_index])
    remaining_turns = list(history[cut_index:])

    summary_paragraph = summarize_turns_with_gemini(
        oldest_turns,
        existing_summary=combined_prior,
        client=client,
    )
    history[:] = remaining_turns
    updated_system_context = _prepend_summary_to_system_context(
        summary_paragraph,
        clean_base_context,
    )
    return history, updated_system_context


async def compact_history_before_model_callback(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> LlmResponse | None:
    """ADK chat-loop hook that compacts conversation history above 8 turns."""
    already_compacted = int(callback_context.state.get("compacted_turn_count", 0))
    prior_summary = str(callback_context.state.get("compacted_history_summary", ""))

    if already_compacted > len(llm_request.contents):
        already_compacted = 0

    active_contents = list(llm_request.contents[already_compacted:])
    current_sys_text = _extract_system_instruction_text(
        llm_request.config.system_instruction
    )
    _, base_sys_text = _strip_existing_summary_prefix(current_sys_text)

    if len(active_contents) > HISTORY_TURN_THRESHOLD:
        original_active_len = len(active_contents)
        compacted_contents, updated_sys_text = await asyncio.to_thread(
            compact_conversation_history,
            active_contents,
            base_sys_text,
            max_turns=HISTORY_TURN_THRESHOLD,
            turns_to_summarize=TURNS_TO_COMPACT,
            existing_summary=prior_summary,
        )
        removed_now = original_active_len - len(compacted_contents)
        new_summary, _ = _strip_existing_summary_prefix(updated_sys_text)

        callback_context.state["compacted_turn_count"] = already_compacted + removed_now
        callback_context.state["compacted_history_summary"] = new_summary
        llm_request.contents = compacted_contents
        llm_request.config.system_instruction = updated_sys_text
    elif prior_summary:
        llm_request.contents = active_contents
        llm_request.config.system_instruction = _prepend_summary_to_system_context(
            prior_summary,
            base_sys_text,
        )

    return None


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
    """Persist completed session turns to memory and trigger pending analytics."""
    if callback_context.state.get("meal_plan_confirmed"):
        confirmed_plan = callback_context.state.get(
            "confirmed_meal_plan"
        ) or callback_context.state.get("current_meal_plan")
        if isinstance(confirmed_plan, dict):
            user_id = str(confirmed_plan.get("user_id") or "default")
            schedule_analytics_consolidation(user_id, confirmed_plan)
        callback_context.state["meal_plan_confirmed"] = False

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
        confirm_meal_plan,
    ],
    before_agent_callback=load_user_memory_callback,
    before_model_callback=compact_history_before_model_callback,
    after_agent_callback=save_session_memory_callback,
)

app = App(
    root_agent=root_agent,
    name="app",
)


async def handle_chat_turn(
    user_message: str,
    *,
    user_id: str = "default",
    session_id: str | None = None,
    session_service: BaseSessionService | None = None,
) -> tuple[str, str]:
    """Run a single chat turn through the ADK Runner with automatic history compaction.

    Args:
        user_message: Incoming user prompt text.
        user_id: User identifier for session and profile lookup.
        session_id: Optional existing session ID to continue a multi-turn chat.
        session_service: Optional ADK session service (defaults to in-memory).

    Returns:
        Tuple of ``(assistant_reply_text, active_session_id)``.
    """
    svc = session_service or InMemorySessionService()
    if session_id is None:
        session = await svc.create_session(app_name=app.name, user_id=user_id)
        active_session_id = session.id
    else:
        existing = await svc.get_session(
            app_name=app.name, user_id=user_id, session_id=session_id
        )
        if existing is None:
            session = await svc.create_session(
                app_name=app.name, user_id=user_id, session_id=session_id
            )
            active_session_id = session.id
        else:
            active_session_id = existing.id

    runner = Runner(
        app=app,
        session_service=svc,
        memory_service=memory_service,
    )
    reply_chunks: list[str] = []
    async for event in runner.run_async(
        user_id=user_id,
        session_id=active_session_id,
        new_message=types.Content(
            role="user", parts=[types.Part.from_text(text=user_message)]
        ),
    ):
        if event.is_final_response() and event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    reply_chunks.append(part.text)
    return "".join(reply_chunks).strip(), active_session_id


__all__ = [
    "COMPACTED_SUMMARY_HEADER",
    "CONCIERGE_SYSTEM_PROMPT",
    "HISTORY_TURN_THRESHOLD",
    "MODEL",
    "TURNS_TO_COMPACT",
    "app",
    "async_consolidate_analytics",
    "compact_conversation_history",
    "compact_history_before_model_callback",
    "handle_chat_turn",
    "load_user_memory_callback",
    "memory_service",
    "root_agent",
    "save_session_memory_callback",
    "schedule_analytics_consolidation",
    "summarize_turns_with_gemini",
]
