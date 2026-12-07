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

"""Multi-agent orchestration, AllergenGuardrail plugin, and history compaction."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable, Sequence
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.adk.agents import Agent, BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps import App
from google.adk.memory import InMemoryMemoryService
from google.adk.models import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService, InMemorySessionService
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

from app.models import MealPlan, Recipe, UserProfile
from app.telemetry import (
    TraceContext,
    configure_structured_logging,
    emit_structured_log,
    log_intent_outcome,
    sanitize_pii,
)
from app.tools import (
    HITL_APPROVAL_PROMPT,
    AllergenGuardrail,
    allergen_guardrail,
    approve_meal_plan,
    async_consolidate_analytics,
    calculate_nutrition_summary,
    check_pantry_inventory,
    confirm_meal_plan,
    create_custom_recipe,
    create_draft_meal_plan,
    format_user_profile_summary,
    generate_grocery_list,
    load_user_profile,
    save_user_preferences,
    schedule_analytics_consolidation,
    search_recipes,
    substitute_unsafe_ingredients_in_payload,
)

load_dotenv()
configure_structured_logging()

logger = logging.getLogger(__name__)

COORDINATOR_MODEL = "gemini-3.8-flash"
SPECIALIST_MODEL = "gemini-4-hydrogen"
MODEL = COORDINATOR_MODEL

HISTORY_TURN_THRESHOLD = 8
TURNS_TO_COMPACT = 6
COMPACTED_SUMMARY_HEADER = "Consolidated Earlier Conversation Context:"

COORDINATOR_SYSTEM_PROMPT = f"""You are MealCoordinator, the warm, responsive front-desk router and concierge for the Meal Prep Agent.

Your responsibilities:
1. **Quick Queries, Greetings & Pantry Lookups (Handle Directly):**
   - Handle greetings, general questions, pantry lookups (`check_pantry_inventory`), preference updates (`save_user_preferences`), and simple single-recipe lookups (`search_recipes`) directly and concisely.
   - Always pass all active user allergies in `excluded_allergens` when calling `search_recipes`.
2. **Strategic Routing to `RecipeSpecialist`:**
   - Automatically delegate (`transfer_to_agent` -> `RecipeSpecialist`) whenever the user asks for:
     * Multi-day or multi-meal planning (e.g., 2+ dinners, 3-day plans, weekly schedules, or full meal plans).
     * Dietary or macronutrient scaling across household sizes or specific calorie/protein targets.
     * Custom recipe creation, ingredient adaptations, or allergen-safe substitutions.
3. **Human-in-the-Loop (HITL) Meal Plan Approval Gate:**
   - Every new meal plan starts in `'draft'` status (`create_draft_meal_plan`).
   - `generate_grocery_list` is strictly locked while a meal plan is in `'draft'` status.
   - Whenever presenting a draft meal plan, HALT and ask the user verbatim:
     "{HITL_APPROVAL_PROMPT}"
   - Only when the user replies `'Approve'` (or explicitly approves an existing draft plan) should you call `approve_meal_plan(plan_id)` to set its status to `'confirmed'` and then call `generate_grocery_list(plan_id=plan_id)` to present the aisle-sorted shopping list."""

SPECIALIST_SYSTEM_PROMPT = f"""You are RecipeSpecialist, an executive culinary nutritionist and multi-day meal-planning specialist.

Your responsibilities:
1. **Strict Allergen Safety & Self-Correction:**
   - Honor every allergen in the user's `UserProfile.allergies` (always pass `excluded_allergens` to `search_recipes`).
   - Never include unsafe allergens in custom or planned recipes; substitute safe alternatives (for example, replacing dairy milk with coconut milk or peanut butter with sunflower seed butter).
2. **Complex Multi-Day Planning, Dietary Scaling & Custom Recipes:**
   - Build cohesive multi-day meal plans (`create_draft_meal_plan`), create tailored custom recipes (`create_custom_recipe`) when requested, and compute exact per-person and household macros (`calculate_nutrition_summary`).
   - Check pantry stock (`check_pantry_inventory`) when tailoring recipes around ingredients on hand.
3. **Human-in-the-Loop (HITL) Draft Gate (Mandatory):**
   - Always create meal plans as drafts via `create_draft_meal_plan` (include the `plan_id` in your summary).
   - NEVER call `approve_meal_plan` or `generate_grocery_list` in the same turn a draft plan is created.
   - After presenting the draft meal plan and nutrition summary, HALT and end with this exact prompt:
     "{HITL_APPROVAL_PROMPT}"
   - If the user replies `'Approve'` in a follow-up turn, call `approve_meal_plan(plan_id)` first and then `generate_grocery_list(plan_id=plan_id)`."""

CONCIERGE_SYSTEM_PROMPT = COORDINATOR_SYSTEM_PROMPT

# Lightweight in-memory service ready for local Runners; session state callbacks
# below keep the active UserProfile synchronized across turns on every surface.
memory_service = InMemoryMemoryService()

_SPECIALIST_ROUTING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(\d+|two|three|four|five|six|seven)[\s-]*(day|night|dinner|meal|lunch)s?\b",
        re.I,
    ),
    re.compile(
        r"\b(multi[\s-]*day|week(?:ly|night)?\s+plan|meal\s+plan|schedule)\b", re.I
    ),
    re.compile(
        r"\b(custom\s+recipe|invent\s+a\s+recipe|create\s+a\s+recipe|adapt|substitute)\b",
        re.I,
    ),
    re.compile(
        r"\b(scale|scaling|macro\s+target|calorie\s+target|dietary\s+scaling)\b", re.I
    ),
    re.compile(r"\bplan\b.*\b(dinner|meal|lunch|breakfast|week)s?\b", re.I),
)

_APPROVAL_ONLY_PATTERN = re.compile(
    r"^\s*(approve|approved|yes,?\s*approve|lock\s+(it|this)\s+in)\b", re.I
)


def classify_routing_target(user_message: str) -> str:
    """Determine whether ``MealCoordinator`` handles a turn or delegates to ``RecipeSpecialist``.

    Routes quick greetings, simple queries, pantry lookups, preference saves, and
    HITL ``'Approve'`` confirmations to ``MealCoordinator`` (``gemini-3.8-flash``),
    and routes complex multi-day planning, dietary scaling, and custom recipe
    creation requests to ``RecipeSpecialist`` (``gemini-4-hydrogen``).

    Args:
        user_message: Raw user message string.

    Returns:
        ``'RecipeSpecialist'`` for complex culinary/planning tasks, otherwise
        ``'MealCoordinator'``.
    """
    cleaned = (user_message or "").strip()
    if not cleaned:
        return "MealCoordinator"
    if _APPROVAL_ONLY_PATTERN.search(cleaned):
        return "MealCoordinator"
    for pattern in _SPECIALIST_ROUTING_PATTERNS:
        if pattern.search(cleaned):
            return "RecipeSpecialist"
    return "MealCoordinator"


def _resolve_active_profile(state: Any = None) -> UserProfile:
    """Extract ``UserProfile`` from ADK state or fall back to ``load_user_profile``."""
    if state is not None and hasattr(state, "get"):
        raw_prof = state.get("user_profile")
        if isinstance(raw_prof, dict):
            try:
                return UserProfile.model_validate(raw_prof)
            except Exception:
                pass
    return load_user_profile("default")


def regenerate_safe_payload_with_specialist(
    unsafe_payload: dict[str, Any],
    violations: Sequence[dict[str, Any]],
    user_profile: UserProfile,
    *,
    client: genai.Client | None = None,
    model: str = SPECIALIST_MODEL,
) -> dict[str, Any]:
    """Prompt ``RecipeSpecialist`` (``gemini-4-hydrogen``) to fix allergen violations.

    Asks the specialist model to regenerate the recipe/meal-plan JSON payload or
    substitute every flagged unsafe ingredient (e.g. replacing ``milk`` with
    ``coconut milk``) while preserving schema fields and macro balance.

    Args:
        unsafe_payload: Original JSON dictionary containing allergen violations.
        violations: Violations list produced by ``AllergenGuardrail``.
        user_profile: Active ``UserProfile`` with ``allergies`` to exclude.
        client: Optional ``google.genai.Client`` override (used for mocking).
        model: Gemini model identifier (defaults to ``gemini-4-hydrogen``).

    Returns:
        Regenerated JSON dictionary parsed from the specialist response.
    """
    violation_lines = "\n".join(
        f"- Recipe '{v['recipe_name']}': unsafe ingredient '{v['ingredient']}' "
        f"(allergen: '{v['allergen']}') -> replace with '{v['suggested_substitute']}'"
        for v in violations
    )
    prompt = (
        "You are RecipeSpecialist performing an automated AllergenGuardrail "
        "self-correction pass.\n"
        f"Active User Allergies (STRICTLY FORBIDDEN): {user_profile.allergies}\n"
        f"Detected Allergen Violations:\n{violation_lines}\n\n"
        "Regenerate the JSON payload below so every unsafe ingredient is replaced "
        "with a safe culinary substitute (for example, replacing 'milk' with "
        "'coconut milk') and remove any forbidden allergens from 'allergens' lists. "
        "Return ONLY valid JSON with the exact same top-level keys.\n\n"
        f"Original JSON Payload:\n{json.dumps(unsafe_payload)}"
    )

    genai_client = client if client is not None else genai.Client()
    response = genai_client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )
    parsed = json.loads((response.text or "").strip())
    if not isinstance(parsed, dict):
        raise ValueError("RecipeSpecialist regeneration did not return a JSON object.")
    return parsed


def run_allergen_guardrail_loop(
    payload: dict[str, Any] | str | Recipe | MealPlan,
    user_profile: UserProfile | Sequence[str] | None = None,
    *,
    max_retries: int = 2,
    client: genai.Client | None = None,
    specialist_regenerator: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Intercept a recipe/meal-plan JSON payload and self-correct any allergen violations.

    Validates ``payload`` via ``AllergenGuardrail`` against ``UserProfile.allergies``.
    When an allergen is found, triggers a bounded ``RecipeSpecialist`` regeneration
    loop and applies deterministic ingredient substitution as a final safety net so
    an error or unsafe ingredient never reaches the user.

    Args:
        payload: Candidate recipe or meal-plan JSON payload.
        user_profile: ``UserProfile`` or list of allergen strings.
        max_retries: Maximum ``RecipeSpecialist`` regeneration attempts.
        client: Optional ``google.genai.Client`` instance.
        specialist_regenerator: Optional custom regeneration callable for testing.

    Returns:
        Dictionary with ``is_safe=True``, ``self_corrected``, ``attempts``,
        ``initial_violations``, and sanitized ``payload``.
    """
    if isinstance(user_profile, UserProfile):
        profile = user_profile
    elif user_profile is None:
        profile = load_user_profile("default")
    else:
        profile = UserProfile(user_id="default", allergies=list(user_profile))

    initial_check = AllergenGuardrail(payload, profile)
    if initial_check["is_safe"]:
        return {
            "is_safe": True,
            "self_corrected": False,
            "attempts": 0,
            "initial_violations": [],
            "violations": [],
            "payload": initial_check["payload"],
        }

    initial_violations = list(initial_check["violations"])
    current_payload = initial_check["payload"]
    current_violations = initial_violations
    regenerator = specialist_regenerator or regenerate_safe_payload_with_specialist
    attempts = 0

    for _ in range(max(1, max_retries)):
        attempts += 1
        try:
            candidate = regenerator(
                current_payload,
                current_violations,
                profile,
                client=client,
            )
            recheck = AllergenGuardrail(candidate, profile)
            current_payload = recheck["payload"]
            if recheck["is_safe"]:
                return {
                    "is_safe": True,
                    "self_corrected": True,
                    "attempts": attempts,
                    "initial_violations": initial_violations,
                    "violations": [],
                    "payload": current_payload,
                }
            current_violations = recheck["violations"]
        except Exception as exc:
            logger.warning(
                "RecipeSpecialist self-correction attempt %d failed; falling back: %s",
                attempts,
                exc,
            )
            break

    # Final non-throwing safety net: deterministic culinary substitution.
    sanitized_payload = substitute_unsafe_ingredients_in_payload(
        current_payload, profile
    )
    final_check = AllergenGuardrail(sanitized_payload, profile)
    return {
        "is_safe": final_check["is_safe"],
        "self_corrected": True,
        "attempts": attempts,
        "initial_violations": initial_violations,
        "violations": final_check["violations"],
        "payload": final_check["payload"],
    }


def _try_extract_json_object(text: str) -> tuple[str, dict[str, Any], str] | None:
    """Extract a fenced or raw JSON object containing recipes/ingredients from model text."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if fenced:
        try:
            obj = json.loads(fenced.group(1))
            if isinstance(obj, dict) and (
                "ingredients" in obj or "recipes" in obj or "meal_plan" in obj
            ):
                prefix = text[: fenced.start(1)]
                suffix = text[fenced.end(1) :]
                return prefix, obj, suffix
        except json.JSONDecodeError:
            pass

    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and (
                "ingredients" in obj or "recipes" in obj or "meal_plan" in obj
            ):
                return "", obj, ""
        except json.JSONDecodeError:
            pass
    return None


def _emit_meal_planning_intent_outcome(
    trace_id: str | None,
    user_prompt: str,
    state: Any,
    *,
    guardrail_passed: bool = True,
    allergen_self_corrected: bool = False,
) -> dict[str, Any] | None:
    """Log ``intent_vs_outcome`` when a turn involves meal planning or recipe search."""
    profile = _resolve_active_profile(state)
    current_plan = (
        state.get("current_meal_plan")
        if state is not None and hasattr(state, "get")
        else None
    )
    last_search = (
        state.get("last_recipe_search")
        if state is not None and hasattr(state, "get")
        else None
    )
    routed_target = classify_routing_target(user_prompt)

    is_meal_planning_turn = (
        routed_target == "RecipeSpecialist"
        or isinstance(current_plan, dict)
        or isinstance(last_search, dict)
    )
    if not is_meal_planning_turn:
        return None

    recipes_generated: list[str] = []
    plan_id: str | None = None
    plan_status = "none"
    if isinstance(current_plan, dict):
        plan_id = str(current_plan.get("plan_id") or "")
        plan_status = str(current_plan.get("status") or "draft")
        for r in current_plan.get("recipes", []):
            if isinstance(r, dict) and r.get("name"):
                recipes_generated.append(str(r["name"]))
    elif isinstance(last_search, dict):
        recipes_generated = [str(rid) for rid in (last_search.get("matched_ids") or [])]

    user_intent = {
        "user_id": profile.user_id,
        "prompt": sanitize_pii(user_prompt),
        "routed_agent": routed_target,
        "dietary_focus": profile.dietary_focus,
        "allergies": profile.allergies,
        "household_size": profile.household_size,
        "target_daily_calories": profile.target_daily_calories,
    }
    executed_outcome = {
        "plan_id": plan_id,
        "plan_status": plan_status,
        "recipes_generated": recipes_generated,
        "guardrail_passed": guardrail_passed,
        "allergen_self_corrected": allergen_self_corrected,
    }
    return log_intent_outcome(trace_id, user_intent, executed_outcome)


class AllergenGuardrailPlugin(BasePlugin):
    """ADK Runner plugin enforcing AllergenGuardrail, HITL gating, and distributed tracing."""

    def __init__(self, name: str = "allergen_guardrail_plugin") -> None:
        """Initialize the AllergenGuardrailPlugin."""
        super().__init__(name=name)
        self._invocation_spans: dict[str, TraceContext] = {}
        self._agent_spans: dict[tuple[str, str], TraceContext] = {}
        self._invocation_prompts: dict[str, str] = {}
        self._self_corrected_invocations: set[str] = set()
        self._logged_intent_invocations: set[str] = set()

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
        """Capture sanitized user prompt text at the start of an invocation."""
        inv_id = getattr(invocation_context, "invocation_id", "") or "default_inv"
        texts = [
            part.text.strip()
            for part in (user_message.parts or [])
            if part.text and part.text.strip()
        ]
        self._invocation_prompts[inv_id] = sanitize_pii(" ".join(texts))
        return None

    async def before_run_callback(
        self,
        *,
        invocation_context: InvocationContext,
    ) -> types.Content | None:
        """Open a distributed ``TraceContext`` span wrapping the chat invocation."""
        inv_id = getattr(invocation_context, "invocation_id", "") or "default_inv"
        prompt_preview = self._invocation_prompts.get(inv_id, "")
        span = TraceContext(
            "runner.chat_invocation",
            event_type="chat_invocation_span",
            metadata={
                "invocation_id": inv_id,
                "prompt": prompt_preview,
            },
        )
        span.start()
        self._invocation_spans[inv_id] = span
        return None

    async def before_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        """Open a child ``TraceContext`` span for each agent (MealCoordinator / RecipeSpecialist)."""
        inv_id = getattr(callback_context, "invocation_id", "") or "default_inv"
        parent_span = self._invocation_spans.get(inv_id)
        span = TraceContext(
            f"agent.{agent.name}",
            trace_id=parent_span.trace_id if parent_span else None,
            event_type="agent_span",
            metadata={"agent_name": agent.name, "invocation_id": inv_id},
        )
        span.start()
        self._agent_spans[(inv_id, agent.name)] = span
        return None

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        """Finish the active agent span and record execution latency."""
        inv_id = getattr(callback_context, "invocation_id", "") or "default_inv"
        span = self._agent_spans.pop((inv_id, agent.name), None)
        if span is not None:
            span.finish()
        return None

    async def after_run_callback(
        self,
        *,
        invocation_context: InvocationContext,
    ) -> None:
        """Emit ``intent_vs_outcome`` telemetry and close the invocation ``TraceContext``."""
        inv_id = getattr(invocation_context, "invocation_id", "") or "default_inv"
        for key in [k for k in self._agent_spans if k[0] == inv_id]:
            orphan = self._agent_spans.pop(key, None)
            if orphan is not None:
                orphan.finish()

        inv_span = self._invocation_spans.pop(inv_id, None)
        trace_id = inv_span.trace_id if inv_span is not None else None
        prompt_text = self._invocation_prompts.pop(inv_id, "")
        was_corrected = inv_id in self._self_corrected_invocations
        self._self_corrected_invocations.discard(inv_id)

        session = getattr(invocation_context, "session", None)
        session_state = getattr(session, "state", None)
        logged = _emit_meal_planning_intent_outcome(
            trace_id,
            prompt_text,
            session_state,
            guardrail_passed=True,
            allergen_self_corrected=was_corrected,
        )
        if logged is not None:
            self._logged_intent_invocations.add(inv_id)

        if inv_span is not None:
            inv_span.finish()

    async def on_run_error_callback(
        self,
        *,
        invocation_context: InvocationContext,
        error: Exception,
    ) -> None:
        """Close open spans cleanly with error status if an invocation raises."""
        inv_id = getattr(invocation_context, "invocation_id", "") or "default_inv"
        for key in [k for k in self._agent_spans if k[0] == inv_id]:
            orphan = self._agent_spans.pop(key, None)
            if orphan is not None:
                orphan.finish(type(error), error)
        inv_span = self._invocation_spans.pop(inv_id, None)
        self._invocation_prompts.pop(inv_id, None)
        self._self_corrected_invocations.discard(inv_id)
        if inv_span is not None:
            inv_span.finish(type(error), error)

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Prevent auto-approving a draft meal plan within the same user turn."""
        if tool.name == "approve_meal_plan":
            draft_inv = tool_context.state.get("draft_created_invocation_id")
            curr_inv = getattr(tool_context, "invocation_id", None)
            if draft_inv and curr_inv and draft_inv == curr_inv:
                emit_structured_log(
                    "hitl_gate_blocked",
                    {"tool": tool.name, "invocation_id": curr_inv},
                    message="Blocked same-turn approve_meal_plan before human review.",
                )
                return {
                    "status": "error",
                    "blocked": True,
                    "reason": "awaiting_human_approval",
                    "approval_prompt": HITL_APPROVAL_PROMPT,
                    "message": (
                        "Cannot call approve_meal_plan in the same turn the draft was "
                        f'created. Halt now and ask the user: "{HITL_APPROVAL_PROMPT}"'
                    ),
                }
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Intercept recipe/meal-plan tool JSON payloads and self-correct allergens."""
        if not isinstance(result, dict):
            return None
        if not any(
            k in result for k in ("recipes", "recipe", "meal_plan", "ingredients")
        ):
            return None

        profile = _resolve_active_profile(tool_context.state)
        check = AllergenGuardrail(result, profile)
        if check["is_safe"]:
            return None

        inv_id = getattr(tool_context, "invocation_id", "") or ""
        if inv_id:
            self._self_corrected_invocations.add(inv_id)

        corrected = await asyncio.to_thread(
            run_allergen_guardrail_loop,
            result,
            profile,
        )
        updated_payload = corrected["payload"]
        if isinstance(updated_payload, dict):
            updated_payload["allergen_self_corrected"] = True
            return updated_payload
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Intercept JSON meal-plan/recipe model outputs and self-correct allergens."""
        return await allergen_guardrail_after_model_callback(
            callback_context=callback_context,
            llm_response=llm_response,
        )


async def allergen_guardrail_after_model_callback(
    callback_context: CallbackContext,
    llm_response: LlmResponse,
) -> LlmResponse | None:
    """Validate JSON recipe/meal-plan payloads in ``LlmResponse`` before showing user."""
    if not llm_response.content or not llm_response.content.parts:
        return None

    profile = _resolve_active_profile(callback_context.state)
    if not profile.allergies:
        return None

    modified = False
    new_parts: list[types.Part] = []
    for part in llm_response.content.parts:
        if not part.text:
            new_parts.append(part)
            continue

        extracted = _try_extract_json_object(part.text)
        if extracted is None:
            new_parts.append(part)
            continue

        prefix, json_obj, suffix = extracted
        check = AllergenGuardrail(json_obj, profile)
        if check["is_safe"]:
            new_parts.append(part)
            continue

        corrected = await asyncio.to_thread(
            run_allergen_guardrail_loop,
            json_obj,
            profile,
        )
        rebuilt_text = f"{prefix}{json.dumps(corrected['payload'], indent=2)}{suffix}"
        new_parts.append(types.Part.from_text(text=rebuilt_text))
        modified = True

    if not modified:
        return None

    updated_response = llm_response.model_copy(deep=True)
    updated_response.content = types.Content(
        role=llm_response.content.role or "model",
        parts=new_parts,
    )
    return updated_response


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
    model: str = COORDINATOR_MODEL,
) -> str:
    """Invoke Gemini to summarize older conversation turns into one context paragraph."""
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
    """Compact conversation history when it exceeds ``max_turns`` (default 8)."""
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
        pass
    return None


RecipeSpecialist = Agent(
    name="RecipeSpecialist",
    model=Gemini(
        model=SPECIALIST_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    description=(
        "Specialized culinary and nutrition collaborator running on gemini-4-hydrogen "
        "for complex multi-day meal planning, dietary scaling, allergen-safe "
        "substitutions, and custom recipe creations."
    ),
    static_instruction=SPECIALIST_SYSTEM_PROMPT,
    instruction="{user_profile_summary?}",
    tools=[
        search_recipes,
        create_draft_meal_plan,
        create_custom_recipe,
        calculate_nutrition_summary,
        check_pantry_inventory,
        approve_meal_plan,
        generate_grocery_list,
    ],
    before_agent_callback=load_user_memory_callback,
    before_model_callback=compact_history_before_model_callback,
    after_model_callback=allergen_guardrail_after_model_callback,
    after_agent_callback=save_session_memory_callback,
)

# Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml.
MealCoordinator = Agent(
    name="MealCoordinator",
    model=Gemini(
        model=COORDINATOR_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    description=(
        "Parent coordinator and router running on gemini-3.8-flash that handles "
        "quick greetings, simple queries, pantry lookups, and HITL plan approvals, "
        "while routing complex multi-day planning, dietary scaling, and custom "
        "recipe creations to RecipeSpecialist."
    ),
    static_instruction=COORDINATOR_SYSTEM_PROMPT,
    instruction="{user_profile_summary?}",
    tools=[
        check_pantry_inventory,
        save_user_preferences,
        search_recipes,
        calculate_nutrition_summary,
        approve_meal_plan,
        generate_grocery_list,
    ],
    sub_agents=[RecipeSpecialist],
    before_agent_callback=load_user_memory_callback,
    before_model_callback=compact_history_before_model_callback,
    after_model_callback=allergen_guardrail_after_model_callback,
    after_agent_callback=save_session_memory_callback,
)

meal_coordinator = MealCoordinator
recipe_specialist = RecipeSpecialist
root_agent = MealCoordinator

allergen_guardrail_plugin = AllergenGuardrailPlugin()

app = App(
    root_agent=root_agent,
    name="app",
    plugins=[allergen_guardrail_plugin],
)


async def handle_chat_turn(
    user_message: str,
    *,
    user_id: str = "default",
    session_id: str | None = None,
    session_service: BaseSessionService | None = None,
) -> tuple[str, str]:
    """Run a single chat turn wrapped in ``TraceContext`` with ``intent_vs_outcome`` logging."""
    sanitized_prompt = sanitize_pii(user_message)
    async with TraceContext(
        "agent.handle_chat_turn",
        event_type="chat_turn_span",
        metadata={"user_id": sanitize_pii(user_id), "prompt": sanitized_prompt},
    ) as root_span:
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
        last_inv_id = ""
        async for event in runner.run_async(
            user_id=user_id,
            session_id=active_session_id,
            new_message=types.Content(
                role="user", parts=[types.Part.from_text(text=user_message)]
            ),
        ):
            if getattr(event, "invocation_id", None):
                last_inv_id = str(event.invocation_id)
            if event.is_final_response() and event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        reply_chunks.append(part.text)

        if last_inv_id not in allergen_guardrail_plugin._logged_intent_invocations:
            final_session = await svc.get_session(
                app_name=app.name, user_id=user_id, session_id=active_session_id
            )
            _emit_meal_planning_intent_outcome(
                root_span.trace_id,
                sanitized_prompt,
                getattr(final_session, "state", None),
            )
        else:
            allergen_guardrail_plugin._logged_intent_invocations.discard(last_inv_id)

        return "".join(reply_chunks).strip(), active_session_id


__all__ = [
    "COMPACTED_SUMMARY_HEADER",
    "CONCIERGE_SYSTEM_PROMPT",
    "COORDINATOR_MODEL",
    "COORDINATOR_SYSTEM_PROMPT",
    "HISTORY_TURN_THRESHOLD",
    "HITL_APPROVAL_PROMPT",
    "MODEL",
    "SPECIALIST_MODEL",
    "SPECIALIST_SYSTEM_PROMPT",
    "TURNS_TO_COMPACT",
    "AllergenGuardrail",
    "AllergenGuardrailPlugin",
    "MealCoordinator",
    "RecipeSpecialist",
    "TraceContext",
    "allergen_guardrail",
    "allergen_guardrail_after_model_callback",
    "allergen_guardrail_plugin",
    "app",
    "approve_meal_plan",
    "async_consolidate_analytics",
    "classify_routing_target",
    "compact_conversation_history",
    "compact_history_before_model_callback",
    "confirm_meal_plan",
    "handle_chat_turn",
    "load_user_memory_callback",
    "log_intent_outcome",
    "meal_coordinator",
    "memory_service",
    "recipe_specialist",
    "regenerate_safe_payload_with_specialist",
    "root_agent",
    "run_allergen_guardrail_loop",
    "sanitize_pii",
    "save_session_memory_callback",
    "schedule_analytics_consolidation",
    "summarize_turns_with_gemini",
]
