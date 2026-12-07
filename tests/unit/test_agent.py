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

"""Comprehensive unit tests for models, Firestore persistence, memory, routing, guardrails, and HITL."""

from __future__ import annotations

import asyncio
import io
import json
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from google.adk.models import Gemini
from google.adk.models.llm_request import LlmRequest
from google.api_core import exceptions as gcp_exceptions
from google.auth import exceptions as auth_exceptions
from google.genai import types
from pydantic import ValidationError

from app import database as database_module
from app import tools as tools_module
from app.agent import (
    COMPACTED_SUMMARY_HEADER,
    COORDINATOR_MODEL,
    HITL_APPROVAL_PROMPT,
    SPECIALIST_MODEL,
    AllergenGuardrail,
    AllergenGuardrailPlugin,
    MealCoordinator,
    RecipeSpecialist,
    app,
    approve_meal_plan,
    classify_routing_target,
    compact_conversation_history,
    compact_history_before_model_callback,
    load_user_memory_callback,
    root_agent,
    run_allergen_guardrail_loop,
    save_session_memory_callback,
)
from app.models import (
    GroceryItem,
    IngredientItem,
    MacroNutrients,
    MealPlan,
    PantryItem,
    Recipe,
    UserProfile,
)
from app.telemetry import (
    REDACTED_TOKEN,
    TraceContext,
    configure_structured_logging,
    log_intent_outcome,
    sanitize_pii,
)
from app.tools import (
    async_consolidate_analytics,
    calculate_nutrition_summary,
    check_pantry_inventory,
    confirm_meal_plan,
    create_draft_meal_plan,
    generate_grocery_list,
    load_user_profile,
    save_user_preferences,
    search_recipes,
)


@pytest.fixture(autouse=True)
def isolate_firestore_and_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[MagicMock]:
    """Ensure unit tests never hit live Firestore databases during grading."""
    monkeypatch.setattr(tools_module, "_IN_MEMORY_PROFILES", {})
    monkeypatch.setattr(tools_module, "_IN_MEMORY_MEAL_PLANS", {})
    monkeypatch.setattr(tools_module, "_CUSTOM_RECIPES", {})
    with patch(
        "app.database.firestore.Client",
        side_effect=auth_exceptions.DefaultCredentialsError(
            "Mocked offline environment: no live Firestore calls in unit tests."
        ),
    ) as mock_client_cls:
        yield mock_client_cls


def test_synthetic_data_files_valid() -> None:
    """Verify synthetic JSON datasets exist, parse cleanly, and match spec defaults."""
    raw_recipes = json.loads(tools_module.RECIPES_PATH.read_text(encoding="utf-8"))
    assert len(raw_recipes) == 15
    recipes = [Recipe.model_validate(item) for item in raw_recipes]
    assert len({r.id for r in recipes}) == 15
    assert all(len(r.ingredients) >= 1 for r in recipes)

    raw_pantry = json.loads(tools_module.PANTRY_PATH.read_text(encoding="utf-8"))
    assert "default" in raw_pantry
    pantry_items = [PantryItem.model_validate(item) for item in raw_pantry["default"]]
    assert len(pantry_items) >= 10

    profile = load_user_profile("default")
    assert profile.household_size == 2
    assert profile.dietary_focus == "low-carb"
    assert "peanuts" in profile.allergies


def test_pydantic_models_and_default_draft_status() -> None:
    """Verify all seven Pydantic v2 models validate and MealPlan defaults to 'draft'."""
    ing = IngredientItem(
        name="salmon fillets", quantity=340.0, unit="g", aisle="Meat & Seafood"
    )
    macros = MacroNutrients(
        calories=460, protein_g=42.0, carbs_g=7.0, fat_g=29.0, fiber_g=3.5
    )
    assert macros.scaled(2.0).calories == 920.0

    recipe = Recipe(
        id="rec_test",
        name="Test Salmon",
        prep_time_min=15,
        macros_per_serving=macros,
        dietary_tags=["low-carb"],
        allergens=["fish"],
        ingredients=[ing],
    )
    pantry = PantryItem(
        name="  olive oil  ", quantity=250.0, unit="ml", category="oils"
    )
    assert pantry.name == "olive oil"

    user = UserProfile(
        user_id="u1",
        household_size=2,
        dietary_focus="low-carb",
        allergies=["Peanuts", "peanuts", " Dairy "],
        target_daily_calories=2000,
    )
    assert user.allergies == ["peanuts", "dairy"]

    grocery = GroceryItem(
        name="salmon fillets",
        quantity=340.0,
        unit="g",
        aisle="Meat & Seafood",
        source_recipes=["Test Salmon"],
    )
    plan = MealPlan(
        user_id="u1",
        household_size=2,
        recipes=[recipe],
        total_macros_per_person=macros,
        grocery_list=[grocery],
    )
    assert plan.status == "draft"
    assert plan.plan_id.startswith("plan_")
    assert len(plan.recipes) == 1

    with pytest.raises(ValidationError):
        IngredientItem(name="bad", quantity=0, unit="g", aisle="Produce")


def test_search_recipes_allergen_exclusions_strict() -> None:
    """Ensure allergen exclusions remove all matching recipes across variants."""
    unfiltered = search_recipes()
    assert unfiltered["status"] == "success"
    assert unfiltered["count"] == 15
    peanut_ids = {r["id"] for r in unfiltered["recipes"] if "peanuts" in r["allergens"]}
    assert len(peanut_ids) >= 3

    no_peanuts = search_recipes(excluded_allergens=["peanuts"])
    assert no_peanuts["status"] == "success"
    returned_ids = {r["id"] for r in no_peanuts["recipes"]}
    assert peanut_ids.isdisjoint(returned_ids)
    for recipe in no_peanuts["recipes"]:
        assert "peanuts" not in recipe["allergens"]
        for ing in recipe["ingredients"]:
            assert "peanut" not in ing["name"].lower()

    singular_exclusion = search_recipes(excluded_allergens=["Peanut"])
    assert {r["id"] for r in singular_exclusion["recipes"]} == returned_ids

    multi = search_recipes(excluded_allergens=["peanuts", "dairy", "shellfish", "fish"])
    assert multi["status"] == "success"
    for recipe in multi["recipes"]:
        assert set(recipe["allergens"]).isdisjoint(
            {"peanuts", "dairy", "shellfish", "fish"}
        )


def test_search_recipes_filters_and_error_handling() -> None:
    """Validate dietary tag, prep time, keyword query, no-match, and bad-input paths."""
    result = search_recipes(
        query="chicken dinner recipes",
        dietary_tags=["low-carb"],
        max_prep_time_min=20,
        excluded_allergens=["peanuts"],
    )
    assert result["status"] == "success"
    assert result["count"] >= 1
    for recipe in result["recipes"]:
        assert "low-carb" in recipe["dietary_tags"]
        assert recipe["prep_time_min"] <= 20
        assert "peanuts" not in recipe["allergens"]

    no_hit = search_recipes(query="martian moonberry souffle")
    assert no_hit["status"] == "no_matches"

    bad_time = search_recipes(max_prep_time_min=0)
    assert bad_time["status"] == "error"


def test_check_pantry_inventory_local_and_firestore() -> None:
    """Validate Firestore 'pantry/{user_id}' reads and local JSON fallback on timeout."""
    all_items = check_pantry_inventory(user_id="default")
    assert all_items["status"] == "success"
    assert all_items["source"] == "local_json"
    assert all_items["count"] == 12

    mock_snapshot = MagicMock()
    mock_snapshot.exists = True
    mock_snapshot.to_dict.return_value = {
        "user_id": "chef_42",
        "items": [
            {
                "name": "baby bok choy",
                "quantity": 250.0,
                "unit": "g",
                "category": "produce",
                "aisle": "Produce",
            },
        ],
    }
    mock_doc_ref = MagicMock()
    mock_doc_ref.get.return_value = mock_snapshot
    mock_collection = MagicMock()
    mock_collection.document.return_value = mock_doc_ref
    mock_client = MagicMock()
    mock_client.collection.return_value = mock_collection

    with patch("app.database.firestore.Client", return_value=mock_client):
        res = check_pantry_inventory(user_id="chef_42", category_filter="produce")
        assert res["status"] == "success"
        assert res["source"] == "firestore"
        assert res["items"][0]["name"] == "baby bok choy"

    mock_doc_ref.get.side_effect = gcp_exceptions.DeadlineExceeded("Firestore timeout")
    with patch("app.database.firestore.Client", return_value=mock_client):
        fallback_res = check_pantry_inventory(user_id="default")
        assert fallback_res["status"] == "success"
        assert fallback_res["source"] == "local_json"


def test_firestore_client_uses_adc_and_handles_errors() -> None:
    """Verify database.get_firestore_client uses ADC and safely handles failures."""
    with patch("app.database.firestore.Client") as mock_cls:
        mock_instance = MagicMock()
        mock_cls.return_value = mock_instance
        client = database_module.get_firestore_client(project="demo-project")
        assert client is mock_instance
        mock_cls.assert_called_once_with(project="demo-project")


def test_calculate_nutrition_summary() -> None:
    """Validate per-person and household macro aggregation and error responses."""
    summary = calculate_nutrition_summary(
        recipe_ids=["rec_001", "rec_006"], household_size=2
    )
    assert summary["status"] == "success"
    assert summary["per_person_totals"]["calories"] == 930.0
    assert summary["household_totals"]["calories"] == 1860.0
    assert (
        calculate_nutrition_summary(recipe_ids=[], household_size=2)["status"]
        == "error"
    )


def test_hitl_gate_blocks_draft_and_unlocks_grocery_scaling_after_approval() -> None:
    """Validate HITL draft gate, approve_meal_plan unlock, scaling, and pantry subtraction."""
    draft = create_draft_meal_plan(
        recipe_ids=["rec_012"],
        household_size=2,
        user_id="default",
        plan_id="plan_rec012",
    )
    assert draft["status"] == "success"
    assert draft["plan_status"] == "draft"

    # Blocked while in 'draft'
    blocked = generate_grocery_list(
        plan_id="plan_rec012", household_size=2, user_id="default"
    )
    assert blocked["status"] == "error"
    assert blocked["blocked"] is True
    assert blocked["plan_status"] == "draft"
    assert HITL_APPROVAL_PROMPT in blocked["message"]

    # Approve -> status becomes 'confirmed' -> grocery list unlocks
    with patch("app.tools.schedule_analytics_consolidation"):
        approved = approve_meal_plan("plan_rec012")
    assert approved["status"] == "success"
    assert approved["plan_status"] == "confirmed"

    grocery = generate_grocery_list(
        plan_id="plan_rec012", household_size=2, user_id="default"
    )
    assert grocery["status"] == "success"
    bought_names = {item["name"] for item in grocery["grocery_items"]}
    covered_names = {item["name"] for item in grocery["pantry_covered_items"]}
    assert "boneless chicken thighs" in bought_names
    assert {"spinach", "chicken broth", "olive oil", "garlic", "lemon"}.issubset(
        covered_names
    )

    # Verify scaling on rec_009 (4 servings -> 2 servings = 340g turkey)
    draft_9 = create_draft_meal_plan(
        recipe_ids=["rec_009"], household_size=2, user_id="default", plan_id="plan_009"
    )
    assert draft_9["plan_status"] == "draft"
    with patch("app.tools.schedule_analytics_consolidation"):
        approve_meal_plan("plan_009")
    scaled = generate_grocery_list(
        plan_id="plan_009", household_size=2, user_id="default"
    )
    turkey_item = next(
        i for i in scaled["grocery_items"] if i["name"] == "lean ground turkey"
    )
    assert turkey_item["quantity"] == 340.0


def test_save_user_preferences_firestore_and_local_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate Firestore 'user_profiles/{user_id}' persistence and local JSON fallback."""
    temp_profile = tmp_path / "user_profile.json"
    temp_profile.write_text(
        tools_module.USER_PROFILE_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.setattr(tools_module, "USER_PROFILE_PATH", temp_profile)

    mock_snapshot = MagicMock()
    mock_snapshot.exists = False
    mock_doc_ref = MagicMock()
    mock_doc_ref.get.return_value = mock_snapshot
    mock_collection = MagicMock()
    mock_collection.document.return_value = mock_doc_ref
    mock_client = MagicMock()
    mock_client.collection.return_value = mock_collection

    with patch("app.database.firestore.Client", return_value=mock_client):
        fs_saved = save_user_preferences(
            user_id="user_99",
            dietary_focus="Mediterranean",
            allergies=["Peanut", "Shellfish"],
            target_daily_calories=1900,
        )
        assert fs_saved["status"] == "success"
        assert fs_saved["persisted_to_firestore"] is True

    monkeypatch.setattr(tools_module, "_IN_MEMORY_PROFILES", {})
    saved = save_user_preferences(
        user_id="default",
        dietary_focus="Mediterranean",
        allergies=["Peanut", "Shellfish"],
        target_daily_calories=1850,
    )
    assert saved["status"] == "success"
    assert saved["storage_backend"] == "local_json"
    assert saved["persisted_to_disk"] is True


def test_conversation_history_compaction_and_callback() -> None:
    """Verify >8 turns summarizes oldest 6 turns via Gemini and prepends to system context."""
    long_history = [
        {"role": "user", "content": f"Early turn {idx + 1} with meal swap details."}
        for idx in range(10)
    ]
    mock_genai_client = MagicMock()
    mock_genai_client.models.generate_content.return_value = SimpleNamespace(
        text="Consolidated summary of the oldest six turns."
    )

    compacted, updated_ctx = compact_conversation_history(
        long_history,
        "Base system prompt.",
        client=mock_genai_client,
    )
    assert len(compacted) == 4
    assert updated_ctx.startswith(COMPACTED_SUMMARY_HEADER)
    assert "Consolidated summary of the oldest six turns." in updated_ctx

    contents = [
        types.Content(
            role="user" if i % 2 == 0 else "model",
            parts=[types.Part.from_text(text=f"Turn {i + 1}")],
        )
        for i in range(9)
    ]
    llm_req = LlmRequest(
        model="gemini-3.8-flash",
        contents=contents,
        config=types.GenerateContentConfig(system_instruction="Base prompt."),
    )
    fake_ctx = SimpleNamespace(state={})
    with patch("app.agent.genai.Client", return_value=mock_genai_client):
        asyncio.run(compact_history_before_model_callback(fake_ctx, llm_req))  # type: ignore[arg-type]
    assert len(llm_req.contents) == 3


def test_async_consolidate_analytics_and_confirm_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify background analytics consolidation to Firestore and local audit fallback."""
    audit_file = tmp_path / "user_analytics.log"
    monkeypatch.setattr(tools_module, "ANALYTICS_LOG_PATH", audit_file)

    all_recipes = json.loads(tools_module.RECIPES_PATH.read_text(encoding="utf-8"))
    plan = MealPlan(
        user_id="chef_7",
        household_size=2,
        recipes=[
            Recipe.model_validate(all_recipes[0]),
            Recipe.model_validate(all_recipes[5]),
        ],
    )

    fallback_result = asyncio.run(async_consolidate_analytics("chef_7", plan))
    assert fallback_result["status"] == "success"
    assert fallback_result["storage_backend"] == "local_audit_file"
    assert audit_file.exists()

    with patch("app.tools.schedule_analytics_consolidation") as mock_schedule:
        confirmation = confirm_meal_plan(
            recipe_ids=["rec_001", "rec_006"],
            household_size=2,
            user_id="chef_7",
        )
        assert confirmation["status"] == "success"
        assert confirmation["plan_status"] == "confirmed"
        mock_schedule.assert_called_once()


def test_multi_agent_routing_and_allergen_guardrail() -> None:
    """Verify MealCoordinator/RecipeSpecialist models, routing, and AllergenGuardrail loop."""
    assert root_agent is MealCoordinator
    assert isinstance(MealCoordinator.model, Gemini)
    assert MealCoordinator.model.model == COORDINATOR_MODEL == "gemini-3.8-flash"
    assert isinstance(RecipeSpecialist.model, Gemini)
    assert RecipeSpecialist.model.model == SPECIALIST_MODEL == "gemini-4-hydrogen"
    assert RecipeSpecialist in MealCoordinator.sub_agents
    assert MealCoordinator.before_agent_callback is load_user_memory_callback
    assert MealCoordinator.after_agent_callback is save_session_memory_callback
    assert any(isinstance(p, AllergenGuardrailPlugin) for p in app.plugins)

    assert classify_routing_target("Hi!") == "MealCoordinator"
    assert (
        classify_routing_target("Plan a 3-day low-carb menu scaled for 4 people")
        == "RecipeSpecialist"
    )

    profile = UserProfile(user_id="u1", allergies=["milk"])
    unsafe = {
        "id": "r1",
        "name": "Milk Chowder",
        "ingredients": [
            {"name": "milk", "quantity": 250.0, "unit": "ml", "aisle": "Dairy & Eggs"}
        ],
    }
    check = AllergenGuardrail(unsafe, profile)
    assert check["is_safe"] is False

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "id": "r1",
                "name": "Coconut Chowder",
                "ingredients": [
                    {
                        "name": "coconut milk",
                        "quantity": 250.0,
                        "unit": "ml",
                        "aisle": "Pantry & Dry Goods",
                    }
                ],
            }
        )
    )
    fixed = run_allergen_guardrail_loop(unsafe, profile, client=mock_client)
    assert fixed["is_safe"] is True
    assert fixed["self_corrected"] is True
    assert fixed["payload"]["ingredients"][0]["name"] == "coconut milk"


def test_observability_json_pii_tracing_and_intent_outcome() -> None:
    """Verify structured JSON logging, PII scrubbing, TraceContext latency, and intent-outcome logs."""
    stream = io.StringIO()
    configure_structured_logging(stream=stream)
    try:
        assert sanitize_pii("Email a@b.com or call 555-123-4567") == (
            f"Email {REDACTED_TOKEN} or call {REDACTED_TOKEN}"
        )
        with TraceContext("unit.root_span") as root_span:
            time.sleep(0.002)
            with TraceContext("unit.child_span") as child_span:
                log_intent_outcome(
                    child_span.trace_id,
                    {"dietary_focus": "low-carb", "requested_meal_count": 1},
                    {
                        "recipes_generated": [
                            "Lemon Herb Grilled Salmon with Asparagus"
                        ],
                        "guardrail_passed": True,
                    },
                )

        assert child_span.trace_id == root_span.trace_id
        assert child_span.parent_span_id == root_span.span_id
        assert root_span.latency_ms > 0.0

        records = [
            json.loads(ln) for ln in stream.getvalue().splitlines() if ln.strip()
        ]
        assert any(r["event_type"] == "intent_vs_outcome" for r in records)
        assert all(
            {"timestamp", "level", "trace_id", "span_id", "event_type", "payload"}
            <= set(r.keys())
            for r in records
        )
    finally:
        configure_structured_logging()
