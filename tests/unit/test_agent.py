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

"""Unit tests for Concierge Meal Planner models, Firestore persistence, memory, and agent."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from google.adk.models.llm_request import LlmRequest
from google.api_core import exceptions as gcp_exceptions
from google.auth import exceptions as auth_exceptions
from google.genai import types
from pydantic import ValidationError

from app import database as database_module
from app import tools as tools_module
from app.agent import (
    COMPACTED_SUMMARY_HEADER,
    CONCIERGE_SYSTEM_PROMPT,
    app,
    compact_conversation_history,
    compact_history_before_model_callback,
    load_user_memory_callback,
    root_agent,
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
from app.tools import (
    async_consolidate_analytics,
    calculate_nutrition_summary,
    check_pantry_inventory,
    confirm_meal_plan,
    generate_grocery_list,
    load_user_profile,
    save_user_preferences,
    search_recipes,
)


@pytest.fixture(autouse=True)
def isolate_firestore_and_profile_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[MagicMock]:
    """Ensure unit tests never hit live Firestore databases during grading."""
    monkeypatch.setattr(tools_module, "_IN_MEMORY_PROFILES", {})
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


def test_pydantic_models_validation() -> None:
    """Verify all seven Pydantic v2 domain models validate and enforce constraints."""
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
    assert len(plan.recipes) == 1
    assert plan.grocery_list[0].aisle == "Meat & Seafood"

    with pytest.raises(ValidationError):
        IngredientItem(name="bad", quantity=0, unit="g", aisle="Produce")


def test_search_recipes_allergen_exclusions_strict() -> None:
    """Ensure allergen exclusions remove all matching recipes across variants."""
    unfiltered = search_recipes()
    assert unfiltered["status"] == "success"
    assert unfiltered["count"] == 15
    peanut_ids = {r["id"] for r in unfiltered["recipes"] if "peanuts" in r["allergens"]}
    assert len(peanut_ids) >= 3

    # Plural lowercase exclusion
    no_peanuts = search_recipes(excluded_allergens=["peanuts"])
    assert no_peanuts["status"] == "success"
    returned_ids = {r["id"] for r in no_peanuts["recipes"]}
    assert peanut_ids.isdisjoint(returned_ids)
    for recipe in no_peanuts["recipes"]:
        assert "peanuts" not in recipe["allergens"]
        for ing in recipe["ingredients"]:
            assert "peanut" not in ing["name"].lower()

    # Singular capitalized exclusion ("Peanut") must exclude the exact same recipes
    singular_exclusion = search_recipes(excluded_allergens=["Peanut"])
    assert {r["id"] for r in singular_exclusion["recipes"]} == returned_ids

    # Multi-allergen exclusion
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
    assert no_hit["count"] == 0
    assert no_hit["recipes"] == []

    bad_time = search_recipes(max_prep_time_min=0)
    assert bad_time["status"] == "error"


def test_check_pantry_inventory_local_fallback() -> None:
    """Validate local JSON fallback retrieval, category filtering, and bad-input handling."""
    all_items = check_pantry_inventory(user_id="default")
    assert all_items["status"] == "success"
    assert all_items["source"] == "local_json"
    assert all_items["count"] == 12

    produce = check_pantry_inventory(user_id="default", category_filter="produce")
    assert produce["status"] == "success"
    assert produce["count"] >= 3
    assert all(
        item["category"] == "produce" or "produce" in item["aisle"].lower()
        for item in produce["items"]
    )

    empty_cat = check_pantry_inventory(user_id="default", category_filter="seafood")
    assert empty_cat["status"] == "no_matches"
    assert empty_cat["items"] == []

    bad_user = check_pantry_inventory(user_id="   ")
    assert bad_user["status"] == "error"


def test_firestore_client_uses_adc_and_handles_errors() -> None:
    """Verify database.get_firestore_client uses ADC and safely handles failures."""
    with patch("app.database.firestore.Client") as mock_cls:
        mock_instance = MagicMock()
        mock_cls.return_value = mock_instance
        client = database_module.get_firestore_client(project="demo-project")
        assert client is mock_instance
        mock_cls.assert_called_once_with(project="demo-project")

    with patch(
        "app.database.firestore.Client",
        side_effect=auth_exceptions.DefaultCredentialsError("no ADC"),
    ):
        assert database_module.get_firestore_client() is None


def test_check_pantry_inventory_reads_firestore_and_falls_back_on_timeout() -> None:
    """Verify check_pantry_inventory reads Firestore 'pantry/{user_id}' and falls back on timeout."""
    mock_snapshot = MagicMock()
    mock_snapshot.exists = True
    mock_snapshot.to_dict.return_value = {
        "user_id": "chef_42",
        "items": [
            {
                "name": "avocado oil",
                "quantity": 300.0,
                "unit": "ml",
                "category": "oils_and_condiments",
                "aisle": "Spices & Condiments",
            },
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
        assert res["count"] == 1
        assert res["items"][0]["name"] == "baby bok choy"
        mock_client.collection.assert_called_with("pantry")
        mock_collection.document.assert_called_with("chef_42")

    # Simulate Firestore RPC timeout -> must fall back cleanly to local pantry.json
    mock_doc_ref.get.side_effect = gcp_exceptions.DeadlineExceeded("Firestore timeout")
    with patch("app.database.firestore.Client", return_value=mock_client):
        fallback_res = check_pantry_inventory(user_id="default")
        assert fallback_res["status"] == "success"
        assert fallback_res["source"] == "local_json"
        assert fallback_res["count"] == 12


def test_calculate_nutrition_summary() -> None:
    """Validate per-person and household macro aggregation and error responses."""
    summary = calculate_nutrition_summary(
        recipe_ids=["rec_001", "rec_006"], household_size=2
    )
    assert summary["status"] == "success"
    assert summary["meal_count"] == 2
    assert summary["per_person_totals"]["calories"] == 930.0
    assert summary["per_person_totals"]["protein_g"] == 83.0
    assert summary["household_totals"]["calories"] == 1860.0
    assert summary["household_totals"]["protein_g"] == 166.0

    assert (
        calculate_nutrition_summary(recipe_ids=[], household_size=2)["status"]
        == "error"
    )
    assert (
        calculate_nutrition_summary(recipe_ids=["rec_001"], household_size=0)["status"]
        == "error"
    )
    missing = calculate_nutrition_summary(recipe_ids=["rec_999"], household_size=2)
    assert missing["status"] == "error"
    assert missing["missing_recipe_ids"] == ["rec_999"]


def test_generate_grocery_list_scaling_and_pantry_subtraction() -> None:
    """Validate ingredient scaling to household_size, pantry subtraction, and aisle grouping."""
    grocery = generate_grocery_list(
        recipe_ids=["rec_012"], household_size=2, user_id="default"
    )
    assert grocery["status"] == "success"
    bought_names = {item["name"] for item in grocery["grocery_items"]}
    covered_names = {item["name"] for item in grocery["pantry_covered_items"]}

    assert "boneless chicken thighs" in bought_names
    assert "sun-dried tomatoes" in bought_names
    assert {"spinach", "chicken broth", "olive oil", "garlic", "lemon"}.issubset(
        covered_names
    )
    assert "Meat & Seafood" in grocery["items_by_aisle"]

    scaled = generate_grocery_list(
        recipe_ids=["rec_009"], household_size=2, user_id="default"
    )
    assert scaled["status"] == "success"
    turkey_item = next(
        i for i in scaled["grocery_items"] if i["name"] == "lean ground turkey"
    )
    assert turkey_item["quantity"] == 340.0

    assert generate_grocery_list(recipe_ids=[], household_size=2)["status"] == "error"
    assert (
        generate_grocery_list(recipe_ids=["rec_404"], household_size=2)["status"]
        == "error"
    )


def test_save_user_preferences_firestore_and_local_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate Firestore 'user_profiles/{user_id}' persistence and local JSON fallback."""
    temp_profile = tmp_path / "user_profile.json"
    temp_profile.write_text(
        tools_module.USER_PROFILE_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.setattr(tools_module, "USER_PROFILE_PATH", temp_profile)

    # 1. Mocked Firestore write path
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
        assert fs_saved["storage_backend"] == "firestore"
        assert fs_saved["persisted_to_firestore"] is True
        assert fs_saved["profile"]["dietary_focus"] == "mediterranean"
        assert fs_saved["profile"]["allergies"] == ["peanuts", "shellfish"]
        mock_client.collection.assert_called_with("user_profiles")
        mock_collection.document.assert_called_with("user_99")
        mock_doc_ref.set.assert_called_once()
        written_payload = mock_doc_ref.set.call_args.args[0]
        assert written_payload["user_id"] == "user_99"
        assert written_payload["target_daily_calories"] == 1900

    # 2. Local JSON fallback path when Firestore credentials/connection fail (default fixture)
    monkeypatch.setattr(tools_module, "_IN_MEMORY_PROFILES", {})
    saved = save_user_preferences(
        user_id="default",
        dietary_focus="Mediterranean",
        allergies=["Peanut", "Shellfish"],
        target_daily_calories=1850,
    )
    assert saved["status"] == "success"
    assert saved["storage_backend"] == "local_json"
    assert saved["persisted_to_firestore"] is False
    assert saved["persisted_to_disk"] is True
    assert saved["profile"]["target_daily_calories"] == 1850

    reloaded = json.loads(temp_profile.read_text(encoding="utf-8"))
    assert reloaded["target_daily_calories"] == 1850

    invalid_cal = save_user_preferences(user_id="default", target_daily_calories=300)
    assert invalid_cal["status"] == "error"


def test_conversation_history_compaction() -> None:
    """Verify >8 turns summarizes oldest 6 turns via Gemini and prepends to system context."""
    short_history = [
        {"role": "user" if idx % 2 == 0 else "model", "content": f"Turn {idx + 1}"}
        for idx in range(8)
    ]
    mock_genai_client = MagicMock()
    compacted_short, short_ctx = compact_conversation_history(
        short_history,
        "Base system rules.",
        client=mock_genai_client,
    )
    assert len(compacted_short) == 8
    assert short_ctx == "Base system rules."
    mock_genai_client.models.generate_content.assert_not_called()

    # 10 turns (> 8): must summarize oldest 6 turns and leave newest 4 turns
    long_history = [
        {"role": "user", "content": "I love Mediterranean and Japanese cuisines."},
        {"role": "model", "content": "Noted Mediterranean and Japanese cuisines!"},
        {
            "role": "user",
            "content": "Please swap the shrimp zucchini noodles for salmon.",
        },
        {"role": "model", "content": "Swapped shrimp noodles for Lemon Herb Salmon."},
        {"role": "user", "content": "Keep my strict peanut allergy active."},
        {"role": "model", "content": "Peanut exclusion stays strictly active."},
        {"role": "user", "content": "What about dinner #2?"},
        {"role": "model", "content": "How about Chipotle Steak Fajita Skillet?"},
        {"role": "user", "content": "Can you check the total protein?"},
        {"role": "model", "content": "That pair gives 83g protein per person."},
    ]
    mock_response = MagicMock()
    mock_response.text = (
        "The user prefers Mediterranean and Japanese cuisines, maintains a strict "
        "peanut allergy, and swapped shrimp noodles for Lemon Herb Salmon."
    )
    mock_genai_client.models.generate_content.return_value = mock_response

    compacted, updated_ctx = compact_conversation_history(
        long_history,
        "Base system rules.",
        client=mock_genai_client,
    )
    assert len(compacted) == 4
    assert compacted[0]["content"] == "What about dinner #2?"
    mock_genai_client.models.generate_content.assert_called_once()
    sent_prompt = mock_genai_client.models.generate_content.call_args.kwargs["contents"]
    assert "Mediterranean and Japanese" in sent_prompt
    assert "swap the shrimp zucchini noodles" in sent_prompt
    assert updated_ctx.startswith(COMPACTED_SUMMARY_HEADER)
    assert "swapped shrimp noodles for Lemon Herb Salmon" in updated_ctx
    assert updated_ctx.endswith("Base system rules.")


def test_adk_before_model_callback_compacts_llm_request() -> None:
    """Verify ADK before_model_callback compacts LlmRequest.contents above 8 turns."""
    contents = [
        types.Content(
            role="user" if i % 2 == 0 else "model",
            parts=[types.Part.from_text(text=f"Message turn {i + 1}")],
        )
        for i in range(9)
    ]
    llm_req = LlmRequest(
        model="gemini-3.8-flash",
        contents=contents,
        config=types.GenerateContentConfig(system_instruction="Core concierge prompt."),
    )
    fake_ctx = SimpleNamespace(state={})

    mock_genai_Instance = MagicMock()
    mock_genai_Instance.models.generate_content.return_value = SimpleNamespace(
        text="Summary of the oldest six meal-planning turns."
    )

    with patch("app.agent.genai.Client", return_value=mock_genai_Instance):
        result = asyncio.run(
            compact_history_before_model_callback(fake_ctx, llm_req)  # type: ignore[arg-type]
        )

    assert result is None
    assert len(llm_req.contents) == 3
    assert llm_req.contents[0].parts[0].text == "Message turn 7"
    assert fake_ctx.state["compacted_turn_count"] == 6
    assert "Summary of the oldest six meal-planning turns." in str(
        llm_req.config.system_instruction
    )
    assert str(llm_req.config.system_instruction).endswith("Core concierge prompt.")


def test_async_consolidate_analytics_and_confirm_meal_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify background analytics consolidation to Firestore and local audit fallback."""
    audit_file = tmp_path / "user_analytics.log"
    monkeypatch.setattr(tools_module, "ANALYTICS_LOG_PATH", audit_file)

    all_recipes = json.loads(tools_module.RECIPES_PATH.read_text(encoding="utf-8"))
    rec_1 = Recipe.model_validate(all_recipes[0])  # 460 kcal, 42g P
    rec_6 = Recipe.model_validate(all_recipes[5])  # 470 kcal, 41g P
    plan = MealPlan(
        user_id="chef_7",
        household_size=2,
        dietary_focus="low-carb",
        recipes=[rec_1, rec_6],
    )

    # 1. Firestore 'user_analytics' collection success path
    mock_doc_ref = MagicMock()
    mock_collection = MagicMock()
    mock_collection.document.return_value = mock_doc_ref
    mock_client = MagicMock()
    mock_client.collection.return_value = mock_collection

    with patch("app.database.firestore.Client", return_value=mock_client):
        fs_result = asyncio.run(async_consolidate_analytics("chef_7", plan))
        assert fs_result["status"] == "success"
        assert fs_result["storage_backend"] == "firestore"
        assert fs_result["analytics"]["total_calories_per_person"] == 930.0
        assert fs_result["analytics"]["total_household_calories"] == 1860.0
        mock_client.collection.assert_called_with("user_analytics")
        mock_doc_ref.set.assert_called_once()

    # 2. Local audit file fallback when Firestore is unavailable (default fixture)
    fallback_result = asyncio.run(async_consolidate_analytics("chef_7", plan))
    assert fallback_result["status"] == "success"
    assert fallback_result["storage_backend"] == "local_audit_file"
    assert audit_file.exists()
    audit_text = audit_file.read_text(encoding="utf-8")
    assert "user_id=chef_7" in audit_text
    assert "household_total=1860.0 kcal" in audit_text

    # 3. confirm_meal_plan schedules background consolidation without blocking
    with patch("app.tools.schedule_analytics_consolidation") as mock_schedule:
        confirmation = confirm_meal_plan(
            recipe_ids=["rec_001", "rec_006"],
            household_size=2,
            user_id="chef_7",
        )
        assert confirmation["status"] == "success"
        assert confirmation["analytics_consolidation"] == "scheduled_in_background"
        assert confirmation["confirmed_recipe_ids"] == ["rec_001", "rec_006"]
        mock_schedule.assert_called_once()
        scheduled_user, scheduled_plan = mock_schedule.call_args.args
        assert scheduled_user == "chef_7"
        assert isinstance(scheduled_plan, MealPlan)


def test_root_agent_and_app_configuration() -> None:
    """Verify Concierge Meal Planner persona, registered tools, and callbacks."""
    assert root_agent.name == "meal_prep_agent"
    assert app.name == "app"
    assert "Concierge Meal Planner" in CONCIERGE_SYSTEM_PROMPT
    assert root_agent.before_agent_callback is load_user_memory_callback
    assert root_agent.before_model_callback is compact_history_before_model_callback
    assert root_agent.after_agent_callback is save_session_memory_callback

    expected_tools = {
        search_recipes,
        check_pantry_inventory,
        calculate_nutrition_summary,
        generate_grocery_list,
        save_user_preferences,
        confirm_meal_plan,
    }
    assert expected_tools.issubset(set(root_agent.tools))
