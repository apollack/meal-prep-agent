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

"""Unit tests for Concierge Meal Planner models, synthetic data, tools, and agent."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app import tools as tools_module
from app.agent import (
    CONCIERGE_SYSTEM_PROMPT,
    app,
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
    calculate_nutrition_summary,
    check_pantry_inventory,
    generate_grocery_list,
    load_user_profile,
    save_user_preferences,
    search_recipes,
)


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


def test_check_pantry_inventory() -> None:
    """Validate full pantry retrieval, category filtering, and bad-input handling."""
    all_items = check_pantry_inventory(user_id="default")
    assert all_items["status"] == "success"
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


def test_calculate_nutrition_summary() -> None:
    """Validate per-person and household macro aggregation and error responses."""
    summary = calculate_nutrition_summary(
        recipe_ids=["rec_001", "rec_006"], household_size=2
    )
    assert summary["status"] == "success"
    assert summary["meal_count"] == 2
    # rec_001 (460 kcal, 42g P) + rec_006 (470 kcal, 41g P) = 930 kcal, 83g P per person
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
    # rec_012 (2 servings): chicken thighs (360g), sun-dried tomatoes (40g), plus
    # spinach (120g), chicken broth (180ml), olive oil (20ml), garlic (4), lemon (1)
    # which are all covered by default pantry.json!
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

    # rec_009 yields 4 servings (680g lean ground turkey); scaling to household_size=2 -> 340g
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


def test_save_user_preferences_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate saving user preferences persists cleanly without mutating repo data."""
    temp_profile = tmp_path / "user_profile.json"
    temp_profile.write_text(
        tools_module.USER_PROFILE_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.setattr(tools_module, "USER_PROFILE_PATH", temp_profile)
    monkeypatch.setattr(tools_module, "_IN_MEMORY_PROFILES", {})

    saved = save_user_preferences(
        user_id="default",
        dietary_focus="Mediterranean",
        allergies=["Peanut", "Shellfish"],
        target_daily_calories=1850,
    )
    assert saved["status"] == "success"
    assert saved["persisted_to_disk"] is True
    assert saved["profile"]["dietary_focus"] == "mediterranean"
    assert saved["profile"]["allergies"] == ["peanuts", "shellfish"]
    assert saved["profile"]["target_daily_calories"] == 1850

    reloaded = json.loads(temp_profile.read_text(encoding="utf-8"))
    assert reloaded["target_daily_calories"] == 1850

    invalid_cal = save_user_preferences(user_id="default", target_daily_calories=300)
    assert invalid_cal["status"] == "error"


def test_root_agent_and_app_configuration() -> None:
    """Verify Concierge Meal Planner persona, registered tools, and memory callbacks."""
    assert root_agent.name == "meal_prep_agent"
    assert app.name == "app"
    assert "Concierge Meal Planner" in CONCIERGE_SYSTEM_PROMPT
    assert root_agent.before_agent_callback is load_user_memory_callback
    assert root_agent.after_agent_callback is save_session_memory_callback

    expected_tools = {
        search_recipes,
        check_pantry_inventory,
        calculate_nutrition_summary,
        generate_grocery_list,
        save_user_preferences,
    }
    assert expected_tools.issubset(set(root_agent.tools))
