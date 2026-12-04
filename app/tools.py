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

"""ADK-compatible tools for the Concierge Meal Planner agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from google.adk.tools import ToolContext
from pydantic import ValidationError

from app.models import (
    GroceryItem,
    MacroNutrients,
    MealPlan,
    PantryItem,
    Recipe,
    UserProfile,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RECIPES_PATH = DATA_DIR / "recipes.json"
PANTRY_PATH = DATA_DIR / "pantry.json"
USER_PROFILE_PATH = DATA_DIR / "user_profile.json"

# In-memory fallback cache for user profiles when running on read-only mounts.
_IN_MEMORY_PROFILES: dict[str, dict[str, Any]] = {}

_ALLERGEN_ALIASES: dict[str, str] = {
    "peanut": "peanuts",
    "peanuts": "peanuts",
    "egg": "eggs",
    "eggs": "eggs",
    "tree-nut": "tree-nuts",
    "tree-nuts": "tree-nuts",
    "treenut": "tree-nuts",
    "treenuts": "tree-nuts",
    "milk": "dairy",
    "lactose": "dairy",
    "dairy": "dairy",
    "gluten": "wheat",
    "wheat": "wheat",
    "shrimp": "shellfish",
    "shellfish": "shellfish",
    "fish": "fish",
    "soy": "soy",
    "sesame": "sesame",
}

_QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "dish",
        "dishes",
        "food",
        "for",
        "idea",
        "ideas",
        "meal",
        "meals",
        "option",
        "options",
        "prep",
        "quick",
        "recipe",
        "recipes",
        "some",
        "the",
        "with",
    }
)


def _normalize_token(value: str) -> str:
    """Normalize tags/categories to lowercase hyphenated strings."""
    return "-".join(value.strip().lower().replace("_", " ").split())


def _normalize_allergen(value: str) -> str:
    """Normalize an allergen string so singular/plural variants match reliably."""
    token = _normalize_token(value)
    return _ALLERGEN_ALIASES.get(token, token)


def _load_recipes() -> tuple[list[Recipe] | None, str | None]:
    """Load and validate all recipes from ``RECIPES_PATH``."""
    try:
        raw = json.loads(RECIPES_PATH.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return None, "Recipes data file must contain a JSON array."
        return [Recipe.model_validate(entry) for entry in raw], None
    except FileNotFoundError:
        return None, f"Recipes file not found at {RECIPES_PATH}."
    except (json.JSONDecodeError, ValidationError, OSError) as exc:
        return None, f"Failed to load recipes data: {exc}"


def _load_pantry_for_user(
    user_id: str,
) -> tuple[list[PantryItem] | None, str, str | None]:
    """Load pantry items for ``user_id``, falling back to the ``default`` household."""
    try:
        raw = json.loads(PANTRY_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            items_raw = raw
            resolved_user = user_id
        elif isinstance(raw, dict):
            if user_id in raw:
                items_raw = raw[user_id]
                resolved_user = user_id
            elif "default" in raw:
                items_raw = raw["default"]
                resolved_user = "default"
            else:
                return [], user_id, None
        else:
            return None, user_id, "Pantry data file has an unsupported structure."
        return [PantryItem.model_validate(i) for i in items_raw], resolved_user, None
    except FileNotFoundError:
        return None, user_id, f"Pantry file not found at {PANTRY_PATH}."
    except (json.JSONDecodeError, ValidationError, OSError) as exc:
        return None, user_id, f"Failed to load pantry data: {exc}"


def load_user_profile(user_id: str = "default") -> UserProfile:
    """Load ``UserProfile`` from cache or ``USER_PROFILE_PATH`` with safe defaults."""
    clean_id = user_id.strip() or "default"
    if clean_id in _IN_MEMORY_PROFILES:
        return UserProfile.model_validate(_IN_MEMORY_PROFILES[clean_id])

    try:
        raw = json.loads(USER_PROFILE_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            # Support either a single profile object or a mapping keyed by user_id.
            if "household_size" in raw or "dietary_focus" in raw or "allergies" in raw:
                profile = UserProfile.model_validate(raw)
                if clean_id != profile.user_id:
                    profile = profile.model_copy(update={"user_id": clean_id})
                return profile
            if clean_id in raw and isinstance(raw[clean_id], dict):
                return UserProfile.model_validate(raw[clean_id])
            if "default" in raw and isinstance(raw["default"], dict):
                base = UserProfile.model_validate(raw["default"])
                return base.model_copy(update={"user_id": clean_id})
    except (FileNotFoundError, json.JSONDecodeError, ValidationError, OSError):
        pass

    return UserProfile(
        user_id=clean_id,
        household_size=2,
        dietary_focus="low-carb",
        allergies=["peanuts"],
        target_daily_calories=2000,
    )


def format_user_profile_summary(profile: UserProfile) -> str:
    """Format a concise summary of user preferences for prompt injection."""
    allergies_str = ", ".join(profile.allergies) if profile.allergies else "none"
    cuisines_str = (
        ", ".join(profile.preferred_cuisines) if profile.preferred_cuisines else "any"
    )
    return (
        f"Active User Profile (user_id='{profile.user_id}'): "
        f"household_size={profile.household_size}, "
        f"dietary_focus='{profile.dietary_focus}', "
        f"strict_allergies=[{allergies_str}], "
        f"target_daily_calories={profile.target_daily_calories} kcal/person, "
        f"preferred_cuisines=[{cuisines_str}], "
        f"max_weeknight_prep_min={profile.max_weeknight_prep_min}."
    )


def _recipe_contains_allergen(recipe: Recipe, normalized_excluded: set[str]) -> bool:
    """Check both explicit allergen tags and ingredient names for excluded allergens."""
    if not normalized_excluded:
        return False

    recipe_allergens = {_normalize_allergen(a) for a in recipe.allergens if a.strip()}
    if recipe_allergens & normalized_excluded:
        return True

    # Defense-in-depth: also scan ingredient names for explicit allergen terms.
    ingredient_blob = " ".join(ing.name.lower() for ing in recipe.ingredients)
    for allergen in normalized_excluded:
        singular = allergen.rstrip("s")
        if allergen in ingredient_blob or (
            len(singular) >= 3 and singular in ingredient_blob
        ):
            return True
    return False


def _recipe_matches_query(recipe: Recipe, query: str) -> bool:
    """Match a free-text query against title, cuisine, meal type, tags, and ingredients."""
    cleaned = query.strip().lower()
    if not cleaned:
        return True

    searchable = " ".join(
        [
            recipe.id.lower(),
            recipe.name.lower(),
            recipe.description.lower(),
            recipe.cuisine.lower(),
            recipe.meal_type.lower(),
            " ".join(t.lower() for t in recipe.dietary_tags),
            " ".join(t.lower().replace("-", " ") for t in recipe.dietary_tags),
            " ".join(ing.name.lower() for ing in recipe.ingredients),
        ]
    )
    if cleaned in searchable:
        return True

    raw_tokens = [
        tok.strip(",.!?")
        for tok in cleaned.replace("-", " ").split()
        if tok.strip(",.!?")
    ]
    meaningful = [tok for tok in raw_tokens if tok not in _QUERY_STOPWORDS]
    tokens = meaningful or raw_tokens
    return all(token in searchable for token in tokens)


def search_recipes(
    query: str = "",
    dietary_tags: list[str] | None = None,
    max_prep_time_min: int | None = None,
    excluded_allergens: list[str] | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search synthetic recipes by keyword, dietary tags, prep time, and allergen exclusions.

    Args:
        query: Optional keyword(s) matching recipe name, cuisine, meal type, or ingredients.
        dietary_tags: Optional list of required dietary tags (e.g. ['low-carb', 'gluten-free']).
        max_prep_time_min: Optional maximum active preparation time in minutes.
        excluded_allergens: Optional list of allergens that MUST be strictly excluded
            (e.g. ['peanuts', 'dairy']).

    Returns:
        A structured dictionary with status, applied filters, count, and matching recipes.
    """
    if max_prep_time_min is not None and max_prep_time_min <= 0:
        return {
            "status": "error",
            "message": "max_prep_time_min must be a positive integer greater than 0.",
        }

    recipes, err = _load_recipes()
    if err or recipes is None:
        return {"status": "error", "message": err or "Unable to load recipes."}

    required_tags = {
        _normalize_token(tag) for tag in (dietary_tags or []) if tag and tag.strip()
    }
    blocked_allergens = {
        _normalize_allergen(item)
        for item in (excluded_allergens or [])
        if item and item.strip()
    }

    matches: list[Recipe] = []
    for recipe in recipes:
        if _recipe_contains_allergen(recipe, blocked_allergens):
            continue

        if max_prep_time_min is not None and recipe.prep_time_min > max_prep_time_min:
            continue

        if required_tags:
            recipe_tags = {_normalize_token(t) for t in recipe.dietary_tags}
            if not required_tags.issubset(recipe_tags):
                continue

        if not _recipe_matches_query(recipe, query):
            continue

        matches.append(recipe)

    applied_filters = {
        "query": query,
        "dietary_tags": sorted(required_tags),
        "max_prep_time_min": max_prep_time_min,
        "excluded_allergens": sorted(blocked_allergens),
    }

    if tool_context is not None:
        tool_context.state["last_recipe_search"] = {
            "filters": applied_filters,
            "matched_ids": [r.id for r in matches],
        }

    if not matches:
        return {
            "status": "no_matches",
            "count": 0,
            "applied_filters": applied_filters,
            "recipes": [],
            "message": (
                "No recipes matched all search criteria and allergen exclusions. "
                "Try relaxing prep time, dietary tags, or keyword filters while "
                "keeping allergen exclusions intact."
            ),
        }

    return {
        "status": "success",
        "count": len(matches),
        "applied_filters": applied_filters,
        "recipes": [recipe.model_dump() for recipe in matches],
    }


def check_pantry_inventory(
    user_id: str = "default",
    category_filter: str | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Check the household pantry inventory for available ingredients.

    Args:
        user_id: Identifier for the user or household (defaults to 'default').
        category_filter: Optional category or aisle filter (e.g. 'produce', 'dairy', 'spices').

    Returns:
        A dictionary containing status, item count, and matching PantryItem records.
    """
    if not user_id or not user_id.strip():
        return {
            "status": "error",
            "message": "user_id cannot be empty when checking pantry inventory.",
        }

    items, resolved_user, err = _load_pantry_for_user(user_id.strip())
    if err or items is None:
        return {"status": "error", "message": err or "Unable to load pantry inventory."}

    if category_filter and category_filter.strip():
        needle = _normalize_token(category_filter)
        needle_words = needle.replace("-", " ")
        filtered = [
            item
            for item in items
            if needle in _normalize_token(item.category)
            or needle in _normalize_token(item.aisle)
            or needle_words in item.category.lower().replace("_", " ")
            or needle_words in item.aisle.lower()
        ]
    else:
        filtered = items

    if tool_context is not None:
        tool_context.state["last_pantry_check_user"] = resolved_user

    if not filtered:
        return {
            "status": "no_matches",
            "user_id": user_id.strip(),
            "resolved_user_id": resolved_user,
            "category_filter": category_filter,
            "count": 0,
            "items": [],
            "message": (
                f"No pantry items matched category_filter='{category_filter}'. "
                "Call check_pantry_inventory without category_filter to view all items."
            ),
        }

    return {
        "status": "success",
        "user_id": user_id.strip(),
        "resolved_user_id": resolved_user,
        "category_filter": category_filter,
        "count": len(filtered),
        "items": [item.model_dump() for item in filtered],
    }


def calculate_nutrition_summary(
    recipe_ids: list[str],
    household_size: int = 2,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Calculate per-person and total household macronutrients for selected recipes.

    Args:
        recipe_ids: List of recipe IDs (e.g. ['rec_001', 'rec_006']) in the meal plan.
        household_size: Number of people in the household (must be >= 1).

    Returns:
        A dictionary with per-recipe macros, per-person totals/averages, and household totals.
    """
    if not recipe_ids:
        return {
            "status": "error",
            "message": "recipe_ids cannot be empty; provide at least one recipe ID.",
        }
    if household_size <= 0:
        return {
            "status": "error",
            "message": "household_size must be a positive integer (>= 1).",
        }

    recipes, err = _load_recipes()
    if err or recipes is None:
        return {"status": "error", "message": err or "Unable to load recipes."}

    recipe_map = {r.id: r for r in recipes}
    cleaned_ids = [rid.strip() for rid in recipe_ids if rid and rid.strip()]
    if not cleaned_ids:
        return {
            "status": "error",
            "message": "recipe_ids contained no valid non-empty IDs.",
        }

    missing = [rid for rid in cleaned_ids if rid not in recipe_map]
    if missing:
        return {
            "status": "error",
            "missing_recipe_ids": missing,
            "available_recipe_ids": sorted(recipe_map.keys()),
            "message": f"Unknown recipe ID(s): {', '.join(missing)}.",
        }

    selected = [recipe_map[rid] for rid in cleaned_ids]

    total_calories = sum(r.macros_per_serving.calories for r in selected)
    total_protein = sum(r.macros_per_serving.protein_g for r in selected)
    total_carbs = sum(r.macros_per_serving.carbs_g for r in selected)
    total_fat = sum(r.macros_per_serving.fat_g for r in selected)
    total_fiber = sum(r.macros_per_serving.fiber_g for r in selected)

    per_person_totals = MacroNutrients(
        calories=round(total_calories, 1),
        protein_g=round(total_protein, 1),
        carbs_g=round(total_carbs, 1),
        fat_g=round(total_fat, 1),
        fiber_g=round(total_fiber, 1),
    )
    meal_count = len(selected)
    per_person_avg = per_person_totals.scaled(1.0 / meal_count)
    household_totals = per_person_totals.scaled(float(household_size))

    recipe_breakdown = [
        {
            "recipe_id": r.id,
            "name": r.name,
            "macros_per_serving": r.macros_per_serving.model_dump(),
            "household_macros": r.macros_per_serving.scaled(
                float(household_size)
            ).model_dump(),
        }
        for r in selected
    ]

    summary = {
        "status": "success",
        "meal_count": meal_count,
        "household_size": household_size,
        "per_person_totals": per_person_totals.model_dump(),
        "per_person_average_per_meal": per_person_avg.model_dump(),
        "household_totals": household_totals.model_dump(),
        "recipes": recipe_breakdown,
    }
    if tool_context is not None:
        tool_context.state["last_nutrition_summary"] = summary
    return summary


def generate_grocery_list(
    recipe_ids: list[str],
    household_size: int = 2,
    user_id: str = "default",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Generate an aisle-organized grocery list scaled to household size and net of pantry stock.

    Args:
        recipe_ids: List of recipe IDs to shop for (e.g. ['rec_001', 'rec_012']).
        household_size: Number of people to scale each recipe's ingredients for (>= 1).
        user_id: User or household ID whose pantry stock should be subtracted.

    Returns:
        A dictionary containing aisle-grouped grocery items, flat grocery items,
        and items already fully covered by the household pantry.
    """
    if not recipe_ids:
        return {
            "status": "error",
            "message": "recipe_ids cannot be empty; provide at least one recipe ID.",
        }
    if household_size <= 0:
        return {
            "status": "error",
            "message": "household_size must be a positive integer (>= 1).",
        }
    if not user_id or not user_id.strip():
        return {
            "status": "error",
            "message": "user_id cannot be empty.",
        }

    recipes, err = _load_recipes()
    if err or recipes is None:
        return {"status": "error", "message": err or "Unable to load recipes."}

    recipe_map = {r.id: r for r in recipes}
    cleaned_ids = [rid.strip() for rid in recipe_ids if rid and rid.strip()]
    if not cleaned_ids:
        return {
            "status": "error",
            "message": "recipe_ids contained no valid non-empty IDs.",
        }

    missing = [rid for rid in cleaned_ids if rid not in recipe_map]
    if missing:
        return {
            "status": "error",
            "missing_recipe_ids": missing,
            "available_recipe_ids": sorted(recipe_map.keys()),
            "message": f"Unknown recipe ID(s): {', '.join(missing)}.",
        }

    pantry_items, resolved_user, pantry_err = _load_pantry_for_user(user_id.strip())
    if pantry_err or pantry_items is None:
        return {"status": "error", "message": pantry_err or "Unable to load pantry."}

    pantry_lookup: dict[tuple[str, str], float] = {}
    for p_item in pantry_items:
        key = (p_item.name.strip().lower(), p_item.unit.strip().lower())
        pantry_lookup[key] = pantry_lookup.get(key, 0.0) + p_item.quantity

    aggregated: dict[tuple[str, str], dict[str, Any]] = {}
    selected_recipes = [recipe_map[rid] for rid in cleaned_ids]

    for recipe in selected_recipes:
        scale = household_size / float(recipe.servings)
        for ing in recipe.ingredients:
            key = (ing.name.strip().lower(), ing.unit.strip().lower())
            scaled_qty = ing.quantity * scale
            if key not in aggregated:
                aggregated[key] = {
                    "name": ing.name.strip(),
                    "required_quantity": 0.0,
                    "unit": ing.unit.strip(),
                    "aisle": ing.aisle.strip(),
                    "source_recipes": [],
                }
            aggregated[key]["required_quantity"] += scaled_qty
            if recipe.name not in aggregated[key]["source_recipes"]:
                aggregated[key]["source_recipes"].append(recipe.name)

    grocery_models: list[GroceryItem] = []
    pantry_covered: list[dict[str, Any]] = []

    for key, entry in sorted(
        aggregated.items(), key=lambda pair: (pair[1]["aisle"], pair[1]["name"])
    ):
        required_qty = round(entry["required_quantity"], 2)
        in_pantry = round(pantry_lookup.get(key, 0.0), 2)
        net_qty = round(required_qty - in_pantry, 2)

        if net_qty <= 0:
            pantry_covered.append(
                {
                    "name": entry["name"],
                    "required_quantity": required_qty,
                    "in_pantry_quantity": in_pantry,
                    "unit": entry["unit"],
                    "aisle": entry["aisle"],
                }
            )
        else:
            grocery_models.append(
                GroceryItem(
                    name=entry["name"],
                    quantity=net_qty,
                    unit=entry["unit"],
                    aisle=entry["aisle"],
                    in_pantry_quantity=in_pantry,
                    source_recipes=entry["source_recipes"],
                )
            )

    items_by_aisle: dict[str, list[dict[str, Any]]] = {}
    for g_item in grocery_models:
        items_by_aisle.setdefault(g_item.aisle, []).append(g_item.model_dump())

    profile = load_user_profile(user_id.strip())
    total_macros = MacroNutrients(
        calories=round(sum(r.macros_per_serving.calories for r in selected_recipes), 1),
        protein_g=round(
            sum(r.macros_per_serving.protein_g for r in selected_recipes), 1
        ),
        carbs_g=round(sum(r.macros_per_serving.carbs_g for r in selected_recipes), 1),
        fat_g=round(sum(r.macros_per_serving.fat_g for r in selected_recipes), 1),
        fiber_g=round(sum(r.macros_per_serving.fiber_g for r in selected_recipes), 1),
    )
    meal_plan = MealPlan(
        user_id=user_id.strip(),
        household_size=household_size,
        dietary_focus=profile.dietary_focus,
        excluded_allergens=profile.allergies,
        recipes=selected_recipes,
        total_macros_per_person=total_macros,
        grocery_list=grocery_models,
    )

    result = {
        "status": "success",
        "user_id": user_id.strip(),
        "resolved_pantry_user_id": resolved_user,
        "household_size": household_size,
        "recipe_ids": cleaned_ids,
        "total_items_to_buy": len(grocery_models),
        "grocery_items": [item.model_dump() for item in grocery_models],
        "items_by_aisle": items_by_aisle,
        "pantry_covered_items": pantry_covered,
    }
    if tool_context is not None:
        tool_context.state["current_meal_plan"] = meal_plan.model_dump()
    return result


def save_user_preferences(
    user_id: str = "default",
    dietary_focus: str | None = None,
    allergies: list[str] | None = None,
    target_daily_calories: int | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Save or update a user's dietary focus, allergen exclusions, and daily calorie goal.

    Args:
        user_id: Identifier for the user whose profile is being updated.
        dietary_focus: Optional primary dietary focus (e.g. 'low-carb', 'vegan', 'mediterranean').
        allergies: Optional complete list of allergens to exclude (e.g. ['peanuts', 'shellfish']).
        target_daily_calories: Optional daily calorie target per person (between 800 and 10000).

    Returns:
        A dictionary containing status, persistence details, and the updated UserProfile.
    """
    if not user_id or not user_id.strip():
        return {
            "status": "error",
            "message": "user_id cannot be empty when saving preferences.",
        }

    if target_daily_calories is not None and not (
        800 <= target_daily_calories <= 10000
    ):
        return {
            "status": "error",
            "message": (
                "target_daily_calories must be between 800 and 10000 kcal per day."
            ),
        }

    clean_id = user_id.strip()
    current = load_user_profile(clean_id)

    updates: dict[str, Any] = {"user_id": clean_id}
    if dietary_focus is not None and dietary_focus.strip():
        updates["dietary_focus"] = _normalize_token(dietary_focus)
    if allergies is not None:
        updates["allergies"] = [
            _normalize_allergen(a) for a in allergies if a and a.strip()
        ]
    if target_daily_calories is not None:
        updates["target_daily_calories"] = target_daily_calories

    try:
        updated_profile = UserProfile.model_validate(
            {**current.model_dump(), **updates}
        )
    except ValidationError as exc:
        return {
            "status": "error",
            "message": f"Invalid user preference values: {exc}",
        }

    profile_dict = updated_profile.model_dump()
    _IN_MEMORY_PROFILES[clean_id] = profile_dict

    persisted_to_disk = False
    try:
        USER_PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        USER_PROFILE_PATH.write_text(
            json.dumps(profile_dict, indent=2) + "\n", encoding="utf-8"
        )
        persisted_to_disk = True
    except OSError:
        # Container filesystem may be read-only; in-memory and session state still persist.
        persisted_to_disk = False

    if tool_context is not None:
        tool_context.state["user_profile"] = profile_dict
        tool_context.state["user_profile_summary"] = format_user_profile_summary(
            updated_profile
        )

    return {
        "status": "success",
        "persisted_to_disk": persisted_to_disk,
        "profile": profile_dict,
        "message": "User preferences saved successfully.",
    }
