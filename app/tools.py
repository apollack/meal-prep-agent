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

"""ADK tools, AllergenGuardrail validator, HITL plan gate, and async analytics."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import tempfile
import threading
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google.adk.tools import ToolContext
from pydantic import ValidationError

from app.database import (
    fetch_meal_plan_from_firestore,
    fetch_pantry_from_firestore,
    fetch_user_profile_from_firestore,
    log_analytics_to_firestore,
    save_meal_plan_to_firestore,
    save_user_profile_to_firestore,
    update_meal_plan_status_in_firestore,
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
from app.telemetry import emit_structured_log, sanitize_pii, traced_tool

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RECIPES_PATH = DATA_DIR / "recipes.json"
PANTRY_PATH = DATA_DIR / "pantry.json"
USER_PROFILE_PATH = DATA_DIR / "user_profile.json"
ANALYTICS_LOG_PATH = DATA_DIR / "user_analytics.log"

HITL_APPROVAL_PROMPT = (
    "Please review this draft meal plan. Type 'Approve' to lock this schedule "
    "and generate your aisle-sorted grocery shopping list."
)

# In-memory caches for local/read-only fallback and session-spanning state.
_IN_MEMORY_PROFILES: dict[str, dict[str, Any]] = {}
_IN_MEMORY_MEAL_PLANS: dict[str, dict[str, Any]] = {}
_CUSTOM_RECIPES: dict[str, Recipe] = {}

# Strong references to in-flight asyncio tasks so GC cannot collect them early.
_BACKGROUND_ANALYTICS_TASKS: set[asyncio.Task[dict[str, Any]]] = set()
_AUDIT_LOG_LOCK = threading.Lock()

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

# Ingredient keywords associated with each canonical allergen category.
_ALLERGEN_INGREDIENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "peanuts": ("peanut", "peanuts", "groundnut"),
    "dairy": (
        "milk",
        "butter",
        "cream",
        "cheese",
        "feta",
        "parmesan",
        "cheddar",
        "mozzarella",
        "yogurt",
        "whey",
        "casein",
        "ghee",
    ),
    "eggs": ("egg", "eggs", "mayonnaise"),
    "tree-nuts": (
        "almond",
        "walnut",
        "cashew",
        "pecan",
        "pistachio",
        "hazelnut",
        "macadamia",
        "pine nut",
        "tree nut",
    ),
    "wheat": (
        "wheat",
        "all-purpose flour",
        "bread",
        "breadcrumbs",
        "pasta",
        "couscous",
        "seitan",
        "barley",
        "rye",
    ),
    "soy": ("soy", "tofu", "tempeh", "edamame", "miso", "tamari"),
    "shellfish": (
        "shrimp",
        "prawn",
        "crab",
        "lobster",
        "scallop",
        "clam",
        "mussel",
        "oyster",
        "shellfish",
    ),
    "fish": (
        "salmon",
        "tuna",
        "cod",
        "tilapia",
        "halibut",
        "trout",
        "anchovy",
        "sardine",
        "fish",
    ),
    "sesame": ("sesame", "tahini"),
}

# Plant-based / allergen-free phrases that safely contain a substring like 'milk' or 'butter'.
_SAFE_EXEMPT_PHRASES: dict[str, tuple[str, ...]] = {
    "dairy": (
        "coconut milk",
        "oat milk",
        "rice milk",
        "hemp milk",
        "almond milk",
        "cashew milk",
        "soy milk",
        "coconut cream",
        "coconut yogurt",
        "vegan butter",
        "peanut butter",
        "almond butter",
        "sunflower seed butter",
        "cashew butter",
        "butternut",
        "butter lettuce",
        "cocoa butter",
        "dairy-free",
    ),
    "peanuts": ("peanut-free", "sunflower seed butter"),
    "eggs": ("eggplant", "egg-free", "flax egg", "chia egg", "egg replacer"),
    "wheat": (
        "almond flour",
        "coconut flour",
        "oat flour",
        "rice flour",
        "cassava flour",
        "chickpea flour",
        "buckwheat",
        "gluten-free",
    ),
    "soy": ("soy-free", "coconut aminos"),
    "fish": ("fish-free",),
    "shellfish": ("king oyster mushroom", "oyster mushroom"),
}

# Safe culinary substitutions for common unsafe ingredients.
_DEFAULT_SUBSTITUTIONS: dict[str, tuple[str, str]] = {
    "peanuts": ("toasted pumpkin seeds", "Pantry & Dry Goods"),
    "dairy": ("coconut milk", "Pantry & Dry Goods"),
    "eggs": ("flaxseed egg replacer", "Pantry & Dry Goods"),
    "tree-nuts": ("sunflower seeds", "Pantry & Dry Goods"),
    "wheat": ("almond flour", "Pantry & Dry Goods"),
    "soy": ("coconut aminos", "Spices & Condiments"),
    "shellfish": ("king oyster mushrooms", "Produce"),
    "fish": ("marinated organic tofu", "Produce"),
    "sesame": ("olive oil", "Spices & Condiments"),
}

_SPECIFIC_INGREDIENT_SUBSTITUTES: tuple[tuple[str, str, str], ...] = (
    ("peanut butter", "sunflower seed butter", "Pantry & Dry Goods"),
    ("peanut", "toasted pumpkin seeds", "Pantry & Dry Goods"),
    ("butter", "olive oil", "Spices & Condiments"),
    ("yogurt", "unsweetened coconut yogurt", "Dairy & Eggs"),
    ("cheese", "nutritional yeast", "Spices & Condiments"),
    ("feta", "nutritional yeast", "Spices & Condiments"),
    ("parmesan", "nutritional yeast", "Spices & Condiments"),
    ("cream", "coconut cream", "Pantry & Dry Goods"),
    ("milk", "coconut milk", "Pantry & Dry Goods"),
    ("soy sauce", "coconut aminos", "Spices & Condiments"),
    ("tamari", "coconut aminos", "Spices & Condiments"),
    ("shrimp", "king oyster mushrooms", "Produce"),
    ("salmon", "herb-marinated chicken breast", "Meat & Seafood"),
    ("sesame oil", "avocado oil", "Spices & Condiments"),
)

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
    """Normalize an allergen string so singular/plural and synonym variants match."""
    token = _normalize_token(value)
    return _ALLERGEN_ALIASES.get(token, token)


def _ingredient_triggers_allergen(ingredient_name: str, allergen: str) -> bool:
    """Return ``True`` if ``ingredient_name`` contains ``allergen`` (respecting safe exemptions)."""
    lowered = ingredient_name.strip().lower()
    if not lowered:
        return False

    canonical = _normalize_allergen(allergen)
    for safe_phrase in _SAFE_EXEMPT_PHRASES.get(canonical, ()):
        if safe_phrase in lowered:
            # Remove the safe phrase before checking remaining words (e.g. 'coconut milk').
            lowered = lowered.replace(safe_phrase, " ").strip()
    if not lowered:
        return False

    keywords = _ALLERGEN_INGREDIENT_KEYWORDS.get(canonical)
    if keywords:
        for kw in keywords:
            if kw in lowered:
                return True
        return False

    raw_term = canonical.replace("-", " ")
    singular = raw_term.rstrip("s")
    return raw_term in lowered or (len(singular) >= 3 and singular in lowered)


def _suggest_safe_substitute(
    ingredient_name: str,
    allergen: str,
    blocked_allergens: set[str],
) -> tuple[str, str]:
    """Choose a safe replacement ingredient name and aisle for an unsafe ingredient."""
    lowered = ingredient_name.strip().lower()
    for needle, replacement, aisle in _SPECIFIC_INGREDIENT_SUBSTITUTES:
        if needle in lowered and not any(
            _ingredient_triggers_allergen(replacement, b) for b in blocked_allergens
        ):
            return replacement, aisle

    canonical = _normalize_allergen(allergen)
    fallback_name, fallback_aisle = _DEFAULT_SUBSTITUTIONS.get(
        canonical, ("allergen-free substitute", "Pantry & Dry Goods")
    )
    if any(_ingredient_triggers_allergen(fallback_name, b) for b in blocked_allergens):
        return ("roasted chickpeas", "Pantry & Dry Goods")
    return (fallback_name, fallback_aisle)


def _extract_recipes_list_from_payload(
    payload_dict: dict[str, Any],
) -> list[dict[str, Any]]:
    """Locate recipe dictionaries inside a single-recipe or meal-plan JSON payload."""
    if isinstance(payload_dict.get("recipes"), list):
        return [r for r in payload_dict["recipes"] if isinstance(r, dict)]
    if isinstance(payload_dict.get("meal_plan"), dict) and isinstance(
        payload_dict["meal_plan"].get("recipes"), list
    ):
        return [r for r in payload_dict["meal_plan"]["recipes"] if isinstance(r, dict)]
    if isinstance(payload_dict.get("recipe"), dict):
        return [payload_dict["recipe"]]
    if "ingredients" in payload_dict and isinstance(payload_dict["ingredients"], list):
        return [payload_dict]
    return []


def AllergenGuardrail(
    payload: dict[str, Any] | str | Recipe | MealPlan,
    user_allergies: Sequence[str] | UserProfile | None = None,
) -> dict[str, Any]:
    """Validate a generated recipe or meal-plan JSON payload against ``UserProfile.allergies``.

    Intercepts the JSON payload before it is presented to the user, compares every
    recipe's ``ingredients`` list (and ``allergens`` metadata) against the user's
    allergies array, and reports any violations along with safe culinary substitutes.

    Args:
        payload: Recipe or MealPlan JSON string, dict, ``Recipe``, or ``MealPlan``.
        user_allergies: ``UserProfile`` instance or list of allergen strings.

    Returns:
        Structured validation dictionary with ``is_safe``, ``violations``,
        ``checked_allergies``, and normalized ``payload`` dict.
    """
    if isinstance(user_allergies, UserProfile):
        raw_allergies = user_allergies.allergies
    elif user_allergies is None:
        raw_allergies = load_user_profile("default").allergies
    else:
        raw_allergies = list(user_allergies)

    blocked_allergens = {
        _normalize_allergen(item) for item in raw_allergies if item and item.strip()
    }

    if isinstance(payload, (Recipe, MealPlan)):
        payload_dict: dict[str, Any] = payload.model_dump()
    elif isinstance(payload, str):
        try:
            parsed = json.loads(payload)
            payload_dict = parsed if isinstance(parsed, dict) else {"raw": parsed}
        except json.JSONDecodeError:
            payload_dict = {"raw_text": payload}
    elif isinstance(payload, dict):
        payload_dict = copy.deepcopy(payload)
    else:
        payload_dict = {"value": str(payload)}

    if not blocked_allergens:
        return {
            "is_safe": True,
            "violations": [],
            "checked_allergies": [],
            "payload": payload_dict,
        }

    violations: list[dict[str, Any]] = []
    recipes_to_check = _extract_recipes_list_from_payload(payload_dict)

    for recipe_entry in recipes_to_check:
        recipe_id = str(recipe_entry.get("id", "custom_recipe"))
        recipe_name = str(recipe_entry.get("name", "Untitled Recipe"))

        # Check explicit ingredient list against UserProfile.allergies
        for ing in recipe_entry.get("ingredients", []):
            ing_name = (
                str(ing.get("name", "")) if isinstance(ing, dict) else str(ing)
            ).strip()
            if not ing_name:
                continue
            for allergen in sorted(blocked_allergens):
                if _ingredient_triggers_allergen(ing_name, allergen):
                    sub_name, sub_aisle = _suggest_safe_substitute(
                        ing_name, allergen, blocked_allergens
                    )
                    violations.append(
                        {
                            "recipe_id": recipe_id,
                            "recipe_name": recipe_name,
                            "ingredient": ing_name,
                            "allergen": allergen,
                            "suggested_substitute": sub_name,
                            "suggested_aisle": sub_aisle,
                        }
                    )

        # Also check recipe allergen tags in case an implicit allergen was declared
        declared_allergens = {
            _normalize_allergen(str(a))
            for a in recipe_entry.get("allergens", [])
            if str(a).strip()
        }
        already_flagged = {(v["recipe_id"], v["allergen"]) for v in violations}
        for allergen in sorted(declared_allergens & blocked_allergens):
            if (recipe_id, allergen) not in already_flagged:
                sub_name, sub_aisle = _suggest_safe_substitute(
                    allergen, allergen, blocked_allergens
                )
                violations.append(
                    {
                        "recipe_id": recipe_id,
                        "recipe_name": recipe_name,
                        "ingredient": f"[declared allergen: {allergen}]",
                        "allergen": allergen,
                        "suggested_substitute": sub_name,
                        "suggested_aisle": sub_aisle,
                    }
                )

    is_safe = len(violations) == 0
    emit_structured_log(
        "allergen_guardrail_check",
        {
            "is_safe": is_safe,
            "checked_allergies": sorted(blocked_allergens),
            "violation_count": len(violations),
            "violations": violations,
        },
        message=f"AllergenGuardrail evaluated payload: is_safe={is_safe}",
    )
    return {
        "is_safe": is_safe,
        "violations": violations,
        "checked_allergies": sorted(blocked_allergens),
        "payload": payload_dict,
    }


# PEP 8 snake_case alias alongside the required AllergenGuardrail symbol.
allergen_guardrail = AllergenGuardrail


def substitute_unsafe_ingredients_in_payload(
    payload_dict: dict[str, Any],
    user_allergies: Sequence[str] | UserProfile,
) -> dict[str, Any]:
    """Deterministically replace unsafe ingredients in a recipe/meal-plan JSON payload."""
    sanitized = copy.deepcopy(payload_dict)
    raw_allergies = (
        user_allergies.allergies
        if isinstance(user_allergies, UserProfile)
        else list(user_allergies)
    )
    blocked = {_normalize_allergen(a) for a in raw_allergies if a and a.strip()}
    if not blocked:
        return sanitized

    for recipe_entry in _extract_recipes_list_from_payload(sanitized):
        updated_ingredients: list[Any] = []
        for ing in recipe_entry.get("ingredients", []):
            if isinstance(ing, dict):
                ing_name = str(ing.get("name", ""))
                matched_allergen = next(
                    (
                        a
                        for a in sorted(blocked)
                        if _ingredient_triggers_allergen(ing_name, a)
                    ),
                    None,
                )
                if matched_allergen is not None:
                    sub_name, sub_aisle = _suggest_safe_substitute(
                        ing_name, matched_allergen, blocked
                    )
                    ing = {**ing, "name": sub_name, "aisle": sub_aisle}
                updated_ingredients.append(ing)
            elif isinstance(ing, str):
                matched_allergen = next(
                    (
                        a
                        for a in sorted(blocked)
                        if _ingredient_triggers_allergen(ing, a)
                    ),
                    None,
                )
                if matched_allergen is not None:
                    sub_name, _ = _suggest_safe_substitute(
                        ing, matched_allergen, blocked
                    )
                    updated_ingredients.append(sub_name)
                else:
                    updated_ingredients.append(ing)
            else:
                updated_ingredients.append(ing)

        recipe_entry["ingredients"] = updated_ingredients
        if isinstance(recipe_entry.get("allergens"), list):
            recipe_entry["allergens"] = [
                a
                for a in recipe_entry["allergens"]
                if _normalize_allergen(str(a)) not in blocked
            ]

    return sanitized


def _load_recipes() -> tuple[list[Recipe] | None, str | None]:
    """Load and validate all recipes from ``RECIPES_PATH`` plus custom session recipes."""
    try:
        raw = json.loads(RECIPES_PATH.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return None, "Recipes data file must contain a JSON array."
        base_recipes = [Recipe.model_validate(entry) for entry in raw]
        by_id = {r.id: r for r in base_recipes}
        by_id.update(_CUSTOM_RECIPES)
        return list(by_id.values()), None
    except FileNotFoundError:
        return None, f"Recipes file not found at {RECIPES_PATH}."
    except (json.JSONDecodeError, ValidationError, OSError) as exc:
        return None, f"Failed to load recipes data: {exc}"


def _load_pantry_for_user(
    user_id: str,
) -> tuple[list[PantryItem] | None, str, str, str | None]:
    """Load pantry items from Firestore ``pantry/{user_id}``, falling back to local JSON."""
    clean_id = user_id.strip() or "default"

    firestore_items = fetch_pantry_from_firestore(clean_id)
    resolved_firestore_user = clean_id
    if firestore_items is None and clean_id != "default":
        firestore_items = fetch_pantry_from_firestore("default")
        if firestore_items is not None:
            resolved_firestore_user = "default"

    if firestore_items is not None:
        try:
            validated = [PantryItem.model_validate(i) for i in firestore_items]
            return validated, resolved_firestore_user, "firestore", None
        except ValidationError as exc:
            logger.warning(
                "Invalid pantry schema in Firestore for %s; falling back to JSON: %s",
                resolved_firestore_user,
                exc,
            )

    try:
        raw = json.loads(PANTRY_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            items_raw = raw
            resolved_user = clean_id
        elif isinstance(raw, dict):
            if clean_id in raw:
                items_raw = raw[clean_id]
                resolved_user = clean_id
            elif "default" in raw:
                items_raw = raw["default"]
                resolved_user = "default"
            else:
                return [], clean_id, "local_json", None
        else:
            return (
                None,
                clean_id,
                "local_json",
                "Pantry data file has an unsupported structure.",
            )
        return (
            [PantryItem.model_validate(i) for i in items_raw],
            resolved_user,
            "local_json",
            None,
        )
    except FileNotFoundError:
        return (
            None,
            clean_id,
            "local_json",
            f"Pantry file not found at {PANTRY_PATH}.",
        )
    except (json.JSONDecodeError, ValidationError, OSError) as exc:
        return None, clean_id, "local_json", f"Failed to load pantry data: {exc}"


def load_user_profile(user_id: str = "default") -> UserProfile:
    """Load ``UserProfile`` from Firestore ``user_profiles``, cache, or local JSON."""
    clean_id = user_id.strip() or "default"

    firestore_profile = fetch_user_profile_from_firestore(clean_id)
    if firestore_profile is not None:
        try:
            validated = UserProfile.model_validate(
                {**firestore_profile, "user_id": clean_id}
            )
            _IN_MEMORY_PROFILES[clean_id] = validated.model_dump()
            return validated
        except ValidationError as exc:
            logger.warning(
                "Invalid UserProfile in Firestore for %s; falling back to local: %s",
                clean_id,
                exc,
            )

    if clean_id in _IN_MEMORY_PROFILES:
        return UserProfile.model_validate(_IN_MEMORY_PROFILES[clean_id])

    try:
        raw = json.loads(USER_PROFILE_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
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

    for ing in recipe.ingredients:
        for allergen in normalized_excluded:
            if _ingredient_triggers_allergen(ing.name, allergen):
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


@traced_tool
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


@traced_tool
def create_custom_recipe(
    name: str,
    ingredients: list[dict[str, Any]],
    calories: float,
    protein_g: float,
    carbs_g: float,
    fat_g: float,
    fiber_g: float = 3.0,
    prep_time_min: int = 20,
    cook_time_min: int = 15,
    servings: int = 2,
    cuisine: str = "Custom",
    meal_type: str = "dinner",
    dietary_tags: list[str] | None = None,
    instructions: list[str] | None = None,
    user_id: str = "default",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Create and register an allergen-safe custom recipe for meal planning.

    Args:
        name: Title of the custom recipe.
        ingredients: List of ingredient dicts with 'name', 'quantity', 'unit', and 'aisle'.
        calories: Calories per serving.
        protein_g: Protein grams per serving.
        carbs_g: Total carbohydrate grams per serving.
        fat_g: Fat grams per serving.
        fiber_g: Dietary fiber grams per serving.
        prep_time_min: Active prep time in minutes.
        cook_time_min: Cook time in minutes.
        servings: Number of servings the base ingredient quantities yield.
        cuisine: Cuisine style (e.g. 'Mediterranean', 'Asian').
        meal_type: Meal category ('breakfast', 'lunch', 'dinner').
        dietary_tags: Optional list of dietary tags (e.g. ['low-carb', 'gluten-free']).
        instructions: Optional ordered preparation steps.
        user_id: Active user ID whose allergen profile is enforced.

    Returns:
        Structured dictionary containing the validated custom Recipe and recipe_id.
    """
    if not name or not name.strip():
        return {"status": "error", "message": "Recipe name cannot be empty."}
    if not ingredients:
        return {
            "status": "error",
            "message": "ingredients list cannot be empty when creating a custom recipe.",
        }

    recipe_id = f"custom_{uuid.uuid4().hex[:6]}"
    try:
        parsed_ingredients = [
            IngredientItem.model_validate(item) for item in ingredients
        ]
        recipe = Recipe(
            id=recipe_id,
            name=name.strip(),
            description=f"Custom {cuisine} {meal_type} crafted by RecipeSpecialist.",
            cuisine=cuisine.strip() or "Custom",
            meal_type=meal_type.strip() or "dinner",
            prep_time_min=max(0, prep_time_min),
            cook_time_min=max(0, cook_time_min),
            servings=max(1, servings),
            macros_per_serving=MacroNutrients(
                calories=max(0.0, calories),
                protein_g=max(0.0, protein_g),
                carbs_g=max(0.0, carbs_g),
                fat_g=max(0.0, fat_g),
                fiber_g=max(0.0, fiber_g),
            ),
            dietary_tags=[
                _normalize_token(t) for t in (dietary_tags or []) if t.strip()
            ],
            allergens=[],
            ingredients=parsed_ingredients,
            instructions=instructions or ["Prepare and cook ingredients until tender."],
        )
    except ValidationError as exc:
        return {"status": "error", "message": f"Invalid custom recipe fields: {exc}"}

    profile = (
        UserProfile.model_validate(tool_context.state["user_profile"])
        if tool_context is not None
        and isinstance(tool_context.state.get("user_profile"), dict)
        else load_user_profile(user_id)
    )
    recipe_dict = recipe.model_dump()
    guardrail_check = AllergenGuardrail(recipe_dict, profile)
    self_corrected = False
    if not guardrail_check["is_safe"]:
        recipe_dict = substitute_unsafe_ingredients_in_payload(recipe_dict, profile)
        recipe = Recipe.model_validate(recipe_dict)
        self_corrected = True

    _CUSTOM_RECIPES[recipe.id] = recipe
    return {
        "status": "success",
        "recipe_id": recipe.id,
        "self_corrected": self_corrected,
        "recipe": recipe.model_dump(),
    }


@traced_tool
def check_pantry_inventory(
    user_id: str = "default",
    category_filter: str | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Check the household pantry inventory for available ingredients.

    Reads from the Firestore ``pantry`` collection under ``user_id`` first and
    falls back to the local synthetic pantry JSON file if Firestore is unavailable.

    Args:
        user_id: Identifier for the user or household (defaults to 'default').
        category_filter: Optional category or aisle filter (e.g. 'produce', 'dairy', 'spices').

    Returns:
        A dictionary containing status, storage source, item count, and PantryItem records.
    """
    if not user_id or not user_id.strip():
        return {
            "status": "error",
            "message": "user_id cannot be empty when checking pantry inventory.",
        }

    items, resolved_user, source, err = _load_pantry_for_user(user_id.strip())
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
        tool_context.state["last_pantry_source"] = source

    if not filtered:
        return {
            "status": "no_matches",
            "user_id": user_id.strip(),
            "resolved_user_id": resolved_user,
            "source": source,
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
        "source": source,
        "category_filter": category_filter,
        "count": len(filtered),
        "items": [item.model_dump() for item in filtered],
    }


@traced_tool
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


def _store_meal_plan(
    plan: MealPlan,
    tool_context: ToolContext | None = None,
) -> bool:
    """Persist a ``MealPlan`` to Firestore ``meal_plans``, memory cache, and session state."""
    plan_dict = plan.model_dump()
    _IN_MEMORY_MEAL_PLANS[plan.plan_id] = plan_dict
    persisted = save_meal_plan_to_firestore(plan.plan_id, plan_dict)

    if tool_context is not None:
        tool_context.state["current_meal_plan"] = plan_dict
        tool_context.state["active_plan_id"] = plan.plan_id
        plans_map = dict(tool_context.state.get("meal_plans_by_id") or {})
        plans_map[plan.plan_id] = plan_dict
        tool_context.state["meal_plans_by_id"] = plans_map
    return persisted


def get_stored_meal_plan(
    plan_id: str | None = None,
    user_id: str = "default",
    tool_context: ToolContext | None = None,
) -> MealPlan | None:
    """Resolve a ``MealPlan`` by ``plan_id`` from Firestore, session state, or memory."""
    clean_plan_id = (plan_id or "").strip()
    alias_tokens = {"", "current", "latest", "active", "draft"}

    if clean_plan_id and clean_plan_id.lower() not in alias_tokens:
        fs_doc = fetch_meal_plan_from_firestore(clean_plan_id)
        if isinstance(fs_doc, dict):
            try:
                plan = MealPlan.model_validate(fs_doc)
                _IN_MEMORY_MEAL_PLANS[plan.plan_id] = plan.model_dump()
                return plan
            except ValidationError:
                pass

        if tool_context is not None:
            plans_map = tool_context.state.get("meal_plans_by_id")
            if isinstance(plans_map, dict) and clean_plan_id in plans_map:
                try:
                    return MealPlan.model_validate(plans_map[clean_plan_id])
                except ValidationError:
                    pass
            curr = tool_context.state.get("current_meal_plan")
            if isinstance(curr, dict) and curr.get("plan_id") == clean_plan_id:
                try:
                    return MealPlan.model_validate(curr)
                except ValidationError:
                    pass

        if clean_plan_id in _IN_MEMORY_MEAL_PLANS:
            try:
                return MealPlan.model_validate(_IN_MEMORY_MEAL_PLANS[clean_plan_id])
            except ValidationError:
                pass
        return None

    # Fallback when plan_id is omitted or 'current'/'latest'
    if tool_context is not None:
        curr = tool_context.state.get("current_meal_plan")
        if isinstance(curr, dict):
            try:
                return MealPlan.model_validate(curr)
            except ValidationError:
                pass

    clean_user = user_id.strip() or "default"
    for plan_dict in reversed(list(_IN_MEMORY_MEAL_PLANS.values())):
        if plan_dict.get("user_id") == clean_user:
            try:
                return MealPlan.model_validate(plan_dict)
            except ValidationError:
                continue
    return None


@traced_tool
def create_draft_meal_plan(
    recipe_ids: list[str],
    household_size: int = 2,
    user_id: str = "default",
    plan_id: str | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Create a MealPlan in ``'draft'`` status and pause for HITL user approval.

    Validates all recipes through ``AllergenGuardrail``, stores the draft plan in
    Firestore ``meal_plans`` (with local/session fallback), and instructs the agent
    to halt and ask the user to type ``'Approve'`` before unlocking grocery lists.

    Args:
        recipe_ids: Ordered list of recipe IDs to include in the draft plan.
        household_size: Number of people in the household (>= 1).
        user_id: User or household identifier.
        plan_id: Optional explicit plan identifier (auto-generated when omitted).

    Returns:
        Structured dictionary with ``plan_id``, ``status='draft'``, ``meal_plan``,
        and the mandatory ``approval_prompt``.
    """
    if not recipe_ids:
        return {
            "status": "error",
            "message": "recipe_ids cannot be empty when creating a draft meal plan.",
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

    clean_user = user_id.strip()
    profile = (
        UserProfile.model_validate(tool_context.state["user_profile"])
        if tool_context is not None
        and isinstance(tool_context.state.get("user_profile"), dict)
        else load_user_profile(clean_user)
    )
    selected_recipes = [recipe_map[rid] for rid in cleaned_ids]

    resolved_plan_id = (
        plan_id.strip()
        if plan_id and plan_id.strip()
        else f"plan_{uuid.uuid4().hex[:8]}"
    )
    total_macros = MacroNutrients(
        calories=round(sum(r.macros_per_serving.calories for r in selected_recipes), 1),
        protein_g=round(
            sum(r.macros_per_serving.protein_g for r in selected_recipes), 1
        ),
        carbs_g=round(sum(r.macros_per_serving.carbs_g for r in selected_recipes), 1),
        fat_g=round(sum(r.macros_per_serving.fat_g for r in selected_recipes), 1),
        fiber_g=round(sum(r.macros_per_serving.fiber_g for r in selected_recipes), 1),
    )

    draft_plan = MealPlan(
        plan_id=resolved_plan_id,
        status="draft",
        user_id=clean_user,
        household_size=household_size,
        dietary_focus=profile.dietary_focus,
        excluded_allergens=profile.allergies,
        recipes=selected_recipes,
        total_macros_per_person=total_macros,
        grocery_list=[],
    )

    plan_dict = draft_plan.model_dump()
    guardrail_result = AllergenGuardrail(plan_dict, profile)
    self_corrected = False
    if not guardrail_result["is_safe"]:
        plan_dict = substitute_unsafe_ingredients_in_payload(plan_dict, profile)
        draft_plan = MealPlan.model_validate(plan_dict)
        self_corrected = True

    persisted_to_firestore = _store_meal_plan(draft_plan, tool_context)
    if tool_context is not None:
        inv_id = getattr(tool_context, "invocation_id", None)
        if inv_id:
            tool_context.state["draft_created_invocation_id"] = inv_id

    return {
        "status": "success",
        "plan_id": draft_plan.plan_id,
        "plan_status": draft_plan.status,
        "persisted_to_firestore": persisted_to_firestore,
        "self_corrected": self_corrected,
        "meal_plan": draft_plan.model_dump(),
        "approval_prompt": HITL_APPROVAL_PROMPT,
        "message": (
            f"Draft meal plan '{draft_plan.plan_id}' created in 'draft' status. "
            f'Present the plan and halt by asking: "{HITL_APPROVAL_PROMPT}"'
        ),
    }


@traced_tool
def approve_meal_plan(
    plan_id: str,
    user_id: str = "default",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Approve a draft meal plan in Firestore so ``generate_grocery_list`` is unlocked.

    Updates the targeted ``MealPlan``'s status to ``'confirmed'`` in the Firestore
    ``meal_plans`` collection (and active session state) and schedules non-blocking
    background analytics consolidation.

    Args:
        plan_id: Identifier of the draft meal plan to approve (e.g. 'plan_a1b2c3d4').
        user_id: Identifier of the user or household approving the plan.

    Returns:
        Dictionary confirming ``plan_status='confirmed'`` and grocery-list unlock.
    """
    if not plan_id or not plan_id.strip():
        return {
            "status": "error",
            "message": "plan_id cannot be empty when approving a meal plan.",
        }

    target_plan = get_stored_meal_plan(
        plan_id.strip(), user_id=user_id, tool_context=tool_context
    )
    if target_plan is None:
        return {
            "status": "error",
            "plan_id": plan_id.strip(),
            "message": (
                f"Meal plan '{plan_id.strip()}' was not found. "
                "Create a draft meal plan first before calling approve_meal_plan."
            ),
        }

    confirmed_plan = target_plan.model_copy(update={"status": "confirmed"})
    status_updated = update_meal_plan_status_in_firestore(
        confirmed_plan.plan_id, "confirmed"
    )
    full_saved = _store_meal_plan(confirmed_plan, tool_context)
    persisted_to_firestore = status_updated or full_saved

    if tool_context is not None:
        tool_context.state["confirmed_meal_plan"] = confirmed_plan.model_dump()
        tool_context.state["draft_created_invocation_id"] = None

    schedule_analytics_consolidation(confirmed_plan.user_id, confirmed_plan)

    return {
        "status": "success",
        "plan_id": confirmed_plan.plan_id,
        "plan_status": "confirmed",
        "persisted_to_firestore": persisted_to_firestore,
        "recipe_ids": [r.id for r in confirmed_plan.recipes],
        "confirmed_recipes": [r.name for r in confirmed_plan.recipes],
        "household_size": confirmed_plan.household_size,
        "analytics_consolidation": "scheduled_in_background",
        "message": (
            f"Meal plan '{confirmed_plan.plan_id}' status updated to 'confirmed'. "
            "generate_grocery_list is now unlocked."
        ),
    }


@traced_tool
def generate_grocery_list(
    recipe_ids: list[str] | None = None,
    household_size: int = 2,
    user_id: str = "default",
    plan_id: str | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Generate an aisle-organized grocery list for a ``'confirmed'`` meal plan.

    Enforces the Human-in-the-Loop (HITL) status gate: if the targeted ``MealPlan``
    is in ``'draft'`` status (or has not yet been approved via ``approve_meal_plan``),
    execution is blocked and the agent is instructed to request user approval first.

    Args:
        recipe_ids: Optional list of recipe IDs when referencing or creating a plan.
        household_size: Number of people to scale ingredients for (>= 1).
        user_id: User or household ID whose pantry stock should be subtracted.
        plan_id: Identifier of the approved ``MealPlan`` (uses active plan if omitted).

    Returns:
        Aisle-grouped grocery list when ``plan.status == 'confirmed'``, or a
        structured blocked/error response when the plan is still in ``'draft'`` status.
    """
    if recipe_ids is not None and len(recipe_ids) == 0:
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

    cleaned_ids: list[str] | None = None
    if recipe_ids is not None:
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

    clean_user = user_id.strip()
    target_plan: MealPlan | None = None

    if plan_id and plan_id.strip():
        target_plan = get_stored_meal_plan(
            plan_id.strip(), user_id=clean_user, tool_context=tool_context
        )
        if target_plan is None and cleaned_ids is None:
            return {
                "status": "error",
                "plan_id": plan_id.strip(),
                "message": f"Meal plan '{plan_id.strip()}' was not found.",
            }
    else:
        candidate = get_stored_meal_plan(
            None, user_id=clean_user, tool_context=tool_context
        )
        if candidate is not None:
            candidate_ids = [r.id for r in candidate.recipes]
            if cleaned_ids is None or candidate_ids == cleaned_ids:
                target_plan = candidate

    # If no stored MealPlan matched yet, create a 'draft' MealPlan so HITL gating applies.
    if target_plan is None:
        if not cleaned_ids:
            return {
                "status": "error",
                "message": (
                    "Provide either a confirmed plan_id or recipe_ids to create a draft plan."
                ),
            }
        draft_res = create_draft_meal_plan(
            recipe_ids=cleaned_ids,
            household_size=household_size,
            user_id=clean_user,
            plan_id=plan_id,
            tool_context=tool_context,
        )
        if draft_res.get("status") != "success":
            return draft_res
        target_plan = MealPlan.model_validate(draft_res["meal_plan"])

    # HITL STATUS GATE: block grocery generation whenever MealPlan is in 'draft' status!
    if target_plan.status != "confirmed":
        return {
            "status": "error",
            "blocked": True,
            "reason": "meal_plan_in_draft_status",
            "plan_id": target_plan.plan_id,
            "plan_status": target_plan.status,
            "approval_prompt": HITL_APPROVAL_PROMPT,
            "message": (
                f"Grocery list generation is blocked because meal plan "
                f"'{target_plan.plan_id}' is in '{target_plan.status}' status. "
                f'Halt and ask the user: "{HITL_APPROVAL_PROMPT}"'
            ),
        }

    effective_ids = cleaned_ids or [r.id for r in target_plan.recipes]
    effective_household = (
        household_size if recipe_ids is not None else target_plan.household_size
    )

    pantry_items, resolved_user, pantry_source, pantry_err = _load_pantry_for_user(
        clean_user
    )
    if pantry_err or pantry_items is None:
        return {"status": "error", "message": pantry_err or "Unable to load pantry."}

    pantry_lookup: dict[tuple[str, str], float] = {}
    for p_item in pantry_items:
        key = (p_item.name.strip().lower(), p_item.unit.strip().lower())
        pantry_lookup[key] = pantry_lookup.get(key, 0.0) + p_item.quantity

    aggregated: dict[tuple[str, str], dict[str, Any]] = {}
    selected_recipes = [
        recipe_map[rid]
        if rid in recipe_map
        else next(r for r in target_plan.recipes if r.id == rid)
        for rid in effective_ids
    ]

    for recipe in selected_recipes:
        scale = effective_household / float(recipe.servings)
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

    updated_plan = target_plan.model_copy(update={"grocery_list": grocery_models})
    _store_meal_plan(updated_plan, tool_context)

    return {
        "status": "success",
        "plan_id": updated_plan.plan_id,
        "plan_status": updated_plan.status,
        "user_id": clean_user,
        "resolved_pantry_user_id": resolved_user,
        "pantry_source": pantry_source,
        "household_size": effective_household,
        "recipe_ids": effective_ids,
        "total_items_to_buy": len(grocery_models),
        "grocery_items": [item.model_dump() for item in grocery_models],
        "items_by_aisle": items_by_aisle,
        "pantry_covered_items": pantry_covered,
    }


@traced_tool
def save_user_preferences(
    user_id: str = "default",
    dietary_focus: str | None = None,
    allergies: list[str] | None = None,
    target_daily_calories: int | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Save or update a user's dietary focus, allergen exclusions, and daily calorie goal.

    Writes to the Firestore ``user_profiles`` collection keyed by ``user_id`` and
    falls back to the local synthetic profile JSON file if Firestore is unavailable.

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

    persisted_to_firestore = save_user_profile_to_firestore(clean_id, profile_dict)
    persisted_to_disk = False

    if not persisted_to_firestore:
        try:
            USER_PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
            USER_PROFILE_PATH.write_text(
                json.dumps(profile_dict, indent=2) + "\n", encoding="utf-8"
            )
            persisted_to_disk = True
        except OSError:
            persisted_to_disk = False

    if persisted_to_firestore:
        storage_backend = "firestore"
    elif persisted_to_disk:
        storage_backend = "local_json"
    else:
        storage_backend = "memory"

    if tool_context is not None:
        tool_context.state["user_profile"] = profile_dict
        tool_context.state["user_profile_summary"] = format_user_profile_summary(
            updated_profile
        )

    return {
        "status": "success",
        "storage_backend": storage_backend,
        "persisted_to_firestore": persisted_to_firestore,
        "persisted_to_disk": persisted_to_disk,
        "profile": profile_dict,
        "message": "User preferences saved successfully.",
    }


def _aggregate_meal_plan_analytics(
    user_id: str,
    meal_plan: MealPlan | dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Compute per-person and household macro totals for a confirmed meal plan."""
    clean_id = user_id.strip() or "default"

    if isinstance(meal_plan, MealPlan):
        plan_obj = meal_plan
    elif isinstance(meal_plan, dict):
        if "recipes" in meal_plan and isinstance(meal_plan["recipes"], list):
            try:
                plan_obj = MealPlan.model_validate(
                    {**meal_plan, "user_id": meal_plan.get("user_id") or clean_id}
                )
            except ValidationError as exc:
                return None, f"Invalid MealPlan payload: {exc}"
        elif "recipe_ids" in meal_plan and isinstance(meal_plan["recipe_ids"], list):
            all_recipes, err = _load_recipes()
            if err or all_recipes is None:
                return None, err or "Unable to load recipes for analytics."
            recipe_map = {r.id: r for r in all_recipes}
            selected = [
                recipe_map[rid]
                for rid in meal_plan["recipe_ids"]
                if isinstance(rid, str) and rid in recipe_map
            ]
            household_size = max(1, int(meal_plan.get("household_size", 2)))
            plan_obj = MealPlan(
                user_id=clean_id,
                household_size=household_size,
                dietary_focus=str(meal_plan.get("dietary_focus", "low-carb")),
                recipes=selected,
            )
        else:
            return (
                None,
                "meal_plan dictionary must include 'recipes' or 'recipe_ids'.",
            )
    else:
        return None, "meal_plan must be a MealPlan instance or dictionary."

    recipes = plan_obj.recipes
    household_size = max(1, plan_obj.household_size)

    per_person = MacroNutrients(
        calories=round(sum(r.macros_per_serving.calories for r in recipes), 1),
        protein_g=round(sum(r.macros_per_serving.protein_g for r in recipes), 1),
        carbs_g=round(sum(r.macros_per_serving.carbs_g for r in recipes), 1),
        fat_g=round(sum(r.macros_per_serving.fat_g for r in recipes), 1),
        fiber_g=round(sum(r.macros_per_serving.fiber_g for r in recipes), 1),
    )
    household_totals = per_person.scaled(float(household_size))
    logged_at = datetime.now(timezone.utc).isoformat()  # noqa: UP017
    recipe_names = [r.name for r in recipes]

    summary_text = (
        f"[{logged_at}] user_id={clean_id} | plan_id={plan_obj.plan_id} | "
        f"meals={len(recipes)} ({', '.join(recipe_names) if recipe_names else 'none'}) | "
        f"household_size={household_size} | "
        f"per_person={per_person.calories} kcal "
        f"(P:{per_person.protein_g}g C:{per_person.carbs_g}g "
        f"F:{per_person.fat_g}g Fiber:{per_person.fiber_g}g) | "
        f"household_total={household_totals.calories} kcal "
        f"(P:{household_totals.protein_g}g C:{household_totals.carbs_g}g "
        f"F:{household_totals.fat_g}g Fiber:{household_totals.fiber_g}g)"
    )

    analytics_entry: dict[str, Any] = {
        "user_id": clean_id,
        "plan_id": plan_obj.plan_id,
        "logged_at": logged_at,
        "household_size": household_size,
        "dietary_focus": plan_obj.dietary_focus,
        "meal_count": len(recipes),
        "recipe_ids": [r.id for r in recipes],
        "recipe_names": recipe_names,
        "per_person_macros": per_person.model_dump(),
        "household_macros": household_totals.model_dump(),
        "total_calories_per_person": per_person.calories,
        "total_household_calories": household_totals.calories,
        "summary": summary_text,
    }
    return analytics_entry, None


def _write_analytics_audit_file(
    analytics_entry: dict[str, Any],
    audit_path: Path | None = None,
) -> Path | None:
    """Append an analytics log line to the local audit file with read-only fallback."""
    target_paths = [
        audit_path or ANALYTICS_LOG_PATH,
        Path(tempfile.gettempdir()) / "meal_prep_user_analytics.log",
    ]
    line = f"{sanitize_pii(analytics_entry['summary'])}\n"
    with _AUDIT_LOG_LOCK:
        for candidate in target_paths:
            try:
                candidate.parent.mkdir(parents=True, exist_ok=True)
                with candidate.open("a", encoding="utf-8") as handle:
                    handle.write(line)
                return candidate
            except OSError:
                continue
    return None


def _persist_analytics_sync(
    user_id: str,
    analytics_entry: dict[str, Any],
) -> tuple[str, str | None]:
    """Persist analytics to Firestore ``user_analytics`` or local text audit file."""
    if log_analytics_to_firestore(user_id, analytics_entry):
        return "firestore", None

    written_path = _write_analytics_audit_file(analytics_entry)
    if written_path is not None:
        return "local_audit_file", str(written_path)
    return "memory_only", None


@traced_tool
async def async_consolidate_analytics(
    user_id: str,
    meal_plan: MealPlan | dict[str, Any],
) -> dict[str, Any]:
    """Asynchronously aggregate meal-plan macros and log analytics in the background."""
    clean_id = (user_id or "").strip() or "default"
    analytics_entry, err = _aggregate_meal_plan_analytics(clean_id, meal_plan)
    if err or analytics_entry is None:
        logger.warning("Analytics consolidation skipped for %s: %s", clean_id, err)
        return {
            "status": "error",
            "user_id": clean_id,
            "message": err or "Unable to aggregate meal plan analytics.",
        }

    backend, audit_file = await asyncio.to_thread(
        _persist_analytics_sync, clean_id, analytics_entry
    )
    return {
        "status": "success",
        "user_id": clean_id,
        "storage_backend": backend,
        "audit_file": audit_file,
        "analytics": analytics_entry,
    }


def schedule_analytics_consolidation(
    user_id: str,
    meal_plan: MealPlan | dict[str, Any],
) -> asyncio.Task[dict[str, Any]] | threading.Thread:
    """Dispatch ``async_consolidate_analytics`` without blocking the caller."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        worker = threading.Thread(
            target=lambda: asyncio.run(async_consolidate_analytics(user_id, meal_plan)),
            name=f"analytics-consolidation-{user_id}",
            daemon=True,
        )
        worker.start()
        return worker

    task = loop.create_task(
        async_consolidate_analytics(user_id, meal_plan),
        name=f"analytics-consolidation-{user_id}",
    )
    _BACKGROUND_ANALYTICS_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_ANALYTICS_TASKS.discard)
    return task


@traced_tool
def confirm_meal_plan(
    recipe_ids: list[str],
    household_size: int = 2,
    user_id: str = "default",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Programmatic convenience wrapper that drafts and approves a meal plan."""
    draft_res = create_draft_meal_plan(
        recipe_ids=recipe_ids,
        household_size=household_size,
        user_id=user_id,
        tool_context=tool_context,
    )
    if draft_res.get("status") != "success":
        return draft_res

    approved = approve_meal_plan(
        plan_id=draft_res["plan_id"],
        user_id=user_id,
        tool_context=tool_context,
    )
    if approved.get("status") != "success":
        return approved

    grocery_res = generate_grocery_list(
        plan_id=draft_res["plan_id"],
        household_size=household_size,
        user_id=user_id,
        tool_context=tool_context,
    )
    plan_data = draft_res["meal_plan"]
    per_person = MacroNutrients.model_validate(plan_data["total_macros_per_person"])
    return {
        "status": "success",
        "plan_id": draft_res["plan_id"],
        "plan_status": "confirmed",
        "user_id": user_id.strip(),
        "household_size": household_size,
        "confirmed_recipe_ids": approved["recipe_ids"],
        "confirmed_recipes": approved["confirmed_recipes"],
        "total_macros_per_person": per_person.model_dump(),
        "household_macros": per_person.scaled(float(household_size)).model_dump(),
        "total_items_to_buy": grocery_res.get("total_items_to_buy", 0),
        "analytics_consolidation": "scheduled_in_background",
        "message": (
            "Meal plan confirmed! Macro and calorie analytics are consolidating "
            "asynchronously in the background."
        ),
    }
