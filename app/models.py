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

"""Pydantic v2 domain models for the Concierge Meal Planner agent."""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class IngredientItem(BaseModel):
    """A single recipe ingredient with quantity, unit, and grocery store aisle."""

    model_config = ConfigDict(extra="ignore")

    name: str = Field(..., min_length=1, description="Canonical ingredient name.")
    quantity: float = Field(..., gt=0, description="Amount needed for the recipe.")
    unit: str = Field(..., min_length=1, description="Measurement unit (g, ml, whole).")
    aisle: str = Field(..., min_length=1, description="Supermarket aisle section.")
    optional: bool = Field(default=False, description="Whether ingredient is optional.")


class MacroNutrients(BaseModel):
    """Macronutrient breakdown for a single serving or aggregated meal set."""

    model_config = ConfigDict(extra="ignore")

    calories: float = Field(..., ge=0, description="Total energy in kilocalories.")
    protein_g: float = Field(..., ge=0, description="Protein in grams.")
    carbs_g: float = Field(..., ge=0, description="Total carbohydrates in grams.")
    fat_g: float = Field(..., ge=0, description="Total fat in grams.")
    fiber_g: float = Field(default=0.0, ge=0, description="Dietary fiber in grams.")

    def scaled(self, factor: float) -> MacroNutrients:
        """Return a new MacroNutrients scaled by ``factor``."""
        return MacroNutrients(
            calories=round(self.calories * factor, 1),
            protein_g=round(self.protein_g * factor, 1),
            carbs_g=round(self.carbs_g * factor, 1),
            fat_g=round(self.fat_g * factor, 1),
            fiber_g=round(self.fiber_g * factor, 1),
        )


class Recipe(BaseModel):
    """A structured meal-prep recipe with nutrition, allergens, and ingredients."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(..., min_length=1, description="Unique recipe identifier.")
    name: str = Field(..., min_length=1, description="Human-readable recipe title.")
    description: str = Field(default="", description="Short culinary summary.")
    cuisine: str = Field(default="General", description="Cuisine style.")
    meal_type: str = Field(default="dinner", description="Meal category.")
    prep_time_min: int = Field(..., ge=0, description="Active prep time in minutes.")
    cook_time_min: int = Field(default=0, ge=0, description="Cooking time in minutes.")
    servings: int = Field(default=2, ge=1, description="Default number of servings.")
    macros_per_serving: MacroNutrients = Field(
        ..., description="Macronutrients per single serving."
    )
    dietary_tags: list[str] = Field(
        default_factory=list, description="Tags such as low-carb, vegan, gluten-free."
    )
    allergens: list[str] = Field(
        default_factory=list, description="Allergens present in this recipe."
    )
    ingredients: list[IngredientItem] = Field(
        default_factory=list, description="Ingredients required for base servings."
    )
    instructions: list[str] = Field(
        default_factory=list, description="Ordered preparation steps."
    )


class PantryItem(BaseModel):
    """An ingredient currently stocked in the user's household pantry."""

    model_config = ConfigDict(extra="ignore")

    name: str = Field(..., min_length=1, description="Item name.")
    quantity: float = Field(..., ge=0, description="Available quantity on hand.")
    unit: str = Field(..., min_length=1, description="Measurement unit.")
    category: str = Field(default="general", description="Storage/food category.")
    aisle: str = Field(default="Pantry & Dry Goods", description="Store aisle.")
    expiration_date: str | None = Field(
        default=None, description="ISO-8601 expiration date if applicable."
    )

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        """Normalize leading/trailing whitespace on pantry item names."""
        return value.strip()


class UserProfile(BaseModel):
    """Household dietary profile, allergen exclusions, and daily nutrition targets."""

    model_config = ConfigDict(extra="ignore")

    user_id: str = Field(default="default", min_length=1, description="User ID.")
    household_size: int = Field(
        default=2, ge=1, description="Number of people eating meals."
    )
    dietary_focus: str = Field(
        default="low-carb", description="Primary dietary preference."
    )
    allergies: list[str] = Field(
        default_factory=list, description="Strict allergen exclusions."
    )
    target_daily_calories: int = Field(
        default=2000, ge=800, le=10000, description="Daily calorie goal per person."
    )
    preferred_cuisines: list[str] = Field(
        default_factory=list, description="Favorite cuisines."
    )
    max_weeknight_prep_min: int = Field(
        default=30, ge=5, description="Preferred max weeknight prep time in minutes."
    )

    @field_validator("allergies")
    @classmethod
    def normalize_allergies(cls, values: list[str]) -> list[str]:
        """Normalize allergen strings to lowercase deduplicated entries."""
        cleaned: list[str] = []
        for item in values:
            norm = item.strip().lower()
            if norm and norm not in cleaned:
                cleaned.append(norm)
        return cleaned


class GroceryItem(BaseModel):
    """A consolidated shopping list item after subtracting pantry inventory."""

    model_config = ConfigDict(extra="ignore")

    name: str = Field(..., min_length=1, description="Ingredient to purchase.")
    quantity: float = Field(..., gt=0, description="Net quantity to buy.")
    unit: str = Field(..., min_length=1, description="Measurement unit.")
    aisle: str = Field(..., min_length=1, description="Supermarket aisle.")
    in_pantry_quantity: float = Field(
        default=0.0, ge=0, description="Quantity already available in pantry."
    )
    source_recipes: list[str] = Field(
        default_factory=list, description="Recipe names requiring this item."
    )


class MealPlan(BaseModel):
    """A curated household meal plan with HITL approval status and macro totals."""

    model_config = ConfigDict(extra="ignore")

    plan_id: str = Field(
        default_factory=lambda: f"plan_{uuid.uuid4().hex[:8]}",
        min_length=1,
        description="Unique meal plan identifier.",
    )
    status: Literal["draft", "confirmed"] = Field(
        default="draft",
        description="HITL approval status; defaults to 'draft' until approved.",
    )
    user_id: str = Field(default="default", min_length=1)
    household_size: int = Field(default=2, ge=1)
    dietary_focus: str = Field(default="low-carb")
    excluded_allergens: list[str] = Field(default_factory=list)
    recipes: list[Recipe] = Field(default_factory=list)
    total_macros_per_person: MacroNutrients = Field(
        default_factory=lambda: MacroNutrients(
            calories=0.0, protein_g=0.0, carbs_g=0.0, fat_g=0.0, fiber_g=0.0
        )
    )
    grocery_list: list[GroceryItem] = Field(default_factory=list)
