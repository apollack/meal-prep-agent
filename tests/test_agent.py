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

"""Orchestration, AllergenGuardrail, HITL gate, and Firestore unit test suite."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from google.adk.models import Gemini
from google.adk.models.llm_response import LlmResponse
from google.auth import exceptions as auth_exceptions
from google.genai import types

from app import tools as tools_module
from app.agent import (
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
    root_agent,
    run_allergen_guardrail_loop,
)
from app.models import MealPlan, UserProfile
from app.tools import (
    create_custom_recipe,
    create_draft_meal_plan,
    generate_grocery_list,
)


@pytest.fixture(autouse=True)
def isolate_external_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[MagicMock]:
    """Mock Firestore and reset in-memory caches so tests never hit live databases."""
    monkeypatch.setattr(tools_module, "_IN_MEMORY_PROFILES", {})
    monkeypatch.setattr(tools_module, "_IN_MEMORY_MEAL_PLANS", {})
    monkeypatch.setattr(tools_module, "_CUSTOM_RECIPES", {})
    with patch(
        "app.database.firestore.Client",
        side_effect=auth_exceptions.DefaultCredentialsError(
            "Offline unit test fixture: live Firestore disabled."
        ),
    ) as mock_client_cls:
        yield mock_client_cls


def test_strategic_model_routing_configuration() -> None:
    """Verify MealCoordinator (gemini-3.8-flash) and RecipeSpecialist (gemini-4-hydrogen)."""
    assert root_agent is MealCoordinator
    assert MealCoordinator.name == "MealCoordinator"
    assert isinstance(MealCoordinator.model, Gemini)
    assert MealCoordinator.model.model == "gemini-3.8-flash"
    assert COORDINATOR_MODEL == "gemini-3.8-flash"

    assert RecipeSpecialist.name == "RecipeSpecialist"
    assert isinstance(RecipeSpecialist.model, Gemini)
    assert RecipeSpecialist.model.model == "gemini-4-hydrogen"
    assert SPECIALIST_MODEL == "gemini-4-hydrogen"

    assert RecipeSpecialist in MealCoordinator.sub_agents
    assert app.name == "app"
    assert any(isinstance(p, AllergenGuardrailPlugin) for p in app.plugins)


def test_routing_classifier_decisions() -> None:
    """Verify greetings/pantry stay on MealCoordinator while complex planning routes to RecipeSpecialist."""
    # Quick greetings, pantry lookups, and HITL approvals -> MealCoordinator
    assert (
        classify_routing_target("Hello! What can you help me with?")
        == "MealCoordinator"
    )
    assert classify_routing_target("What produce is in my pantry?") == "MealCoordinator"
    assert classify_routing_target("Approve") == "MealCoordinator"

    # Multi-day planning, dietary scaling, and custom recipes -> RecipeSpecialist
    assert (
        classify_routing_target("Build a 4-day low-carb dinner plan for our family.")
        == "RecipeSpecialist"
    )
    assert (
        classify_routing_target(
            "Scale a high-protein meal plan to 2200 calorie target for 4 adults."
        )
        == "RecipeSpecialist"
    )
    assert (
        classify_routing_target(
            "Create a custom recipe using salmon, bok choy, and ginger."
        )
        == "RecipeSpecialist"
    )


def test_allergen_guardrail_detection_and_self_correction_loop() -> None:
    """Verify AllergenGuardrail catches allergens and triggers RecipeSpecialist self-correction."""
    dairy_allergic_user = UserProfile(
        user_id="u_dairy",
        household_size=2,
        dietary_focus="low-carb",
        allergies=["milk", "peanuts"],
    )
    unsafe_recipe_payload = {
        "id": "rec_creamy_soup",
        "name": "Creamy Garlic Chicken Skillet",
        "allergens": ["dairy"],
        "ingredients": [
            {
                "name": "chicken breast",
                "quantity": 350.0,
                "unit": "g",
                "aisle": "Meat & Seafood",
            },
            {
                "name": "whole milk",
                "quantity": 200.0,
                "unit": "ml",
                "aisle": "Dairy & Eggs",
            },
        ],
    }

    # 1. Direct AllergenGuardrail validation detects 'whole milk' against UserProfile.allergies
    initial_validation = AllergenGuardrail(unsafe_recipe_payload, dairy_allergic_user)
    assert initial_validation["is_safe"] is False
    assert len(initial_validation["violations"]) >= 1
    assert initial_validation["violations"][0]["ingredient"] == "whole milk"
    assert initial_validation["violations"][0]["suggested_substitute"] == "coconut milk"

    # 2. Trigger RecipeSpecialist (gemini-4-hydrogen) self-correction loop
    regenerated_safe_json = {
        "id": "rec_creamy_soup",
        "name": "Creamy Garlic Chicken Skillet (Dairy-Free)",
        "allergens": [],
        "ingredients": [
            {
                "name": "chicken breast",
                "quantity": 350.0,
                "unit": "g",
                "aisle": "Meat & Seafood",
            },
            {
                "name": "coconut milk",
                "quantity": 200.0,
                "unit": "ml",
                "aisle": "Pantry & Dry Goods",
            },
        ],
    }
    mock_genai_client = MagicMock()
    mock_genai_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(regenerated_safe_json)
    )

    corrected = run_allergen_guardrail_loop(
        unsafe_recipe_payload,
        dairy_allergic_user,
        client=mock_genai_client,
    )
    assert corrected["is_safe"] is True
    assert corrected["self_corrected"] is True
    assert corrected["attempts"] == 1
    assert corrected["violations"] == []

    # Verify RecipeSpecialist model ('gemini-4-hydrogen') was called for regeneration
    mock_genai_client.models.generate_content.assert_called_once()
    call_kwargs = mock_genai_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-4-hydrogen"

    final_ing_names = [i["name"] for i in corrected["payload"]["ingredients"]]
    assert "coconut milk" in final_ing_names
    assert "whole milk" not in final_ing_names


def test_allergen_guardrail_plugin_intercepts_tool_and_model_json() -> None:
    """Verify AllergenGuardrailPlugin intercepts unsafe JSON payloads without throwing errors."""
    plugin = AllergenGuardrailPlugin()
    profile_dict = UserProfile(
        user_id="u1", allergies=["dairy", "peanuts"]
    ).model_dump()
    fake_tool_ctx = SimpleNamespace(state={"user_profile": profile_dict})
    fake_tool = SimpleNamespace(name="create_custom_recipe")

    unsafe_tool_result = {
        "status": "success",
        "recipe": {
            "id": "rec_bad",
            "name": "Peanut Milk Smoothie",
            "allergens": ["dairy", "peanuts"],
            "ingredients": [
                {
                    "name": "milk",
                    "quantity": 240.0,
                    "unit": "ml",
                    "aisle": "Dairy & Eggs",
                },
                {
                    "name": "peanut butter",
                    "quantity": 30.0,
                    "unit": "g",
                    "aisle": "Pantry & Dry Goods",
                },
            ],
        },
    }

    with patch(
        "app.agent.genai.Client",
        side_effect=RuntimeError("Force deterministic fallback substitution"),
    ):
        sanitized_tool_res = asyncio.run(
            plugin.after_tool_callback(
                tool=fake_tool,  # type: ignore[arg-type]
                tool_args={},
                tool_context=fake_tool_ctx,  # type: ignore[arg-type]
                result=unsafe_tool_result,
            )
        )

    assert sanitized_tool_res is not None
    assert sanitized_tool_res["allergen_self_corrected"] is True
    ing_names = [i["name"] for i in sanitized_tool_res["recipe"]["ingredients"]]
    assert "coconut milk" in ing_names
    assert "sunflower seed butter" in ing_names

    # Also verify after_model_callback intercepts fenced JSON in LlmResponse
    fake_cb_ctx = SimpleNamespace(state={"user_profile": profile_dict})
    llm_resp = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text=f"Here is the JSON:\n```json\n{json.dumps(unsafe_tool_result['recipe'])}\n```"
                )
            ],
        )
    )
    with patch("app.agent.genai.Client", side_effect=RuntimeError("Offline fallback")):
        updated_llm_resp = asyncio.run(
            plugin.after_model_callback(
                callback_context=fake_cb_ctx,  # type: ignore[arg-type]
                llm_response=llm_resp,
            )
        )
    assert updated_llm_resp is not None
    assert updated_llm_resp.content is not None
    assert updated_llm_resp.content.parts is not None
    resp_text = updated_llm_resp.content.parts[0].text or ""
    assert "coconut milk" in resp_text
    assert "sunflower seed butter" in resp_text

    # Also verify create_custom_recipe auto-substitutes unsafe ingredients cleanly
    custom = create_custom_recipe(
        name="Creamy Herb Bowl",
        ingredients=[
            {"name": "milk", "quantity": 120.0, "unit": "ml", "aisle": "Dairy & Eggs"}
        ],
        calories=320.0,
        protein_g=24.0,
        carbs_g=8.0,
        fat_g=20.0,
        tool_context=fake_tool_ctx,  # type: ignore[arg-type]
    )
    assert custom["status"] == "success"
    assert custom["self_corrected"] is True
    assert custom["recipe"]["ingredients"][0]["name"] == "coconut milk"


def test_hitl_meal_plan_status_gate_and_firestore_approval() -> None:
    """Verify MealPlan defaults to 'draft', blocks generate_grocery_list, and unlocks on approve_meal_plan."""
    # 1. MealPlan defaults to 'draft'
    default_plan = MealPlan(user_id="default", household_size=2)
    assert default_plan.status == "draft"

    # Mock Firestore meal_plans persistence across draft creation -> approval -> grocery list
    stored_firestore_docs: dict[str, dict] = {}

    def make_doc_ref(doc_id: str) -> MagicMock:
        doc_ref = MagicMock()

        def _set(data: dict, merge: bool = False, timeout: float | None = None) -> None:
            if merge and doc_id in stored_firestore_docs:
                stored_firestore_docs[doc_id].update(data)
            else:
                stored_firestore_docs[doc_id] = dict(data)

        def _get(timeout: float | None = None) -> MagicMock:
            snap = MagicMock()
            snap.exists = doc_id in stored_firestore_docs
            snap.to_dict.return_value = stored_firestore_docs.get(doc_id)
            return snap

        doc_ref.set.side_effect = _set
        doc_ref.get.side_effect = _get
        return doc_ref

    mock_collection = MagicMock()
    mock_collection.document.side_effect = make_doc_ref
    mock_client = MagicMock()

    def _collection_router(name: str) -> MagicMock:
        if name == "meal_plans":
            return mock_collection
        empty_col = MagicMock()
        empty_doc = MagicMock()
        empty_snap = MagicMock()
        empty_snap.exists = False
        empty_doc.get.return_value = empty_snap
        empty_col.document.return_value = empty_doc
        return empty_col

    mock_client.collection.side_effect = _collection_router

    with patch("app.database.firestore.Client", return_value=mock_client):
        # 2. Create draft meal plan -> status is 'draft' and returns exact HITL prompt
        draft = create_draft_meal_plan(
            recipe_ids=["rec_001", "rec_012"],
            household_size=2,
            user_id="default",
            plan_id="plan_hitl_01",
        )
        assert draft["status"] == "success"
        assert draft["plan_status"] == "draft"
        assert draft["approval_prompt"] == HITL_APPROVAL_PROMPT
        assert stored_firestore_docs["plan_hitl_01"]["status"] == "draft"

        # 3. Calling generate_grocery_list while plan is 'draft' MUST be blocked!
        blocked = generate_grocery_list(
            plan_id="plan_hitl_01",
            household_size=2,
            user_id="default",
        )
        assert blocked["status"] == "error"
        assert blocked["blocked"] is True
        assert blocked["plan_status"] == "draft"
        assert HITL_APPROVAL_PROMPT in blocked["message"]

        # 4. Same-turn auto-approval guard in AllergenGuardrailPlugin blocks premature approval
        plugin = AllergenGuardrailPlugin()
        same_turn_ctx = SimpleNamespace(
            invocation_id="inv_1",
            state={"draft_created_invocation_id": "inv_1"},
        )
        premature = asyncio.run(
            plugin.before_tool_callback(
                tool=SimpleNamespace(name="approve_meal_plan"),  # type: ignore[arg-type]
                tool_args={"plan_id": "plan_hitl_01"},
                tool_context=same_turn_ctx,  # type: ignore[arg-type]
            )
        )
        assert premature is not None
        assert premature["blocked"] is True

        # 5. User approves -> approve_meal_plan updates Firestore status to 'confirmed'
        with patch("app.tools.schedule_analytics_consolidation") as mock_analytics:
            approval = approve_meal_plan("plan_hitl_01")
            assert approval["status"] == "success"
            assert approval["plan_status"] == "confirmed"
            assert approval["persisted_to_firestore"] is True
            assert stored_firestore_docs["plan_hitl_01"]["status"] == "confirmed"
            mock_analytics.assert_called_once()

        # 6. generate_grocery_list is immediately unlocked and succeeds!
        unlocked = generate_grocery_list(
            plan_id="plan_hitl_01",
            household_size=2,
            user_id="default",
        )
        assert unlocked["status"] == "success"
        assert unlocked["plan_status"] == "confirmed"
        assert unlocked["total_items_to_buy"] >= 2
        assert "Meat & Seafood" in unlocked["items_by_aisle"]
