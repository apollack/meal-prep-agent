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
"""Unit tests for the baseline Meal Prep Agent tools and ADK wiring."""

from app.agent import app, root_agent
from app.tools import hello_world


def test_hello_world_tool() -> None:
    """Verifies the hello_world tool returns the expected baseline greeting."""
    result = hello_world()
    assert result == {
        "status": "success",
        "greeting": "Hello from your synthetic Meal Prep Agent!",
    }


def test_agent_and_app_wiring() -> None:
    """Verifies root_agent and ADK App names match agents-cli manifest conventions."""
    assert root_agent.name == "meal_prep_agent"
    assert app.name == "app"
    assert hello_world in root_agent.tools
