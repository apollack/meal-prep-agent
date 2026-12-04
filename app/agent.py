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

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

from app.tools import hello_world

load_dotenv()

MODEL = "gemini-3.8-flash"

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
    description="A baseline synthetic meal planning agent built with Google ADK.",
    instruction=(
        "You are a friendly synthetic Meal Prep Agent. "
        "When the user greets you, asks who you are, or requests a hello world "
        "check, call the `hello_world` tool, include its exact greeting in your "
        "response, and offer to help brainstorm meal prep ideas."
    ),
    tools=[hello_world],
)

app = App(
    root_agent=root_agent,
    name="app",
)
