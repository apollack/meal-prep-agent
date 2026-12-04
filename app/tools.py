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

"""Tools for the synthetic Meal Prep Agent."""


def hello_world() -> dict[str, str]:
    """Returns the baseline greeting from the synthetic Meal Prep Agent.

    Returns:
        A dictionary containing the status and the agent's baseline greeting.
    """
    return {
        "status": "success",
        "greeting": "Hello from your synthetic Meal Prep Agent!",
    }
