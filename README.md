# Meal Prep Agent — Concierge Meal Planner

A synthetic meal planning agent built for the AI in 5 Days course using [Google ADK for Python](https://adk.dev/) and managed with [`agents-cli`](https://google.github.io/agents-cli/).

## Project Structure

```text
meal-prep-agent/
├── app/
│   ├── agent.py          # MealCoordinator (gemini-3.8-flash), RecipeSpecialist (gemini-4-hydrogen), AllergenGuardrailPlugin, & compaction
│   ├── database.py       # ADC-backed Firestore client & helpers (pantry, user_profiles, meal_plans, user_analytics)
│   ├── models.py         # Pydantic v2 models (MealPlan with default status='draft', Recipe, UserProfile, GroceryItem, etc.)
│   ├── telemetry.py      # Structured JSON logging, regex PII redaction filter, TraceContext spans, & intent-vs-outcome logger
│   ├── tools.py          # Span-traced ADK tools, AllergenGuardrail, HITL approve_meal_plan gate, & async_consolidate_analytics
│   ├── fast_api_app.py   # FastAPI + A2A + Agent Runtime Playground routes
│   └── app_utils/        # Managed session, artifact, A2A, and Reasoning Engine adapters
├── data/
│   ├── recipes.json      # 15 synthetic recipes with macros, dietary tags, allergens, and aisle-tagged ingredients
│   ├── pantry.json       # Sample household pantry inventory
│   └── user_profile.json # Default user profile (household size 2, low-carb focus, peanut allergy)
├── deployment/terraform/ # Single-project Terraform for Agent Runtime (us-central1)
├── tests/                # Unit, integration/E2E, and LLM-as-judge eval suites
├── agents-cli-manifest.yaml
├── Dockerfile
└── pyproject.toml
```

## Quickstart

1. **Install dependencies:**
   ```bash
   agents-cli install
   ```

2. **Check `.env` configuration:**
   Defaults to Gemini Enterprise Agent Platform via Application Default Credentials (`GOOGLE_GENAI_USE_ENTERPRISE=true`, `GOOGLE_CLOUD_LOCATION=global`). You can also switch `.env` to `GEMINI_API_KEY` for Google AI Studio.

3. **Run a single prompt in the CLI:**
   ```bash
   agents-cli run "Recommend 2 low-carb dinners under 25 minutes and build a grocery list for my household of 2."
   ```

4. **Start the local Playground UI:**
   ```bash
   agents-cli playground --host 0.0.0.0 --port 8080
   ```

5. **Run tests, lint, & evaluations:**
   ```bash
   uv run pytest tests/unit tests/integration
   agents-cli lint
   agents-cli eval run
   ```

## Deploy to Agent Runtime

```bash
agents-cli deploy --dry-run --project <YOUR_PROJECT_ID>
agents-cli deploy --project <YOUR_PROJECT_ID>
```
