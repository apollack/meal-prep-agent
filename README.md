# Meal Prep Agent

A synthetic meal planning agent built for the AI in 5 Days course using [Google ADK for Python](https://adk.dev/) and managed with [`agents-cli`](https://google.github.io/agents-cli/).

## Project Structure

```text
meal-prep-agent/
├── app/
│   ├── agent.py          # Defines root_agent ("meal_prep_agent") and ADK App ("app")
│   ├── tools.py          # Defines the baseline hello_world() tool
│   ├── fast_api_app.py   # FastAPI + A2A + Agent Runtime Playground routes
│   └── app_utils/        # Managed session, artifact, A2A, and Reasoning Engine adapters
├── deployment/terraform/ # Single-project Terraform for Agent Runtime
├── tests/                # Unit, integration, and LLM-as-judge eval suites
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
   agents-cli run "Hello! Can you run a hello world check?"
   ```

4. **Start the local Playground UI:**
   ```bash
   agents-cli playground
   ```
   *(Pass `--host 0.0.0.0` if connecting from outside a remote container/VM.)*

5. **Run tests & evaluations:**
   ```bash
   uv run pytest tests/unit tests/integration
   agents-cli lint
   agents-cli eval run
   ```

## Deploy to Agent Runtime

1. **Dry-run preflight & Google Cloud checks:**
   ```bash
   agents-cli deploy --dry-run
   ```

2. **Deploy to Agent Runtime:**
   ```bash
   agents-cli deploy --project <YOUR_PROJECT_ID>
   ```
   Once deployed (`framework: google-adk`), the agent is available both in the **Google Cloud Console Playground** (Agent Runtime) and via CLI:
   ```bash
   agents-cli run --url <AGENT_RUNTIME_URL> --mode adk "Hello!"
   ```
