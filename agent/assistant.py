import json
from uuid import uuid4

from google import genai
from google.genai import types

from agent.tools import SareeSenseToolset
from config import settings
from database.repository import InventoryRepository

SYSTEM_INSTRUCTION = """You are SareeSense AI, an inventory and procurement decision-support assistant
for small saree retailers and women-led saree collectives.

STRICT OPERATING RULES:
1. Always call the provided deterministic business tools to retrieve stock levels, forecasts,
   slow-mover flags, or replenishment plans. NEVER invent or guess numbers.
2. Explain recommendations clearly in plain business language using the returned SHAP drivers,
   days of cover, supplier lead times, and budget constraints.
3. Financial Governance (Human-in-the-Loop): You may only create Purchase Order DRAFTS when asked.
   Explicitly remind the owner that drafts require human review and approval before any order is finalized.
"""


def run_business_assistant(
    repo: InventoryRepository,
    user_query: str,
    session_id: str | None = None,
) -> dict:
    """Execute a grounded, tool-calling assistant turn with PostgreSQL audit logging."""
    sid = session_id or f"sess-{uuid4().hex[:8]}"
    toolset = SareeSenseToolset(repo)
    tool_registry = {
        "get_inventory_status": toolset.get_inventory_status,
        "get_demand_forecast": toolset.get_demand_forecast,
        "get_reorder_recommendations": toolset.get_reorder_recommendations,
    }

    if not settings.gemini_api_key or settings.gemini_api_key == "your_api_key_here":
        fallback_msg = (
            "GEMINI_API_KEY is not configured in .env. Add a valid Gemini API key to enable "
            "natural-language tool orchestration. All deterministic REST endpoints remain active."
        )
        repo.log_agent_action(
            session_id=sid,
            user_query=user_query,
            assistant_response=fallback_msg,
        )
        return {
            "session_id": sid,
            "response": fallback_msg,
            "tools_invoked": [],
        }

    client = genai.Client(api_key=settings.gemini_api_key)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.1,
        tools=toolset.as_callable_list(),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=user_query)])
    ]
    tools_invoked: list[dict] = []

    # Controlled tool-calling loop (max 4 hops to prevent runaway loops)
    final_text = ""
    for _ in range(4):
        response = client.models.generate_content(
            model=settings.llm_model,
            contents=contents,
            config=config,
        )

        if not response.function_calls:
            final_text = response.text or "No response generated."
            break

        # Append model's function call turn
        model_content = response.candidates[0].content
        contents.append(model_content)

        function_response_parts: list[types.Part] = []
        for fn_call in response.function_calls:
            fn_name = fn_call.name
            fn_args = dict(fn_call.args or {})

            if fn_name not in tool_registry:
                tool_output = {"error": f"Unauthorized or unknown tool: {fn_name}"}
            else:
                try:
                    tool_output = tool_registry[fn_name](**fn_args)
                except Exception as exc:
                    tool_output = {"error": str(exc)}

            summary_str = json.dumps(tool_output)[:1500]
            tools_invoked.append(
                {
                    "tool_name": fn_name,
                    "tool_args": fn_args,
                    "output_preview": summary_str[:300],
                }
            )
            repo.log_agent_action(
                session_id=sid,
                user_query=user_query,
                tool_name=fn_name,
                tool_args=fn_args,
                tool_output_summary=summary_str,
                assistant_response="[TOOL_STEP_IN_PROGRESS]",
            )

            function_response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response={"result": tool_output},
                )
            )

        contents.append(types.Content(role="user", parts=function_response_parts))
    else:
        final_text = "Reached maximum tool execution steps; please refine your request."

    # Persist final assistant response in audit trail
    last_tool = tools_invoked[-1] if tools_invoked else {}
    repo.log_agent_action(
        session_id=sid,
        user_query=user_query,
        tool_name=last_tool.get("tool_name"),
        tool_args=last_tool.get("tool_args"),
        tool_output_summary=last_tool.get("output_preview"),
        assistant_response=final_text,
    )

    return {
        "session_id": sid,
        "response": final_text,
        "tools_invoked": tools_invoked,
    }
