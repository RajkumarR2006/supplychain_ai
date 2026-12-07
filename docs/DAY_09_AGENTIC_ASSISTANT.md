# Engineering Log — Day 9: Deterministic Tool-Calling AI Assistant & Governance Guardrails

## 1. Objective
Implement a single, tool-using AI business assistant capable of answering natural-language inventory and procurement questions, explaining ML forecast drivers, and preparing Purchase Order drafts without hallucinating metrics or bypassing human financial approval.

## 2. Key Architectural Decisions
- **Deterministic Business Toolset (`agent/tools.py`):** Bound three read/draft tools (`get_inventory_status`, `get_demand_forecast`, `get_reorder_recommendations`) directly to `InventoryRepository`, LightGBM inference, and the replenishment engine. Compacted forecast payloads (summary + top SHAP attributions) to preserve LLM context efficiency.
- **Controlled Execution Loop (`agent/assistant.py`):** Disabled implicit auto-execution (`AutomaticFunctionCallingConfig(disable=True)`) in the `google-genai` SDK so the application explicitly validates tool names against an allowlist, executes each function deterministically, logs intermediate and final steps to `agent_audit_logs`, and enforces a 4-hop execution cap.
- **Human-in-the-Loop (HITL) Enforcement:** Even when invoked with `create_draft_po=True`, `get_reorder_recommendations` only writes records in `DRAFT` status; approval remains strictly gated behind explicit human review.
- **REST Integration (`api/main.py`):** Exposed `POST /assistant/chat` with `AssistantChatRequest` and `AssistantChatResponse` Pydantic contracts.

## 3. Verification & Quality Checks
- Verified deterministic tool execution (`SareeSenseToolset`) and end-to-end assistant orchestration with PostgreSQL audit logging.
- Formatted and linted codebase cleanly with `ruff format .` and `ruff check . --fix`.