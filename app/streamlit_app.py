import os

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="SareeSense AI — Inventory & Procurement Decision Support",
    page_icon="🧵",
    layout="wide",
)


def api_get(path: str, params: dict | None = None):
    with httpx.Client(base_url=API_BASE_URL, timeout=60.0) as client:
        resp = client.get(path, params=params)
        resp.raise_for_status()
        return resp.json()


def api_post(path: str, json_body: dict | None = None, params: dict | None = None, files=None):
    with httpx.Client(base_url=API_BASE_URL, timeout=90.0) as client:
        resp = client.post(path, json=json_body, params=params, files=files)
        resp.raise_for_status()
        return resp.json()


# -----------------------------------------------------------------------------
# Sidebar Navigation & Data Controls
# -----------------------------------------------------------------------------
st.sidebar.title("🧵 SareeSense AI")
st.sidebar.caption("Inventory & Procurement Decision Support")

page = st.sidebar.radio(
    "Navigation",
    [
        "1. Business Dashboard",
        "2. Demand & Inventory Analytics",
        "3. Procurement Recommendations",
        "4. AI Business Assistant",
    ],
)

st.sidebar.divider()
st.sidebar.subheader("Data & Model Controls")
if st.sidebar.button("Load / Reset Sample Business Data", use_container_width=True):
    with st.spinner("Seeding sample saree catalog and 365-day sales..."):
        res = api_post("/data/seed")
        st.sidebar.success(
            f"Loaded {res['products_loaded']} SKUs & {res['sales_records_loaded']} sales."
        )

if st.sidebar.button("Retrain LightGBM Forecaster", use_container_width=True):
    with st.spinner("Training LightGBM & evaluating against Seasonal Naive..."):
        metrics = api_post("/forecast/train")
        st.sidebar.success(
            f"Trained! WAPE improved by {metrics['wape_improvement_pct']}% vs Seasonal Naive."
        )

# -----------------------------------------------------------------------------
# Page 1: Business Dashboard
# -----------------------------------------------------------------------------
if page == "1. Business Dashboard":
    st.title("📊 Business Inventory Dashboard")
    st.markdown("Real-time stock visibility, lead-time stockout alerts, and working-capital risks.")

    try:
        risk_data = api_get("/inventory/status")
        slow_movers = api_get("/inventory/slow-movers")
    except Exception as exc:
        st.error(f"Could not reach FastAPI backend at {API_BASE_URL}: {exc}")
        st.stop()

    if not risk_data:
        st.warning(
            "No inventory records found. Click 'Load / Reset Sample Business Data' in the sidebar."
        )
        st.stop()

    df_risk = pd.DataFrame(risk_data)
    critical_count = int((df_risk["risk_level"] == "CRITICAL").sum())
    low_count = int((df_risk["risk_level"] == "LOW").sum())
    total_units = int(df_risk["current_stock"].sum())
    tied_capital = sum(item["tied_up_capital"] for item in slow_movers)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Active Saree SKUs", len(df_risk))
    col2.metric("Total Units on Hand", f"{total_units:,}")
    col3.metric("Critical / Low Risk SKUs", f"{critical_count} Critical / {low_count} Low")
    col4.metric("Slow-Mover Capital Locked", f"₹{tied_capital:,.0f}")

    st.subheader("Stockout Risk Overview by SKU")
    display_cols = [
        "product_id",
        "product_name",
        "category",
        "supplier_name",
        "lead_time_days",
        "current_stock",
        "avg_daily_forecast",
        "days_of_cover",
        "risk_level",
    ]
    st.dataframe(df_risk[display_cols], use_container_width=True, hide_index=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Slow-Moving Stock Alerts")
        if slow_movers:
            df_slow = pd.DataFrame(slow_movers)[
                [
                    "product_id",
                    "product_name",
                    "current_stock",
                    "tied_up_capital",
                    "days_of_cover",
                    "flag_reasons",
                ]
            ]
            st.dataframe(df_slow, use_container_width=True, hide_index=True)
        else:
            st.success("No slow-moving stock flagged.")

    with col_right:
        st.subheader("Upload Store CSV / Excel")
        entity_choice = st.selectbox("Select Record Type", ["sales", "products", "suppliers"])
        uploaded_file = st.file_uploader("Upload .csv or .xlsx file", type=["csv", "xlsx"])
        if uploaded_file and st.button("Validate & Import File"):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                out = api_post(f"/data/upload/{entity_choice}", files=files)
                st.success(f"Imported {out['records_upserted']} {entity_choice} records!")
            except httpx.HTTPStatusError as err:
                st.error(f"Validation error: {err.response.json().get('detail')}")

# -----------------------------------------------------------------------------
# Page 2: Demand & Inventory Analytics
# -----------------------------------------------------------------------------
elif page == "2. Demand & Inventory Analytics":
    st.title("📈 Demand Forecasting & SHAP Explainability")

    forecasts = api_get("/forecast/predict", params={"horizon_days": 14})
    if not forecasts:
        st.info("Seed data first to view forecasts.")
        st.stop()

    sku_options = {f"{f['product_id']} — {f['product_name']}": f for f in forecasts}
    selected_label = st.selectbox("Select Saree SKU", list(sku_options.keys()))
    selected_fc = sku_options[selected_label]

    c1, c2, c3 = st.columns(3)
    c1.metric("Current Stock", f"{selected_fc['current_stock']} units")
    c2.metric("14-Day Predicted Demand", f"{selected_fc['total_forecast_qty']} units")
    c3.metric("Projected Daily Rate", f"{selected_fc['avg_daily_forecast']} units/day")

    df_daily = pd.DataFrame(selected_fc["daily_forecast"])
    fig = px.bar(
        df_daily,
        x="date",
        y="predicted_qty",
        color="is_festival",
        title=f"14-Day Daily Demand Forecast: {selected_fc['product_name']}",
        labels={
            "predicted_qty": "Predicted Units",
            "date": "Date",
            "is_festival": "Festival Window",
        },
        color_discrete_map={True: "#D84315", False: "#1E88E5"},
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Top SHAP Feature Drivers for This Forecast")
    df_shap = pd.DataFrame(selected_fc["top_shap_drivers"])
    st.dataframe(df_shap, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Counterfactual Inventory Policy Backtest (60-Day Simulation)")
    if st.button("Run 60-Day Policy Backtest"):
        with st.spinner("Simulating Reactive vs. Static ROP vs. Forecast-Informed policies..."):
            bt = api_post(
                "/procurement/backtest", params={"eval_days": 60, "cycle_budget_inr": 45000}
            )
            df_bt = pd.DataFrame(bt["policy_comparison"])
            st.dataframe(df_bt, use_container_width=True, hide_index=True)

            fig_bt = go.Figure(
                data=[
                    go.Bar(name="Fill Rate (%)", x=df_bt["policy"], y=df_bt["fill_rate_pct"]),
                    go.Bar(
                        name="Stockout Rate (%)", x=df_bt["policy"], y=df_bt["stockout_rate_pct"]
                    ),
                ]
            )
            fig_bt.update_layout(barmode="group", title="Fill Rate vs. Stockout Rate by Policy")
            st.plotly_chart(fig_bt, use_container_width=True)

# -----------------------------------------------------------------------------
# Page 3: Procurement Recommendations & HITL Approval
# -----------------------------------------------------------------------------
elif page == "3. Procurement Recommendations":
    st.title("🛒 Budget-Aware Procurement & PO Approval")

    col_b1, col_b2 = st.columns([2, 1])
    budget_inr = col_b1.number_input(
        "Available Purchasing Budget (INR)",
        min_value=5000.0,
        max_value=2000000.0,
        value=120000.0,
        step=5000.0,
    )
    z_val = col_b2.selectbox("Service Level Target", [1.28, 1.65, 2.05], index=1)

    plan = api_post(
        "/procurement/recommendations",
        json_body={"budget": budget_inr, "service_level_z": z_val, "review_period_days": 7},
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Budget", f"₹{plan['budget']:,.2f}")
    m2.metric("Allocated Spend", f"₹{plan['total_allocated_cost']:,.2f}")
    m3.metric("Remaining Budget", f"₹{plan['remaining_budget']:,.2f}")

    recs = plan["recommendations"]
    if recs:
        df_recs = pd.DataFrame(recs)[
            [
                "priority_rank",
                "product_id",
                "product_name",
                "supplier_name",
                "current_stock",
                "reorder_point",
                "moq",
                "recommended_qty",
                "approved_qty",
                "allocated_cost",
                "allocation_status",
            ]
        ]
        st.dataframe(df_recs, use_container_width=True, hide_index=True)

        if st.button("Generate Purchase Order Drafts for Funded Items", type="primary"):
            funded = [r for r in recs if r["approved_qty"] > 0]
            if not funded:
                st.warning("No items funded under current budget.")
            else:
                by_sup: dict[str, list[dict]] = {}
                for r in funded:
                    by_sup.setdefault(r["supplier_id"], []).append(
                        {
                            "product_id": r["product_id"],
                            "product_name": r["product_name"],
                            "order_qty": r["approved_qty"],
                            "unit_cost": r["unit_cost"],
                            "line_total": r["allocated_cost"],
                        }
                    )
                for sup_id, items in by_sup.items():
                    api_post(
                        "/procurement/po-drafts",
                        json_body={
                            "supplier_id": sup_id,
                            "items": items,
                            "rationale": f"Budget-allocated replenishment (₹{budget_inr:,.0f} cap)",
                            "created_by": "STREAMLIT_UI",
                        },
                    )
                st.success(
                    f"Created {len(by_sup)} Purchase Order Draft(s) awaiting approval below!"
                )
    else:
        st.success("All healthy SKUs are currently above their Reorder Points.")

    st.divider()
    st.subheader("Human-in-the-Loop (HITL) Purchase Order Review")
    drafts = api_get("/procurement/po-drafts")
    if not drafts:
        st.info("No Purchase Order drafts created yet.")
    else:
        for po in drafts:
            with st.expander(
                f"{po['po_id']} | Supplier: {po['supplier_id']} | Cost: ₹{po['total_estimated_cost']:,.2f} | Status: {po['status']}",
                expanded=(po["status"] == "DRAFT"),
            ):
                st.write(f"**Created By:** {po['created_by']} | **Rationale:** {po['rationale']}")
                st.dataframe(
                    pd.DataFrame(po["items_json"]), use_container_width=True, hide_index=True
                )
                if po["status"] == "DRAFT":
                    btn_c1, btn_c2 = st.columns(2)
                    if btn_c1.button(f"✅ Approve {po['po_id']}", key=f"app_{po['po_id']}"):
                        api_post(
                            f"/procurement/po-drafts/{po['po_id']}/review",
                            json_body={"decision": "APPROVED", "reviewer": "STORE_OWNER"},
                        )
                        st.rerun()
                    if btn_c2.button(f"❌ Reject {po['po_id']}", key=f"rej_{po['po_id']}"):
                        api_post(
                            f"/procurement/po-drafts/{po['po_id']}/review",
                            json_body={"decision": "REJECTED", "reviewer": "STORE_OWNER"},
                        )
                        st.rerun()

# -----------------------------------------------------------------------------
# Page 4: AI Business Assistant
# -----------------------------------------------------------------------------
elif page == "4. AI Business Assistant":
    st.title("🤖 AI Inventory & Procurement Assistant")
    st.caption(
        "Grounded in deterministic PostgreSQL queries, LightGBM forecasts, and HITL PO draft controls."
    )

    if "chat_session_id" not in st.session_state:
        st.session_state.chat_session_id = None
    if "messages" not in st.session_state:
        st.session_state.messages = []

    sample_prompts = [
        "Which sarees are at critical stockout risk right now and why?",
        "What is the 14-day demand forecast for SKU-101 and its main SHAP drivers?",
        "Recommend what to reorder within a ₹1,00,000 budget and create draft POs.",
    ]
    st.markdown("**Quick Prompts:**")
    cols = st.columns(3)
    for idx, prompt_text in enumerate(sample_prompts):
        if cols[idx].button(prompt_text, use_container_width=True):
            st.session_state.pending_prompt = prompt_text

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("tools"):
                with st.expander("Deterministic Tools Invoked"):
                    st.json(msg["tools"])

    user_input = st.chat_input(
        "Ask about stock levels, demand forecasts, or replenishment budgets..."
    )
    if "pending_prompt" in st.session_state:
        user_input = st.session_state.pop("pending_prompt")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Querying inventory tools and generating grounded recommendation..."):
                reply = api_post(
                    "/assistant/chat",
                    json_body={
                        "query": user_input,
                        "session_id": st.session_state.chat_session_id,
                    },
                )
                st.session_state.chat_session_id = reply["session_id"]
                st.markdown(reply["response"])
                if reply["tools_invoked"]:
                    with st.expander("Deterministic Tools Invoked"):
                        st.json(reply["tools_invoked"])
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": reply["response"],
                        "tools": reply["tools_invoked"],
                    }
                )
