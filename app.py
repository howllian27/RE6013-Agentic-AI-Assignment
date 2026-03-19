import json

import streamlit as st

from policy_assistant import PolicyAssistant
from rag_baseline import RAGBaselineAssistant


st.set_page_config(page_title="Agentic Public Service Assistant", layout="wide")
st.title("Agentic AI Assistant for Policy Applications")
st.caption(
    "Demo: policy retrieval + eligibility checks + prefill + reflection + confidence + human escalation."
)


if "assistant" not in st.session_state:
    st.session_state.assistant = PolicyAssistant()

if "baseline" not in st.session_state:
    st.session_state.baseline = RAGBaselineAssistant()

if "history" not in st.session_state:
    st.session_state.history = []


with st.sidebar:
    st.header("Configuration")
    scheme = st.selectbox("Policy Scheme", ["MediAid", "SkillsFutureTopUp", "FamilySupportGrant"])
    citizen_id = st.text_input("Citizen ID", value="S1234567A")
    user_query = st.text_area(
        "Citizen Request",
        value="Please check my eligibility and help me submit the application quickly.",
        height=120,
    )
    compare_with_baseline = st.checkbox("Compare with RAG baseline", value=True)
    run = st.button("Run Assistant", type="primary")


if run:
    result = st.session_state.assistant.process(
        user_query=user_query,
        citizen_id=citizen_id.strip(),
        scheme=scheme,
    )
    baseline_result = None
    if compare_with_baseline:
        baseline_result = st.session_state.baseline.process(
            user_query=user_query,
            citizen_id=citizen_id.strip(),
            scheme=scheme,
        )
    st.session_state.history.append({"agentic": result, "baseline": baseline_result})


if st.session_state.history:
    latest = st.session_state.history[-1]["agentic"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Confidence", f"{latest.confidence:.2f}")
    col2.metric("Escalated", "Yes" if latest.escalate_to_human else "No")
    eligibility = latest.eligibility_decision.get("status", "UNKNOWN")
    col3.metric("Eligibility Status", eligibility)

    st.subheader("Assistant Decision")
    st.write(latest.answer)

    st.subheader("Eligibility Details")
    st.json(latest.eligibility_decision)

    st.subheader("Pre-Filled Application")
    st.json(latest.prefilled_application)

    st.subheader("Policy Evidence")
    if latest.policy_evidence:
        for p in latest.policy_evidence:
            st.markdown(f"- {p}")
    else:
        st.info("No policy evidence found.")

    st.subheader("Reasoning Trace (Thought -> Action -> Observation)")
    for idx, step in enumerate(latest.reasoning_logs, start=1):
        with st.expander(f"Step {idx}: {step['agent']} -> {step['action']}"):
            st.markdown(f"**Thought:** {step['thought']}")
            st.markdown(f"**Action Input:** `{json.dumps(step['action_input'])}`")
            st.markdown("**Observation:**")
            st.json(step["observation"])

    st.subheader("Memory Retrieval Hits")
    if latest.memory_hits:
        st.json(latest.memory_hits)
    else:
        st.info("No similar prior cases found yet.")

    st.subheader("Human-in-the-Loop Escalation")
    if latest.escalate_to_human:
        st.error(f"Escalation triggered: {latest.escalation_reason}")
    else:
        st.success("No escalation required for this case.")

    baseline_latest = st.session_state.history[-1]["baseline"]
    if baseline_latest:
        st.subheader("Agentic vs RAG Baseline")
        b1, b2 = st.columns(2)
        b1.metric("Agentic Status", latest.eligibility_decision.get("status", "UNKNOWN"))
        b2.metric("Baseline Status", baseline_latest.eligibility_decision.get("status", "UNKNOWN"))
        st.markdown(
            f"- Agentic confidence: **{latest.confidence:.2f}**  \n"
            f"- Baseline confidence: **{baseline_latest.confidence:.2f}**  \n"
            f"- Baseline escalation: **{'Yes' if baseline_latest.escalate_to_human else 'No'}**"
        )
