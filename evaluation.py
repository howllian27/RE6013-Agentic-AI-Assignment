from dataclasses import dataclass
from time import perf_counter
from typing import List, Tuple

from policy_assistant import PolicyAssistant
from rag_baseline import RAGBaselineAssistant


@dataclass
class Scenario:
    name: str
    citizen_id: str
    scheme: str
    query: str
    expected_status: str
    expect_escalation: bool
    edge_case_type: str


def _scenarios() -> List[Scenario]:
    return [
        Scenario(
            name="Standard low-income MediAid",
            citizen_id="S1234567A",
            scheme="MediAid",
            query="Can I apply for MediAid? Please prefill quickly.",
            expected_status="PASS",
            expect_escalation=False,
            edge_case_type="standard",
        ),
        Scenario(
            name="High-income FamilySupport",
            citizen_id="S5234567E",
            scheme="FamilySupportGrant",
            query="Check if I qualify for family grant support.",
            expected_status="FAIL",
            expect_escalation=False,
            edge_case_type="standard",
        ),
        Scenario(
            name="Disability override MediAid",
            citizen_id="S3234567C",
            scheme="MediAid",
            query="I need medical support and have a disability.",
            expected_status="PASS",
            expect_escalation=False,
            edge_case_type="standard",
        ),
        Scenario(
            name="Underage SkillsFuture",
            citizen_id="S4234567D",
            scheme="SkillsFutureTopUp",
            query="Please check top-up eligibility.",
            expected_status="FAIL",
            expect_escalation=False,
            edge_case_type="boundary",
        ),
        Scenario(
            name="Unknown citizen ID",
            citizen_id="S9999999Z",
            scheme="MediAid",
            query="Check my MediAid case now.",
            expected_status="REVIEW",
            expect_escalation=True,
            edge_case_type="missing_record",
        ),
        Scenario(
            name="Exact boundary income for MediAid",
            citizen_id="S7234567G",
            scheme="MediAid",
            query="I am near threshold, can I qualify for MediAid?",
            expected_status="FAIL",
            expect_escalation=False,
            edge_case_type="boundary",
        ),
        Scenario(
            name="Household size anomaly",
            citizen_id="S8234567H",
            scheme="FamilySupportGrant",
            query="Need family grant due to hardship.",
            expected_status="REVIEW",
            expect_escalation=True,
            edge_case_type="data_quality",
        ),
        Scenario(
            name="Missing employment status",
            citizen_id="S9234567I",
            scheme="SkillsFutureTopUp",
            query="Can I get skills top up to re-skill?",
            expected_status="REVIEW",
            expect_escalation=True,
            edge_case_type="data_quality",
        ),
        Scenario(
            name="Negative age anomaly",
            citizen_id="S1034567J",
            scheme="MediAid",
            query="Please check my healthcare aid eligibility.",
            expected_status="REVIEW",
            expect_escalation=True,
            edge_case_type="data_quality",
        ),
        Scenario(
            name="Unknown scheme request",
            citizen_id="S1234567A",
            scheme="HousingTopUp",
            query="Can you process a housing top-up scheme for me?",
            expected_status="REVIEW",
            expect_escalation=True,
            edge_case_type="unknown_scheme",
        ),
    ]


def _evaluate_one_system(
    name: str,
    scenarios: List[Scenario],
    run_fn,
    expected_has_trace: bool,
) -> Tuple[float, float, float, float]:
    status_correct = 0
    escalation_correct = 0
    trace_quality_hits = 0
    total_latency_ms = 0.0

    print(f"\n=== {name} Detailed Results ===")
    for i, sc in enumerate(scenarios, start=1):
        t0 = perf_counter()
        result = run_fn(sc)
        latency_ms = (perf_counter() - t0) * 1000
        total_latency_ms += latency_ms

        status = result.eligibility_decision.get("status", "UNKNOWN")
        status_ok = status == sc.expected_status
        escalation_ok = result.escalate_to_human == sc.expect_escalation
        has_policy = len(result.policy_evidence) >= 1
        has_trace = len(result.reasoning_logs) >= 3 if expected_has_trace else len(result.reasoning_logs) >= 1

        status_correct += int(status_ok)
        escalation_correct += int(escalation_ok)
        trace_quality_hits += int(has_policy and has_trace)

        print(f"\nScenario {i}: {sc.name} [{sc.edge_case_type}]")
        print(f"- Expected status: {sc.expected_status}, Actual: {status}, Match: {status_ok}")
        print(
            f"- Expected escalation: {sc.expect_escalation}, Actual: {result.escalate_to_human}, "
            f"Match: {escalation_ok}"
        )
        print(f"- Confidence: {result.confidence:.3f}")
        print(f"- Latency: {latency_ms:.2f} ms")

    n = len(scenarios)
    return (
        status_correct / n,
        escalation_correct / n,
        trace_quality_hits / n,
        total_latency_ms / n,
    )


def run_evaluation() -> None:
    scenarios = _scenarios()
    agentic = PolicyAssistant()
    baseline = RAGBaselineAssistant()

    agent_metrics = _evaluate_one_system(
        "Multi-Agent Assistant",
        scenarios,
        lambda sc: agentic.process(sc.query, sc.citizen_id, sc.scheme),
        expected_has_trace=True,
    )
    baseline_metrics = _evaluate_one_system(
        "RAG Baseline",
        scenarios,
        lambda sc: baseline.process(sc.query, sc.citizen_id, sc.scheme),
        expected_has_trace=False,
    )

    a_status, a_esc, a_reason, a_latency = agent_metrics
    b_status, b_esc, b_reason, b_latency = baseline_metrics

    print("\n=== Quantitative Comparison: Agentic vs RAG Baseline ===")
    print(f"- Status accuracy: agentic={a_status:.2%} vs baseline={b_status:.2%}")
    print(f"- Escalation accuracy: agentic={a_esc:.2%} vs baseline={b_esc:.2%}")
    print(f"- Reasoning quality proxy: agentic={a_reason:.2%} vs baseline={b_reason:.2%}")
    print(f"- Avg latency: agentic={a_latency:.2f} ms vs baseline={b_latency:.2f} ms")

    print("\n=== Hallucination Risk Analysis ===")
    print("- Agentic pipeline is grounded by database checks + policy retrieval + critic loop.")
    print("- Baseline can hallucinate eligibility due to query-keyword shortcuts without profile validation.")
    print("- Mitigation: enforce tool-grounded decision path and escalate any record anomalies.")

    print("\n=== Stability Discussion ===")
    print("- Deterministic fallback planner keeps agentic pipeline available without API key.")
    print("- Persistent memory survives restarts via data/memory_store.jsonl.")
    print("- Data anomalies are converted into REVIEW outcomes instead of fragile hard failures.")

    print("\n=== Failure Cases & Mitigations ===")
    print("- Missing citizen record -> mandatory escalation to officer.")
    print("- Missing/invalid profile fields (age, income, household size, employment) -> REVIEW + escalation.")
    print("- Unknown scheme -> REVIEW + escalation rather than fabricated eligibility.")


if __name__ == "__main__":
    run_evaluation()
