# Architecture Design

## High-Level Flow

1. User submits request (query + citizen ID + selected scheme).
2. `PlannerAgent` creates multi-step plan.
3. `RetrievalAgent` and `EligibilityAgent` execute tools in sequence.
4. Critic reviews results and computes confidence.
5. If confidence low or uncertain, case escalates to human officer.
6. Case summary is written to persistent vector memory for future retrieval.
7. Audit logs are persisted for transparency and accountability.

## Modules

### 1. Multi-Agent Collaboration Design
- `PlannerAgent` + `PlannerModule`
  - Produces execution plan with `agent`, `thought`, `action`, `action_input`.
- `RetrievalAgent`
  - Executes policy search and evidence extraction.
- `EligibilityAgent`
  - Executes profile checks, eligibility rules, prefill, and risk calculator.
- `CriticAgent`
  - Performs self-reflection and confidence calibration before final response.

### 2. Planner Module (`PlannerModule`)
- LLM-based planning using OpenAI API.
- Returns structured JSON steps: `agent`, `thought`, `action`, `action_input`.
- Deterministic fallback for resilience when API unavailable.

### 3. Tool Interface Layer (`ToolInterface`)
- `retrieve_policy(topic)`:
  - retrieves relevant policy snippets using cosine similarity over token vectors.
- `check_eligibility(citizen_id, scheme)`:
  - queries SQLite citizen records, applies policy rules.
- `prefill_application(citizen_id, scheme)`:
  - pre-populates key fields from verified records.
- `risk_calculator(annual_income, household_size)`:
  - computes per-capita income and risk band.

### 4. Memory Management (`PersistentVectorMemory`)
- **Short-term memory**: keeps recent 20 cases for context continuity.
- **Persistent vector memory**: stores semantic vectors in `data/memory_store.jsonl`.
- Memory is loaded during startup, so context survives app restarts.
- Supports transparency through memory-hit display.

### 5. Critic/Reflection Loop (`CriticAgent`)
- Reviews tool outputs and identifies uncertainty factors:
  - missing records,
  - REVIEW statuses,
  - high-risk indicators,
  - missing critical steps.
- Produces:
  - confidence score `[0, 1]`,
  - reflection notes,
  - escalation recommendation.

### 6. Confidence Scoring
- Initialized at baseline confidence (0.88).
- Penalized when ambiguity or risk factors are detected.
- Final score bounded to `[0.0, 1.0]`.
- Threshold-based escalation when confidence `< 0.65`.

### 7. Human-in-the-Loop Escalation
- Triggered if:
  - eligibility status is `REVIEW`,
  - confidence below threshold,
  - unknown scheme or missing citizen record.
- Escalation reason is attached for officer triage.

## Transparency and Logging

- Every decision includes a **Thought -> Action -> Observation** trace.
- Full payload saved to `logs/audit_log.jsonl`.
- Logs include confidence, evidence snippets, escalation status, and prefilled data.

## Deployment

- Streamlit app (`app.py`) provides:
  - interactive assistant execution,
  - side-by-side comparison against a RAG baseline,
  - trace visualization,
  - memory hit inspection,
  - escalation status display.
