# Governance and Ethics

## 1) MAS AI Governance Principles Mapping (FEAT)

### Fairness
- Eligibility decisions are rule-based and policy-grounded.
- Escalation path exists for ambiguous/edge cases to prevent unfair automated rejection.
- Bias checks should compare approval/escalation rates across demographic groups.

### Ethics
- Assistant outputs are advisory; sensitive cases route to officers.
- System avoids pretending certainty by exposing confidence and uncertainty reasons.
- Policy evidence snippets are shown for explainability.

### Accountability
- Structured audit logging (`logs/audit_log.jsonl`) records all actions and observations.
- Human escalation captures reason codes for downstream accountability.
- Officers remain final decision-makers for uncertain cases.

### Transparency
- Thought-Action-Observation traces are visible in UI.
- Confidence score and reflection notes are displayed.
- Data source disclosure: policy corpus and citizen DB.

## 2) PDPA Compliance Considerations

### Data Minimization
- Collect only necessary fields (ID, age, income, household size, employment, disability flag).
- No unnecessary free-form personal data persisted.

### Purpose Limitation
- Data processing limited to eligibility and application support use case.
- Logs should be used only for audit, quality control, and safety monitoring.

### Access Controls
- Production deployment should enforce role-based access control (RBAC).
- Officer-only access for escalated case details.

### Retention and Deletion
- Define retention policy for logs and personal data.
- Implement deletion/anonymization workflows for expired records.

### Security
- Encrypt data at rest and in transit in production.
- Secrets (API keys) managed through secure vault/environment controls.

## 3) Bias and Fairness Implications

Potential bias risks:
- Incomplete citizen records may disproportionately affect vulnerable populations.
- Policy threshold choices can encode structural inequities.
- LLM planner might produce inconsistent plans if unconstrained.

Mitigations:
- Deterministic rule checks for final eligibility logic.
- Escalation on missing/inconsistent data.
- Fairness dashboard with disparity monitoring by group and scheme.
- Periodic human review of rejection/escalation patterns.

## 4) Audit Logging Strategy

Log each case with:
- timestamp,
- user query and selected scheme,
- tool calls and outputs,
- policy evidence snippets,
- confidence score,
- escalation outcome and reason.

Operational controls:
- immutable append-only logs,
- periodic integrity checks,
- searchable incident reconstruction for post-mortems.

## 5) Monitoring Dashboard Indicators

### Safety & Quality
- Escalation rate (overall and by scheme)
- Low-confidence decision rate
- Tool failure/error rate
- Missing-record frequency

### Accuracy & Drift
- Eligibility decision agreement vs officer outcomes
- Policy retrieval relevance score trend
- Data freshness (last updated policy/DB timestamp)

### Fairness
- Approval and escalation disparities across demographic segments
- False rejection rate by segment (from reviewed outcomes)

### Operations
- End-to-end latency by request
- LLM/API availability and fallback activation rate
- Daily case volume and backlog for escalated cases
