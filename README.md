# Agentic AI Policy Assistant (Singapore Public Service Demo)

This project implements an **Agentic AI assistant** that:
- retrieves policy documents,
- checks citizen eligibility,
- pre-fills application details,
- escalates uncertain cases to human officers.

It is designed to satisfy assignment requirements on architecture, evaluation, and governance.

## 1) Features Implemented

### Technical Requirements Coverage
- **LLM usage**: `PlannerModule` uses Replicate when `REPLICATE_API_TOKEN` is set.
- **At least two external tools**:
  - Policy retrieval tool over policy corpus (`retrieve_policy`)
  - Citizen eligibility checker via SQLite database (`check_eligibility`)
  - Calculator tool for socioeconomic risk (`risk_calculator`)
- **Multi-step reasoning loop**: Explicit `Thought -> Action -> Observation` logs for each step.
- **Memory mechanism**: Persistent vector memory in `data/memory_store.jsonl` + short-term cache.
- **Reasoning transparency logs**: Full reasoning traces shown in Streamlit and persisted to `logs/audit_log.jsonl`.
- **Deployment demo**: Streamlit UI in `app.py`.

### Architecture Requirements Coverage
- **Planner module (LLM-based)**: `PlannerModule`.
- **Tool interface layer**: `ToolInterface`.
- **Memory management**: `PersistentVectorMemory` (on-disk + semantic retrieval).
- **Critic/reflection loop**: `CriticAgent`.
- **Confidence scoring**: Reflection loop outputs confidence in `[0,1]`.
- **Human-in-the-loop escalation**: Triggered by low confidence / REVIEW status / missing records.
- **Multi-agent collaboration design**:
  - `PlannerAgent` plans task sequence
  - `RetrievalAgent` executes policy search
  - `EligibilityAgent` executes profile checks, prefill, risk
  - `CriticAgent` validates outputs and escalation decision

### Evaluation Coverage
- `evaluation.py` runs **10 realistic and edge-case scenarios** and reports:
  - eligibility accuracy,
  - escalation accuracy,
  - reasoning quality proxy,
  - average latency.
- Includes **quantitative comparison vs RAG baseline** (`rag_baseline.py`) to verify agentic value add.
- Includes hallucination risk analysis, stability discussion, and failure mitigation notes.

### Governance & Ethics Coverage
- Detailed write-up in `docs/GOVERNANCE_AND_ETHICS.md`:
  - MAS FEAT alignment,
  - PDPA compliance controls,
  - bias/fairness risks,
  - audit logging strategy,
  - monitoring dashboard indicators.

## 2) Project Structure

- `app.py` - Streamlit demo UI
- `policy_assistant.py` - core agent implementation
- `rag_baseline.py` - RAG-only baseline for comparison
- `evaluation.py` - scenario-based evaluation runner
- `data/policies/*.md` - policy corpus (auto-seeded)
- `data/citizens.db` - SQLite citizen dataset (auto-seeded)
- `data/memory_store.jsonl` - persistent vector memory store
- `logs/audit_log.jsonl` - audit and reasoning logs
- `docs/ARCHITECTURE.md` - architecture design
- `docs/GOVERNANCE_AND_ETHICS.md` - governance and ethics mapping

## 3) Setup

```bash
pip install -r requirements.txt
```

Add API key to `.env`:
```bash
REPLICATE_API_TOKEN=your_key_here
AGENT_TEMPERATURE=0.7
REPLICATE_MODEL=meta/meta-llama-3-70b-instruct
```

## 4) Run Demo

```bash
streamlit run app.py
```

## 5) Run Evaluation

```bash
python evaluation.py
```

## 6) Notes

- If no Replicate key is provided or planning output is invalid, the assistant uses a deterministic fallback.
- Streamlit UI can compare the multi-agent assistant against the RAG baseline per case.
- New edge cases include missing records, boundary thresholds, and data-quality anomalies.
