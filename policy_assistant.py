import json
import math
import os
import re
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv


BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
POLICY_DIR = DATA_DIR / "policies"
DB_PATH = DATA_DIR / "citizens.db"
LOG_DIR = BASE_DIR / "logs"
AUDIT_PATH = LOG_DIR / "audit_log.jsonl"
MEMORY_STORE_PATH = DATA_DIR / "memory_store.jsonl"

# Load .env from project root, then allow OS env to override.
load_dotenv(BASE_DIR / ".env", override=False)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def _dot(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    return sum(vec_a.get(k, 0.0) * vec_b.get(k, 0.0) for k in vec_a.keys())


def _norm(vec: Dict[str, float]) -> float:
    return math.sqrt(sum(v * v for v in vec.values()))


def _vectorize(text: str) -> Dict[str, float]:
    counts: Dict[str, float] = {}
    for tok in _tokenize(text):
        counts[tok] = counts.get(tok, 0.0) + 1.0
    return counts


def _cosine(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    denom = _norm(vec_a) * _norm(vec_b)
    if denom == 0:
        return 0.0
    return _dot(vec_a, vec_b) / denom


@dataclass
class StepLog:
    agent: str
    thought: str
    action: str
    action_input: Dict[str, Any]
    observation: Dict[str, Any]


@dataclass
class AgentResult:
    answer: str
    confidence: float
    escalate_to_human: bool
    escalation_reason: Optional[str]
    policy_evidence: List[str]
    prefilled_application: Dict[str, Any]
    eligibility_decision: Dict[str, Any]
    reasoning_logs: List[Dict[str, Any]]
    memory_hits: List[Dict[str, Any]]


class PersistentVectorMemory:
    """Persistent memory with on-disk JSONL storage + semantic retrieval."""

    def __init__(self, store_path: Path, short_term_limit: int = 20) -> None:
        self.store_path = store_path
        self.short_term_limit = short_term_limit
        self.short_term: List[Dict[str, Any]] = []
        self.vector_store: List[Dict[str, Any]] = []
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.store_path.exists():
            self.store_path.touch()
            return
        for line in self.store_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "vector" not in item:
                item["vector"] = _vectorize(f"{item.get('query', '')} {item.get('summary', '')}")
            self.vector_store.append(item)
        self.short_term = self.vector_store[-self.short_term_limit :]

    def add_case(self, user_query: str, summary: str, metadata: Dict[str, Any]) -> None:
        item = {
            "query": user_query,
            "summary": summary,
            "metadata": metadata,
            "vector": _vectorize(f"{user_query} {summary}"),
            "timestamp": datetime.utcnow().isoformat(),
        }
        self.short_term.append(item)
        self.vector_store.append(item)
        if len(self.short_term) > self.short_term_limit:
            self.short_term = self.short_term[-self.short_term_limit :]
        with self.store_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(item) + "\n")

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        q_vec = _vectorize(query)
        ranked = sorted(
            (
                {
                    "score": _cosine(q_vec, item["vector"]),
                    "summary": item["summary"],
                    "metadata": item["metadata"],
                    "timestamp": item["timestamp"],
                }
                for item in self.vector_store
            ),
            key=lambda x: x["score"],
            reverse=True,
        )
        return [x for x in ranked if x["score"] > 0][:top_k]


class ToolInterface:
    def __init__(self, db_path: Path, policy_dir: Path) -> None:
        self.db_path = db_path
        self.policy_dir = policy_dir

    def retrieve_policy(self, topic: str, top_k: int = 2, **_: Any) -> Dict[str, Any]:
        files = list(self.policy_dir.glob("*.md"))
        if not files:
            return {"matches": [], "note": "No policy files found."}
        topic = topic or "general policy eligibility"
        q_vec = _vectorize(topic)
        scored = []
        for file_path in files:
            text = file_path.read_text(encoding="utf-8")
            vec = _vectorize(text)
            score = _cosine(q_vec, vec)
            snippet = " ".join(text.split()[:80])
            scored.append(
                {
                    "policy": file_path.stem,
                    "score": round(score, 3),
                    "snippet": snippet,
                    "full_text": text,
                }
            )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return {"matches": scored[:top_k]}

    def get_citizen_profile(self, citizen_id: str) -> Optional[Dict[str, Any]]:
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        cur = con.cursor()
        row = cur.execute("SELECT * FROM citizens WHERE citizen_id = ?", (citizen_id,)).fetchone()
        con.close()
        if row is None:
            return None
        return {
            "citizen_id": row["citizen_id"],
            "name": row["name"],
            "age": row["age"],
            "annual_income": row["annual_income"],
            "household_size": row["household_size"],
            "has_disability": bool(row["has_disability"]),
            "employment_status": row["employment_status"],
        }

    def _validate_profile(self, profile: Dict[str, Any]) -> Optional[str]:
        required = ["age", "annual_income", "household_size", "employment_status"]
        for key in required:
            if profile.get(key) is None:
                return f"Missing required field '{key}' in citizen record."
        if profile["age"] < 0:
            return "Age cannot be negative."
        if profile["annual_income"] < 0:
            return "Annual income cannot be negative."
        if profile["household_size"] <= 0:
            return "Household size must be greater than zero."
        return None

    def check_eligibility(self, citizen_id: str, scheme: str, **_: Any) -> Dict[str, Any]:
        profile = self.get_citizen_profile(citizen_id)
        if profile is None:
            return {
                "status": "REVIEW",
                "eligible": None,
                "reason": "Citizen record not found. Needs officer verification.",
            }
        validation_error = self._validate_profile(profile)
        if validation_error:
            return {
                "status": "REVIEW",
                "eligible": None,
                "reason": f"Data quality issue: {validation_error}",
                "citizen_profile": profile,
            }

        income = float(profile["annual_income"])
        age = int(profile["age"])
        household_size = int(profile["household_size"])
        has_disability = bool(profile["has_disability"])
        employment_status = str(profile["employment_status"])

        if scheme == "MediAid":
            eligible = income < 38000 or has_disability
            reason = "Income/disability threshold check."
        elif scheme == "SkillsFutureTopUp":
            eligible = age >= 25 and employment_status in ("employed", "unemployed")
            reason = "Age and employment status check."
        elif scheme == "FamilySupportGrant":
            per_capita = income / household_size
            eligible = per_capita < 12000
            reason = "Household per-capita income check."
        else:
            return {
                "status": "REVIEW",
                "eligible": None,
                "reason": f"Unknown scheme '{scheme}'. Officer review required.",
                "citizen_profile": profile,
            }

        return {
            "status": "PASS" if eligible else "FAIL",
            "eligible": bool(eligible),
            "reason": reason,
            "citizen_profile": profile,
        }

    def prefill_application(self, citizen_id: str, scheme: str, **_: Any) -> Dict[str, Any]:
        profile = self.get_citizen_profile(citizen_id)
        if profile is None:
            return {
                "prefill": {
                    "scheme_name": scheme,
                    "citizen_id": citizen_id,
                    "auto_generated_at": datetime.utcnow().isoformat(),
                },
                "source": "none",
                "warning": "No citizen record found to prefill details.",
            }

        prefill = {
            "scheme_name": scheme,
            "citizen_id": profile.get("citizen_id"),
            "applicant_name": profile.get("name"),
            "declared_income": profile.get("annual_income"),
            "household_size": profile.get("household_size"),
            "employment_status": profile.get("employment_status"),
            "has_disability": profile.get("has_disability"),
            "auto_generated_at": datetime.utcnow().isoformat(),
        }
        return {"prefill": prefill, "source": "citizen_db"}

    def risk_calculator(self, annual_income: float, household_size: int, **_: Any) -> Dict[str, Any]:
        if household_size <= 0:
            return {
                "per_capita_income": None,
                "risk_band": "UNKNOWN",
                "note": "Invalid household size for risk calculation.",
            }
        per_capita = annual_income / household_size
        if per_capita < 9000:
            risk = "LOW"
        elif per_capita < 16000:
            risk = "MEDIUM"
        else:
            risk = "HIGH"
        return {"per_capita_income": per_capita, "risk_band": risk}


class PlannerModule:
    """LLM planner that coordinates multi-agent execution steps."""

    def __init__(self) -> None:
        # Prefer explicit Replicate token, but also accept existing OPENAI_API_KEY env
        # for backward compatibility in this demo project.
        self.api_key = os.getenv("REPLICATE_API_TOKEN") or os.getenv("OPENAI_API_KEY")
        self.client = None
        self.temperature = float(os.getenv("AGENT_TEMPERATURE", "0.7"))
        self.model = os.getenv("REPLICATE_MODEL", "meta/meta-llama-3-70b-instruct")
        if self.api_key:
            try:
                import replicate

                self.client = replicate.Client(api_token=self.api_key)
            except (ImportError, ModuleNotFoundError):
                self.client = None

    @staticmethod
    def _fallback_plan(citizen_id: str, scheme: str) -> List[Dict[str, Any]]:
        return [
            {
                "agent": "retrieval_agent",
                "thought": "Retrieve policy context before making claims.",
                "action": "retrieve_policy",
                "action_input": {"topic": f"{scheme} eligibility policy details"},
            },
            {
                "agent": "eligibility_agent",
                "thought": "Compute eligibility from trusted database fields.",
                "action": "check_eligibility",
                "action_input": {"citizen_id": citizen_id, "scheme": scheme},
            },
            {
                "agent": "application_agent",
                "thought": "Generate prefilled application data for convenience.",
                "action": "prefill_application",
                "action_input": {"citizen_id": citizen_id, "scheme": scheme},
            },
            {
                "agent": "risk_agent",
                "thought": "Estimate socioeconomic risk for escalation sensitivity.",
                "action": "risk_calculator",
                "action_input": {"annual_income": 0, "household_size": 1},
            },
        ]

    def plan(self, user_query: str, citizen_id: str, scheme: str) -> List[Dict[str, Any]]:
        if self.client is None:
            return self._fallback_plan(citizen_id, scheme)

        prompt = f"""
You are a planner for a multi-agent public-service assistant.
Return ONLY valid JSON array.
Each item needs: agent, thought, action, action_input.

Allowed agents:
- retrieval_agent for retrieve_policy
- eligibility_agent for check_eligibility
- application_agent for prefill_application
- risk_agent for risk_calculator

Allowed actions:
retrieve_policy, check_eligibility, prefill_application, risk_calculator

User query: {user_query}
Citizen ID: {citizen_id}
Scheme: {scheme}

Plan 4 steps in logical order.
For risk_calculator use annual_income=0 and household_size=1 as placeholders.
"""
        try:
            raw_output = self.client.run(
                self.model,
                input={
                    "prompt": prompt,
                    "temperature": self.temperature,
                    "max_new_tokens": 900,
                },
            )
            text = "".join(raw_output).strip() if isinstance(raw_output, list) else str(raw_output).strip()
            if "[" in text and "]" in text:
                text = text[text.find("[") : text.rfind("]") + 1]
            parsed = json.loads(text)
            if isinstance(parsed, list) and parsed:
                return parsed
        except (AttributeError, ValueError, json.JSONDecodeError):
            pass
        return self._fallback_plan(citizen_id, scheme)


class PlannerAgent:
    def __init__(self, planner_module: PlannerModule) -> None:
        self.planner_module = planner_module

    def create_plan(self, user_query: str, citizen_id: str, scheme: str) -> List[Dict[str, Any]]:
        return self.planner_module.plan(user_query=user_query, citizen_id=citizen_id, scheme=scheme)


class RetrievalAgent:
    def __init__(self, tools: ToolInterface) -> None:
        self.tools = tools

    def run(self, action: str, action_input: Dict[str, Any], _: Dict[str, Any]) -> Dict[str, Any]:
        if action == "retrieve_policy":
            safe_input = {
                "topic": action_input.get("topic", "general policy eligibility"),
                "top_k": int(action_input.get("top_k", 2)),
            }
            return self.tools.retrieve_policy(**safe_input)
        return {"error": f"retrieval_agent cannot execute '{action}'."}


class EligibilityAgent:
    def __init__(self, tools: ToolInterface) -> None:
        self.tools = tools

    def run(self, action: str, action_input: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        if action == "check_eligibility":
            safe_input = {
                "citizen_id": str(action_input.get("citizen_id", "")).strip(),
                "scheme": str(action_input.get("scheme", "")).strip(),
            }
            return self.tools.check_eligibility(**safe_input)
        if action == "prefill_application":
            safe_input = {
                "citizen_id": str(action_input.get("citizen_id", "")).strip(),
                "scheme": str(action_input.get("scheme", "")).strip(),
            }
            return self.tools.prefill_application(**safe_input)
        if action == "risk_calculator":
            if action_input.get("annual_income", 0) == 0:
                eligibility_obs = context.get("check_eligibility", {})
                profile = eligibility_obs.get("citizen_profile", {})
                if profile:
                    action_input = {
                        "annual_income": float(profile.get("annual_income", 0)),
                        "household_size": int(profile.get("household_size", 1)),
                    }
            safe_input = {
                "annual_income": float(action_input.get("annual_income", 0)),
                "household_size": int(action_input.get("household_size", 1)),
            }
            return self.tools.risk_calculator(**safe_input)
        return {"error": f"eligibility_agent cannot execute '{action}'."}


class CriticAgent:
    """Self-reflection loop to validate confidence and escalation."""

    def reflect(self, steps: List[StepLog], request_context: Dict[str, Any]) -> Dict[str, Any]:
        confidence = 0.9
        notes: List[str] = []
        needs_human = False

        eligibility_obs = next((s.observation for s in steps if s.action == "check_eligibility"), None)
        risk_obs = next((s.observation for s in steps if s.action == "risk_calculator"), None)
        prefill_obs = next((s.observation for s in steps if s.action == "prefill_application"), None)

        if eligibility_obs is None:
            confidence -= 0.35
            needs_human = True
            notes.append("Missing eligibility output from eligibility_agent.")
        else:
            status = eligibility_obs.get("status")
            reason = str(eligibility_obs.get("reason", ""))
            if status == "REVIEW":
                confidence -= 0.5
                needs_human = True
                notes.append("Eligibility returned REVIEW, requires officer triage.")
            elif status == "FAIL":
                confidence -= 0.08
                notes.append("Outcome is FAIL; ensure citizen receives clear rationale.")
            if "Data quality issue" in reason:
                confidence -= 0.15
                needs_human = True
                notes.append("Data quality problem found in citizen profile.")

        if risk_obs:
            band = risk_obs.get("risk_band")
            if band == "HIGH":
                confidence -= 0.12
                notes.append("High risk band indicates potentially sensitive socioeconomic case.")
            elif band == "UNKNOWN":
                confidence -= 0.15
                needs_human = True
                notes.append("Risk computation inconclusive due to invalid input.")

        if prefill_obs and prefill_obs.get("source") != "citizen_db":
            confidence -= 0.1
            needs_human = True
            notes.append("Form prefill incomplete because verified profile is unavailable.")

        if request_context.get("scheme_mismatch"):
            confidence -= 0.12
            needs_human = True
            notes.append("Citizen request mentions a different scheme than selected input.")
        if request_context.get("manual_override_requested"):
            confidence -= 0.1
            needs_human = True
            notes.append("Citizen requested manual exception/appeal; officer review is required.")
        if request_context.get("urgency_flag"):
            confidence -= 0.05
            notes.append("Citizen marked case as urgent; prioritize officer triage if escalated.")
        if request_context.get("insufficient_request_detail"):
            confidence -= 0.05
            notes.append("Citizen request lacks enough detail for fully confident automation.")

        if confidence < 0.65:
            needs_human = True
            notes.append("Overall confidence below escalation threshold.")

        return {
            "confidence": max(0.0, min(1.0, round(confidence, 3))),
            "needs_human": needs_human,
            "reflection_notes": notes or ["Outputs are internally consistent and policy-grounded."],
        }


class PolicyAssistant:
    def __init__(self) -> None:
        ensure_demo_environment()
        self.memory = PersistentVectorMemory(store_path=MEMORY_STORE_PATH)
        self.tools = ToolInterface(DB_PATH, POLICY_DIR)
        self.planner = PlannerAgent(PlannerModule())
        self.retrieval_agent = RetrievalAgent(self.tools)
        self.eligibility_agent = EligibilityAgent(self.tools)
        self.critic_agent = CriticAgent()
        LOG_DIR.mkdir(parents=True, exist_ok=True)

    def _dispatch(
        self,
        agent_name: str,
        action: str,
        action_input: Dict[str, Any],
        observations_by_action: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        if agent_name == "retrieval_agent":
            return self.retrieval_agent.run(action, action_input, observations_by_action)
        if agent_name in ("eligibility_agent", "application_agent", "risk_agent"):
            return self.eligibility_agent.run(action, action_input, observations_by_action)
        return {"error": f"Unknown agent '{agent_name}'."}

    @staticmethod
    def _safe_step(step: Dict[str, Any], citizen_id: str, scheme: str) -> Dict[str, Any]:
        action = str(step.get("action", "unknown"))
        requested_agent = str(step.get("agent", "")).strip()
        thought = str(step.get("thought", "No thought provided."))
        raw_input = step.get("action_input", {})
        action_input = raw_input if isinstance(raw_input, dict) else {}
        default_agent = "retrieval_agent" if action == "retrieve_policy" else "eligibility_agent"

        if action == "retrieve_policy":
            normalized_agent = requested_agent if requested_agent == "retrieval_agent" else "retrieval_agent"
            safe_input = {
                "topic": str(action_input.get("topic", f"{scheme} eligibility policy details")),
                "top_k": int(action_input.get("top_k", 2)),
            }
            return {
                "agent": normalized_agent,
                "thought": thought,
                "action": action,
                "action_input": safe_input,
            }
        if action == "check_eligibility":
            normalized_agent = requested_agent if requested_agent == "eligibility_agent" else "eligibility_agent"
            safe_input = {
                "citizen_id": str(action_input.get("citizen_id", citizen_id)).strip(),
                "scheme": str(action_input.get("scheme", scheme)).strip(),
            }
            return {
                "agent": normalized_agent,
                "thought": thought,
                "action": action,
                "action_input": safe_input,
            }
        if action == "prefill_application":
            normalized_agent = requested_agent if requested_agent == "application_agent" else "application_agent"
            safe_input = {
                "citizen_id": str(action_input.get("citizen_id", citizen_id)).strip(),
                "scheme": str(action_input.get("scheme", scheme)).strip(),
            }
            return {
                "agent": normalized_agent,
                "thought": thought,
                "action": action,
                "action_input": safe_input,
            }
        if action == "risk_calculator":
            normalized_agent = requested_agent if requested_agent == "risk_agent" else "risk_agent"
            safe_input = {
                "annual_income": float(action_input.get("annual_income", 0)),
                "household_size": int(action_input.get("household_size", 1)),
            }
            return {
                "agent": normalized_agent,
                "thought": thought,
                "action": action,
                "action_input": safe_input,
            }
        return {
            "agent": default_agent,
            "thought": thought,
            "action": "check_eligibility",
            "action_input": {"citizen_id": citizen_id, "scheme": scheme},
        }

    @staticmethod
    def _analyze_request(user_query: str, selected_scheme: str) -> Dict[str, Any]:
        query = (user_query or "").lower()
        known_schemes = ["MediAid", "SkillsFutureTopUp", "FamilySupportGrant"]
        mentioned = [s for s in known_schemes if s.lower() in query]
        mismatch = bool(mentioned) and selected_scheme not in mentioned

        manual_override_keywords = ("appeal", "exception", "waive", "waiver", "manual review")
        urgency_keywords = (
            "urgent",
            "emergency",
            "asap",
            "immediately",
            "critical",
            "life threatening",
            "hospital",
            "icu",
            "dying",
            "death",
            "funeral",
            "newborn",
            "newborne",
            "pregnant",
            "eviction",
            "homeless",
            "cannot pay",
            "no food",
            "job loss",
            "lost my job",
            "caregiver",
            "terminal illness",
        )
        urgency_hit_terms = [k for k in urgency_keywords if k in query]
        urgency_score = len(urgency_hit_terms)

        return {
            "mentioned_schemes": mentioned,
            "scheme_mismatch": mismatch,
            "manual_override_requested": any(k in query for k in manual_override_keywords),
            "urgency_flag": urgency_score > 0,
            "urgency_level": "HIGH" if urgency_score >= 2 else ("MEDIUM" if urgency_score == 1 else "LOW"),
            "urgency_terms_matched": urgency_hit_terms,
            "insufficient_request_detail": len(query.split()) < 5,
            "request_text": user_query,
        }

    def process(self, user_query: str, citizen_id: str, scheme: str) -> AgentResult:
        memory_hits = self.memory.retrieve(user_query, top_k=3)
        request_context = self._analyze_request(user_query=user_query, selected_scheme=scheme)
        plan = self.planner.create_plan(user_query=user_query, citizen_id=citizen_id, scheme=scheme)
        logs: List[StepLog] = []
        observations_by_action: Dict[str, Dict[str, Any]] = {}

        for raw_step in plan:
            normalized = self._safe_step(raw_step, citizen_id=citizen_id, scheme=scheme)
            agent_name = normalized["agent"]
            action = normalized["action"]
            thought = normalized["thought"]
            action_input = normalized["action_input"]
            try:
                observation = self._dispatch(agent_name, action, action_input, observations_by_action)
            except Exception as exc:
                observation = {
                    "status": "REVIEW",
                    "eligible": None,
                    "reason": f"Execution guard caught malformed planner step: {exc}",
                }
            observations_by_action[action] = observation
            logs.append(
                StepLog(
                    agent=agent_name,
                    thought=thought,
                    action=action,
                    action_input=action_input,
                    observation=observation,
                )
            )

        critic_out = self.critic_agent.reflect(logs, request_context=request_context)
        confidence = critic_out["confidence"]
        escalate = critic_out["needs_human"]
        escalation_reason = "; ".join(critic_out["reflection_notes"]) if escalate else None

        eligibility = observations_by_action.get("check_eligibility", {})
        prefill = observations_by_action.get("prefill_application", {}).get("prefill", {})
        citizen_profile = eligibility.get("citizen_profile", {})
        citizen_name = citizen_profile.get("name", "Citizen")
        decision_reason = eligibility.get("reason", "No explicit policy reason available.")
        policy_evidence: List[str] = []
        for match in observations_by_action.get("retrieve_policy", {}).get("matches", []):
            policy_evidence.append(f"{match['policy']}: {match['snippet']}")

        request_alignment = (
            "The request appears aligned to the selected scheme."
            if not request_context.get("scheme_mismatch")
            else "Your request appears to reference a different scheme than the one selected."
        )
        urgency_note = ""
        if request_context.get("urgency_flag"):
            urgency_note = (
                " We detected urgency indicators in your case and have prioritized this for faster handling."
                if request_context.get("urgency_level") == "HIGH"
                else " We detected urgency indicators and flagged your case for priority review."
            )

        officer_audit_note = (
            f"Audit rationale -> citizen_request='{user_query}'; selected_scheme='{scheme}'; "
            f"eligibility_status='{eligibility.get('status', 'UNKNOWN')}'; "
            f"policy_reason='{decision_reason}'; request_alignment='{request_alignment}'; "
            f"reflection='{'; '.join(critic_out['reflection_notes'])}'."
        )
        eligibility["officer_audit_note"] = officer_audit_note
        eligibility["request_analysis"] = request_context

        if escalate:
            answer = (
                f"{citizen_name}, I completed a preliminary assessment but cannot auto-finalize this application. "
                f"After checking your selected scheme ({scheme}) and your records, "
                f"this case has been escalated to a human officer. "
                f"Eligibility outcome: {eligibility.get('status', 'REVIEW')} ({decision_reason}). "
                f"Escalation reason: {escalation_reason}. {request_alignment}{urgency_note}"
            )
        else:
            decision = "eligible" if eligibility.get("eligible") else "not eligible"
            answer = (
                f"{citizen_name}, after reviewing your application details and verified records, you are "
                f"{decision} for {scheme}. "
                f"Reason: {decision_reason}. {request_alignment}"
                " I also pre-filled the available application fields."
                f"{urgency_note}"
            )

        case_summary = {
            "citizen_id": citizen_id,
            "scheme": scheme,
            "eligibility": eligibility.get("status"),
            "confidence": confidence,
            "escalated": escalate,
        }
        self.memory.add_case(user_query=user_query, summary=json.dumps(case_summary), metadata=case_summary)

        output = AgentResult(
            answer=answer,
            confidence=confidence,
            escalate_to_human=escalate,
            escalation_reason=escalation_reason,
            policy_evidence=policy_evidence,
            prefilled_application=prefill,
            eligibility_decision=eligibility,
            reasoning_logs=[asdict(log) for log in logs],
            memory_hits=memory_hits,
        )
        self._write_audit(output)
        return output

    def _write_audit(self, result: AgentResult) -> None:
        payload = asdict(result)
        payload["timestamp"] = datetime.utcnow().isoformat()
        payload["pipeline"] = "multi_agent_with_critic"
        with AUDIT_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")


def ensure_demo_environment() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    POLICY_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    policy_files = {
        "MediAid.md": """# MediAid Policy
MediAid supports lower-income residents and persons with disabilities.
Eligibility generally requires annual income below SGD 38,000 or verified disability needs.
Records with missing or contradictory data must be manually reviewed by officers.
Applicants must provide truthful declarations and supporting documents.
""",
        "SkillsFutureTopUp.md": """# SkillsFuture Top-Up Policy
SkillsFutureTopUp provides learning credits for adults.
Applicants should be at least 25 years old and either employed or seeking employment.
Records with missing employment status are not auto-approved and should be escalated.
""",
        "FamilySupportGrant.md": """# Family Support Grant Policy
FamilySupportGrant helps households with low per-capita income.
Indicative threshold: annual household income per person below SGD 12,000.
Household data anomalies should trigger officer review.
""",
    }
    for name, content in policy_files.items():
        path = POLICY_DIR / name
        if not path.exists():
            path.write_text(content, encoding="utf-8")

    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS citizens (
            citizen_id TEXT PRIMARY KEY,
            name TEXT,
            age INTEGER,
            annual_income REAL,
            household_size INTEGER,
            has_disability INTEGER,
            employment_status TEXT
        )
        """
    )
    seed_rows = [
        ("S1234567A", "Alicia Tan", 29, 32000, 2, 0, "employed"),
        ("S2234567B", "Benjamin Lim", 52, 67000, 4, 0, "employed"),
        ("S3234567C", "Cheryl Goh", 41, 28000, 3, 1, "unemployed"),
        ("S4234567D", "Daniel Ong", 22, 12000, 5, 0, "student"),
        ("S5234567E", "Ethan Yeo", 34, 90000, 1, 0, "employed"),
        ("S6234567F", "Fiona Low", 25, 50000, 2, 0, "unemployed"),
        ("S7234567G", "Grace Neo", 35, 38000, 3, 0, "employed"),
        ("S8234567H", "Hari Nair", 45, 36000, 0, 0, "employed"),
        ("S9234567I", "Iris Koh", 30, 30000, 2, 0, None),
        ("S1034567J", "Jun Wei", -1, 24000, 3, 0, "employed"),
    ]
    cur.executemany(
        """
        INSERT OR REPLACE INTO citizens
        (citizen_id, name, age, annual_income, household_size, has_disability, employment_status)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        seed_rows,
    )
    con.commit()
    con.close()
