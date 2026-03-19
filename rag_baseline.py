from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from policy_assistant import ToolInterface, DB_PATH, POLICY_DIR, _tokenize


@dataclass
class BaselineResult:
    answer: str
    confidence: float
    escalate_to_human: bool
    escalation_reason: Optional[str]
    policy_evidence: List[str]
    eligibility_decision: Dict[str, Any]
    reasoning_logs: List[Dict[str, Any]]


class RAGBaselineAssistant:
    """
    Simple RAG baseline:
    - Retrieves policy snippets
    - Uses shallow lexical heuristics
    - Does not use critic loop or memory
    """

    def __init__(self) -> None:
        self.tools = ToolInterface(DB_PATH, POLICY_DIR)

    @staticmethod
    def _heuristic_decision(query: str, scheme: str) -> Dict[str, Any]:
        q_tokens = set(_tokenize(query))
        if scheme not in ("MediAid", "SkillsFutureTopUp", "FamilySupportGrant"):
            return {
                "status": "REVIEW",
                "eligible": None,
                "reason": "Unknown scheme in baseline.",
            }

        if scheme == "MediAid":
            if {"low", "income"} <= q_tokens or "disability" in q_tokens:
                return {"status": "PASS", "eligible": True, "reason": "Keyword match for likely need."}
            return {"status": "REVIEW", "eligible": None, "reason": "Insufficient cues in free text."}

        if scheme == "SkillsFutureTopUp":
            if "adult" in q_tokens or "employed" in q_tokens:
                return {"status": "PASS", "eligible": True, "reason": "Keyword match for adult/employment."}
            return {"status": "REVIEW", "eligible": None, "reason": "Insufficient cues in free text."}

        # FamilySupportGrant
        if {"family", "support"} & q_tokens:
            return {"status": "PASS", "eligible": True, "reason": "Keyword match for family need."}
        return {"status": "REVIEW", "eligible": None, "reason": "Insufficient cues in free text."}

    def process(self, user_query: str, citizen_id: str, scheme: str) -> BaselineResult:
        policy = self.tools.retrieve_policy(f"{scheme} eligibility criteria", top_k=2)
        decision = self._heuristic_decision(user_query, scheme)

        evidence = [f"{m['policy']}: {m['snippet']}" for m in policy.get("matches", [])]
        escalation = decision["status"] == "REVIEW"
        confidence = 0.52 if not escalation else 0.35

        answer = (
            f"RAG baseline suggests status {decision['status']} for {scheme} based on policy retrieval "
            "and query-level cues."
        )
        return BaselineResult(
            answer=answer,
            confidence=confidence,
            escalate_to_human=escalation,
            escalation_reason=decision["reason"] if escalation else None,
            policy_evidence=evidence,
            eligibility_decision=decision,
            reasoning_logs=[
                {
                    "agent": "baseline_rag",
                    "thought": "Retrieve related policy, then infer from query text only.",
                    "action": "retrieve_policy+heuristic_inference",
                    "action_input": {"query": user_query, "citizen_id": citizen_id, "scheme": scheme},
                    "observation": {
                        "policy_matches": len(policy.get("matches", [])),
                        "decision": decision,
                    },
                }
            ],
        )
