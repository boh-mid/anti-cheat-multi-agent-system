"""
LLM ReAct Agent - Groq Version (FREE)
--------------------------------------
Agent intelligent utilisant Groq API (gratuite) avec le pattern ReAct.
Groq offre des inférences ultra-rapides avec Llama 3.1 gratuitement.

API gratuite: https://console.groq.com
"""

import json
import os
from typing import Dict, Any, List
from datetime import datetime
from .base_agent import BaseAgent

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False
    print("⚠️ groq package not installed. Run: pip install groq")


class LLMReActAgent(BaseAgent):
    """
    Agent LLM utilisant Groq API (gratuite) avec le pattern ReAct.
    """

    def __init__(self, api_key: str = None):
        super().__init__(name="LLMReActAgent")

        # Clé API Groq (gratuite sur https://console.groq.com)
        self.api_key = api_key or os.getenv('GROQ_API_KEY')

        if not self.api_key:
            print(f"⚠️ {self.name}: No API key provided. Get free key at https://console.groq.com")
            self.client = None
        elif not GROQ_AVAILABLE:
            print(f"⚠️ {self.name}: groq package not available. Run: pip install groq")
            self.client = None
        else:
            self.client = Groq(api_key=self.api_key)
            print(f"✓ {self.name}: Initialized with Groq API (FREE)")

        # Configuration
        self.model = "llama-3.3-70b-versatile"  # Meilleur modèle gratuit
        self.max_tokens = 1500
        self.temperature = 0.3

        # Historique des décisions
        self.decision_history = []

        print(f"✓ Using model: {self.model}")

    def analyze(self, frame, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Analyse avec ReAct loop utilisant Groq.
        """
        if not self.is_active:
            return self.create_report(
                alert_detected=False,
                alert_type="AGENT_DISABLED",
                confidence=0.0,
                details="Agent is disabled"
            )

        if not self.client:
            return self.create_report(
                alert_detected=True,
                alert_type="LLM_NOT_CONFIGURED",
                confidence=0.0,
                details="Groq API not configured. Get free key at https://console.groq.com"
            )

        # Récupérer les rapports des autres agents
        context = context or {}
        agent_reports = context.get('agent_reports', [])

        if not agent_reports:
            return self.create_report(
                alert_detected=False,
                alert_type="NO_AGENT_DATA",
                confidence=0.0,
                details="No other agent reports available"
            )

        # ReAct Loop
        try:
            # 1. THOUGHT
            thought = self._think(agent_reports)

            # 2. ACTION - Appeler Groq
            decision = self._act(agent_reports, thought)

            # 3. OBSERVATION
            final_report = self._observe(decision, agent_reports)

            # Sauvegarder
            self.decision_history.append({
                'timestamp': datetime.now().isoformat(),
                'thought': thought,
                'decision': decision,
                'result': final_report
            })

            return final_report

        except Exception as e:
            print(f"❌ {self.name}: ReAct error: {e}")
            return self.create_report(
                alert_detected=True,
                alert_type="LLM_ERROR",
                confidence=0.0,
                details=f"Error: {str(e)}"
            )

    def _think(self, agent_reports: List[Dict]) -> str:
        """Phase THOUGHT"""
        alerts_detected = [r for r in agent_reports if r.get('alert_detected')]
        alert_count = len(alerts_detected)

        if alert_count == 0:
            thought = "No alerts. Situation normal."
        elif alert_count == 1:
            thought = f"One alert: {alerts_detected[0].get('alert_type')}. Evaluating severity."
        else:
            types = [r.get('alert_type') for r in alerts_detected]
            thought = f"Multiple alerts: {', '.join(types)}. Possible cheating."

        print(f"💭 THOUGHT: {thought}")
        return thought

    def _act(self, agent_reports: List[Dict], thought: str) -> Dict[str, Any]:
        """Phase ACTION - Appel Groq API"""
        prompt = self._build_react_prompt(agent_reports, thought)

        print(f"🤖 ACTION: Querying Groq (Llama 3.3)...")

        try:
            # Appel Groq API (gratuit)
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert anti-cheating AI supervisor. Respond only with valid JSON, no markdown."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                top_p=1,
                stream=False,
                stop=None
            )

            # Extraire la réponse
            content = completion.choices[0].message.content

            # Parser JSON
            decision = self._parse_llm_response(content)

            print(f"✓ ACTION: Decision received (took {completion.usage.total_tokens} tokens)")
            return decision

        except Exception as e:
            print(f"❌ ACTION: Groq API error: {e}")
            raise

    def _observe(self, decision: Dict[str, Any], agent_reports: List[Dict]) -> Dict[str, Any]:
        """Phase OBSERVATION"""
        is_cheating = decision.get('is_cheating', False)
        confidence = decision.get('confidence', 0.5)
        reasoning = decision.get('reasoning', 'No reasoning')
        severity = decision.get('severity', 'low')

        print(f"👁️ OBSERVATION: Cheating={is_cheating}, Confidence={confidence:.2f}, Severity={severity}")

        alert_type_map = {
            'critical': 'CRITICAL_CHEATING_DETECTED',
            'high': 'HIGH_PROBABILITY_CHEATING',
            'medium': 'SUSPICIOUS_BEHAVIOR',
            'low': 'MINOR_IRREGULARITY',
            'none': 'NO_CHEATING_DETECTED'
        }

        alert_type = alert_type_map.get(severity, 'UNKNOWN')

        return self.create_report(
            alert_detected=is_cheating,
            alert_type=alert_type,
            confidence=confidence,
            details=reasoning,
            metadata={
                'llm_model': self.model,
                'llm_provider': 'Groq (FREE)',
                'severity': severity,
                'analyzed_agents': len(agent_reports),
                'alerts_from_agents': len([r for r in agent_reports if r.get('alert_detected')]),
                'recommended_action': decision.get('recommended_action', 'monitor')
            }
        )

    def _build_react_prompt(self, agent_reports: List[Dict], thought: str) -> str:
        """Construit le prompt ReAct optimisé pour Llama"""
        agents_summary = []
        for report in agent_reports:
            agents_summary.append({
                'agent': report.get('agent_name', 'Unknown'),
                'alert': report.get('alert_detected', False),
                'type': report.get('alert_type', 'N/A'),
                'confidence': report.get('confidence', 0.0),
                'details': report.get('details', '')
            })

        prompt = f"""You are an expert anti-cheating AI analyzing exam monitoring data.

CURRENT SITUATION:
{thought}

AGENT REPORTS:
{json.dumps(agents_summary, indent=2)}

TASK: Analyze using ReAct pattern and respond with ONLY valid JSON (no markdown, no backticks):

{{
    "is_cheating": true or false,
    "confidence": number between 0.0 and 1.0,
    "severity": "none" or "low" or "medium" or "high" or "critical",
    "reasoning": "your detailed reasoning in 2-3 sentences",
    "recommended_action": "monitor" or "warn" or "flag" or "investigate"
}}

GUIDELINES:
- Single minor alert = likely false positive (severity: low/none)
- Multiple correlated alerts = serious concern (severity: medium/high)
- Be fair but vigilant
- Confidence reflects certainty

Respond with JSON only:"""

        return prompt

    def _parse_llm_response(self, response_text: str) -> Dict[str, Any]:
        """Parse la réponse JSON du LLM"""
        response_text = response_text.strip()

        # Enlever markdown si présent
        if '```' in response_text:
            start = response_text.find('{')
            end = response_text.rfind('}') + 1
            if start != -1 and end > start:
                response_text = response_text[start:end]

        try:
            decision = json.loads(response_text)

            # Validation
            required_keys = ['is_cheating', 'confidence', 'severity', 'reasoning']
            for key in required_keys:
                if key not in decision:
                    raise ValueError(f"Missing key: {key}")

            # Normaliser confidence
            decision['confidence'] = max(0.0, min(1.0, float(decision['confidence'])))

            return decision

        except (json.JSONDecodeError, ValueError) as e:
            print(f"⚠️ Failed to parse: {e}")
            print(f"Response: {response_text[:200]}")

            # Fallback conservateur
            return {
                'is_cheating': True,
                'confidence': 0.5,
                'severity': 'medium',
                'reasoning': 'Unable to parse LLM response. Flagging for manual review.',
                'recommended_action': 'investigate'
            }

    def get_decision_history(self, limit: int = 10) -> List[Dict]:
        """Historique des décisions"""
        return self.decision_history[-limit:]

    def export_insights(self) -> Dict[str, Any]:
        """Statistiques des décisions"""
        if not self.decision_history:
            return {'total_decisions': 0}

        total = len(self.decision_history)
        cheating = sum(1 for d in self.decision_history
                      if d['decision'].get('is_cheating'))

        severities = [d['decision'].get('severity') for d in self.decision_history]
        avg_conf = sum(d['decision'].get('confidence', 0)
                      for d in self.decision_history) / total

        return {
            'total_decisions': total,
            'cheating_detected': cheating,
            'cheating_rate': cheating / total if total > 0 else 0,
            'avg_confidence': avg_conf,
            'severity_distribution': {
                'critical': severities.count('critical'),
                'high': severities.count('high'),
                'medium': severities.count('medium'),
                'low': severities.count('low'),
                'none': severities.count('none')
            },
            'model': self.model,
            'provider': 'Groq (FREE)'
        }