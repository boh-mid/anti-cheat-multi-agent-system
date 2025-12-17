"""
Coordinator Agent
-----------------
Agent principal qui coordonne tous les autres agents.

Responsabilités :
1. Recevoir la frame
2. Distribuer aux agents spécialisés
3. Collecter les rapports
4. Agréger les résultats
5. Prendre la décision finale
"""

from typing import Dict, Any, List
from .base_agent import BaseAgent


class CoordinatorAgent:
    """
    Coordinateur du système multi-agents.
    Orchestre tous les agents et agrège leurs résultats.
    """

    def __init__(self, agents: List[BaseAgent] = None):
        """
        Initialise le coordinateur.

        Args:
            agents: Liste d'agents à coordonner
        """
        self.name = "CoordinatorAgent"
        self.agents = agents or []
        self.total_frames_analyzed = 0
        print(f"✓ {self.name} initialized with {len(self.agents)} agents")

    def register_agent(self, agent: BaseAgent):
        """
        Enregistre un nouvel agent.

        Args:
            agent: Instance d'un agent héritant de BaseAgent
        """
        if not isinstance(agent, BaseAgent):
            raise TypeError(f"Agent must inherit from BaseAgent, got {type(agent)}")

        self.agents.append(agent)
        print(f"✓ Agent '{agent.name}' registered with {self.name}")

    def unregister_agent(self, agent_name: str):
        """Retire un agent par son nom"""
        self.agents = [a for a in self.agents if a.name != agent_name]
        print(f"✓ Agent '{agent_name}' unregistered from {self.name}")

    def analyze_frame(self, frame, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Analyse une frame en utilisant tous les agents actifs.

        Args:
            frame: Image OpenCV
            context: Contexte supplémentaire (session_id, etc.)

        Returns:
            Résultat agrégé de tous les agents
        """
        self.total_frames_analyzed += 1
        context = context or {}
        context['frame_number'] = self.total_frames_analyzed

        print(f"\n{'='*60}")
        print(f"🎬 Frame #{self.total_frames_analyzed} - Analyzing with {len(self.agents)} agents")
        print(f"{'='*60}")

        # Phase 1: Collecter les rapports des agents traditionnels
        traditional_reports = []
        llm_agent = None

        for agent in self.agents:
            if agent.is_active:
                # Séparer l'agent LLM des autres
                if agent.name == "LLMReActAgent":
                    llm_agent = agent
                    continue

                try:
                    report = agent.analyze(frame, context)
                    traditional_reports.append(report)
                except Exception as e:
                    print(f"❌ Error in {agent.name}: {e}")
                    traditional_reports.append({
                        "agent_name": agent.name,
                        "alert_detected": True,
                        "alert_type": "AGENT_ERROR",
                        "confidence": 0.0,
                        "details": str(e),
                        "metadata": {}
                    })

        # Phase 2: Si l'agent LLM existe, lui donner les rapports pour analyse ReAct
        all_reports = traditional_reports.copy()

        if llm_agent:
            print(f"\n{'='*60}")
            print(f"🧠 LLM ReAct Analysis")
            print(f"{'='*60}")

            try:
                # Passer les rapports des autres agents au LLM
                llm_context = context.copy()
                llm_context['agent_reports'] = traditional_reports

                llm_report = llm_agent.analyze(frame, llm_context)
                all_reports.append(llm_report)

            except Exception as e:
                print(f"❌ Error in LLM ReAct: {e}")
                all_reports.append({
                    "agent_name": "LLMReActAgent",
                    "alert_detected": True,
                    "alert_type": "LLM_ERROR",
                    "confidence": 0.0,
                    "details": str(e),
                    "metadata": {}
                })

        # Phase 3: Agréger les résultats
        decision = self._make_decision(all_reports, has_llm=(llm_agent is not None))

        print(f"\n{'='*60}")
        print(f"📊 FINAL DECISION: {decision['final_alert_type']} (confidence: {decision['overall_confidence']:.2f})")
        print(f"{'='*60}\n")

        return decision

    def _make_decision(self, reports: List[Dict[str, Any]], has_llm: bool = False) -> Dict[str, Any]:
        """
        Prend une décision finale basée sur tous les rapports.

        Si un agent LLM est présent, sa décision a la priorité.
        Sinon, utilise la stratégie traditionnelle.

        Args:
            reports: Liste des rapports de tous les agents
            has_llm: True si l'agent LLM a fourni une analyse

        Returns:
            Décision finale agrégée
        """
        if not reports:
            return {
                "final_alert_type": "NO_AGENTS",
                "alert_detected": True,
                "overall_confidence": 0.0,
                "details": "No agents available",
                "agent_reports": []
            }

        # Si l'agent LLM a fourni une décision, la prioriser
        llm_report = None
        traditional_reports = []

        for report in reports:
            if report.get('agent_name') == 'LLMReActAgent':
                llm_report = report
            else:
                traditional_reports.append(report)

        # Si LLM présent, utiliser sa décision comme verdict final
        if has_llm and llm_report:
            return {
                "final_alert_type": llm_report.get('alert_type'),
                "alert_detected": llm_report.get('alert_detected'),
                "overall_confidence": llm_report.get('confidence'),
                "details": llm_report.get('details'),
                "summary": f"LLM Analysis: {llm_report.get('alert_type')}",
                "agent_reports": reports,
                "decision_source": "LLM_REACT",
                "llm_metadata": llm_report.get('metadata', {})
            }

        # Sinon, utiliser la stratégie traditionnelle (vote majoritaire)
        alerts_detected = [r for r in traditional_reports if r.get("alert_detected", False)]

        # Calculer la confiance moyenne
        confidences = [r.get("confidence", 0.0) for r in traditional_reports]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        if alerts_detected:
            # Prendre l'alerte avec la plus haute confiance
            primary_alert = max(alerts_detected, key=lambda x: x.get("confidence", 0.0))

            alert_types = [r.get("alert_type") for r in alerts_detected]

            return {
                "final_alert_type": primary_alert.get("alert_type"),
                "alert_detected": True,
                "overall_confidence": avg_confidence,
                "details": primary_alert.get("details"),
                "summary": f"{len(alerts_detected)} alert(s): {', '.join(alert_types)}",
                "agent_reports": reports,
                "alerts_count": len(alerts_detected),
                "decision_source": "TRADITIONAL_VOTE"
            }
        else:
            return {
                "final_alert_type": "ALL_OK",
                "alert_detected": False,
                "overall_confidence": avg_confidence,
                "details": "All agents report normal activity",
                "summary": f"All {len(traditional_reports)} agents report OK",
                "agent_reports": reports,
                "alerts_count": 0,
                "decision_source": "TRADITIONAL_VOTE"
            }

    def get_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques du coordinateur et des agents"""
        return {
            "coordinator": {
                "name": self.name,
                "total_frames_analyzed": self.total_frames_analyzed,
                "registered_agents": len(self.agents)
            },
            "agents": [agent.get_stats() for agent in self.agents]
        }

    def enable_all_agents(self):
        """Active tous les agents"""
        for agent in self.agents:
            agent.enable()
        print(f"✓ All {len(self.agents)} agents enabled")

    def disable_all_agents(self):
        """Désactive tous les agents"""
        for agent in self.agents:
            agent.disable()
        print(f"✓ All {len(self.agents)} agents disabled")

    def __repr__(self):
        agent_names = [a.name for a in self.agents]
        return f"<CoordinatorAgent (agents={agent_names}, frames={self.total_frames_analyzed})>"