"""
AI Engine - Multi-Agent System
-------------------------------
Point d'entrée pour le système multi-agents.
Initialise et coordonne tous les agents.
"""

from .agents.coordinator_agent import CoordinatorAgent
from .agents.face_detection_agent import FaceDetectionAgent
from .agents.gaze_tracking_agent import GazeTrackingAgent
from .agents.object_detection_agent import ObjectDetectionAgent
from .agents.behavior_agent import BehaviorAgent
from .agents.llm_react_agent import LLMReActAgent


class AIProctor:
    """
    Classe principale qui encapsule le système multi-agents.
    Compatible avec l'ancienne interface pour une migration facile.
    """

    def __init__(self):
        """
        Initialise le système multi-agents avec tous les agents disponibles.
        """
        print("\n" + "="*60)
        print("🚀 Initializing Multi-Agent Anti-Cheat System")
        print("="*60)

        # Créer le coordinateur
        self.coordinator = CoordinatorAgent()

        # Créer et enregistrer les agents
        self._initialize_agents()

        print("="*60)
        print("✅ Multi-Agent System Ready!")
        print(f"   Total agents: {len(self.coordinator.agents)}")
        print("="*60 + "\n")

    def _initialize_agents(self):
        """
        Initialise et enregistre tous les agents disponibles.
        Pour ajouter un nouvel agent :
        1. Créez la classe de l'agent dans agents/
        2. Importez-la en haut de ce fichier
        3. Ajoutez-la ici
        """
        # Agent 1: Détection de visages
        try:
            face_agent = FaceDetectionAgent()
            self.coordinator.register_agent(face_agent)
        except Exception as e:
            print(f"❌ Failed to initialize FaceDetectionAgent: {e}")

        # Agent 2: Suivi du regard
        try:
            gaze_agent = GazeTrackingAgent()
            self.coordinator.register_agent(gaze_agent)
        except Exception as e:
            print(f"❌ Failed to initialize GazeTrackingAgent: {e}")
            print("   → Make sure gaze_tracking_agent.py exists in monitoring/agents/")

        # Agent 3 : Détection d'objets suspects
        try:
            object_agent = ObjectDetectionAgent()
            self.coordinator.register_agent(object_agent)
        except Exception as e:
            print(f"❌ Failed to initialize ObjectDetectionAgent: {e}")
            print("   → Make sure object_detection_agent.py exists in monitoring/agents/")

        # Agent 4 : Analyse comportementale
        try:
            behavior_agent = BehaviorAgent(history_size=10)
            self.coordinator.register_agent(behavior_agent)
        except Exception as e:
            print(f"❌ Failed to initialize BehaviorAgent: {e}")
            print("   → Make sure behavior_agent.py exists in monitoring/agents/")


        # Agent 5: LLM ReAct (Groq uniquement)
        try:
            import os
            api_key = os.getenv('GROQ_API_KEY')

            if api_key:
                llm_agent = LLMReActAgent(api_key=api_key)
                self.coordinator.register_agent(llm_agent)
                print("✅ LLM ReAct Agent (Groq) registered successfully")
            else:
                print("⚠️ GROQ_API_KEY not found. LLM agent will not be initialized.")
                print("   → Set environment variable: export GROQ_API_KEY=your_key")

        except Exception as e:
            print(f"❌ Failed to initialize LLMReActAgent: {e}")
            print("   → Make sure groq package is installed: pip install groq")

    def analyze_frame(self, frame):
        """
        Analyse une frame avec le système multi-agents.

        Args:
            frame: Image OpenCV (numpy array BGR)

        Returns:
            Dict compatible avec l'ancienne API:
            {
                "cheating_detected": bool,
                "reason": str
            }
        """
        # Analyser avec tous les agents via le coordinateur
        result = self.coordinator.analyze_frame(frame)

        # Convertir au format de l'ancienne API pour compatibilité
        return {
            "cheating_detected": result.get("alert_detected", False),
            "reason": result.get("details", "No details available"),
            # Garder aussi les données complètes pour usage avancé
            "_full_report": result
        }

    def get_full_report(self, frame):
        """
        Version avancée qui retourne le rapport complet.

         Args:
            frame: Image OpenCV

         Returns:
            Rapport complet avec tous les détails des agents
        """
        return self.coordinator.analyze_frame(frame)

    def get_stats(self):
        """Retourne les statistiques du système"""
        return self.coordinator.get_stats()

    def enable_agent(self, agent_name: str):
        """Active un agent spécifique"""
        for agent in self.coordinator.agents:
            if agent.name == agent_name:
                agent.enable()
                return True
        return False

    def disable_agent(self, agent_name: str):
        """Désactive un agent spécifique"""
        for agent in self.coordinator.agents:
            if agent.name == agent_name:
                agent.disable()
                return True
        return False

    def list_agents(self):
        """Liste tous les agents disponibles"""
        return [
            {
                "name": agent.name,
                "active": agent.is_active,
                "reports": agent.reports_count
            }
            for agent in self.coordinator.agents
        ]