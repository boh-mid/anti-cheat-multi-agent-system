"""
Base Agent Class
-----------------
Classe de base pour tous les agents du système multi-agents.
Chaque agent hérite de cette classe et implémente sa propre logique d'analyse.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, Any, List
import logging

# Configuration du logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Classe de base abstraite pour tous les agents.

    Chaque agent doit :
    1. Avoir un nom unique
    2. Implémenter la méthode analyze()
    3. Retourner un rapport structuré
    """

    def __init__(self, name: str):
        """
        Initialise l'agent.

        Args:
            name: Nom unique de l'agent (ex: "FaceDetectionAgent")
        """
        self.name = name
        self.is_active = True
        self.reports_count = 0
        logger.info(f"✓ Agent '{self.name}' initialized")

    @abstractmethod
    def analyze(self, frame, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Méthode abstraite - DOIT être implémentée par chaque agent.

        Args:
            frame: Image OpenCV (numpy array)
            context: Informations supplémentaires (session_id, timestamp, etc.)

        Returns:
            Dict contenant:
            {
                "agent_name": str,
                "timestamp": datetime,
                "alert_detected": bool,
                "alert_type": str,
                "confidence": float (0.0 to 1.0),
                "details": str,
                "metadata": dict (données supplémentaires)
            }
        """
        pass

    def create_report(
            self,
            alert_detected: bool,
            alert_type: str,
            confidence: float,
            details: str,
            metadata: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Crée un rapport structuré.

        Args:
            alert_detected: True si une alerte est détectée
            alert_type: Type d'alerte (ex: "MULTIPLE_FACES", "NO_FACE", "OK")
            confidence: Niveau de confiance (0.0 à 1.0)
            details: Description détaillée
            metadata: Données supplémentaires (optionnel)

        Returns:
            Rapport structuré
        """
        self.reports_count += 1

        report = {
            "agent_name": self.name,
            "timestamp": datetime.now().isoformat(),
            "alert_detected": alert_detected,
            "alert_type": alert_type,
            "confidence": round(confidence, 2),
            "details": details,
            "metadata": metadata or {},
            "report_number": self.reports_count
        }

        # Log le rapport
        status = "⚠️ ALERT" if alert_detected else "✓ OK"
        logger.info(f"{status} | {self.name} | {alert_type} | Confidence: {confidence:.2f}")

        return report

    def enable(self):
        """Active l'agent"""
        self.is_active = True
        logger.info(f"Agent '{self.name}' enabled")

    def disable(self):
        """Désactive l'agent"""
        self.is_active = False
        logger.info(f"Agent '{self.name}' disabled")

    def get_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques de l'agent"""
        return {
            "name": self.name,
            "is_active": self.is_active,
            "total_reports": self.reports_count
        }

    def __repr__(self):
        return f"<{self.name} (active={self.is_active}, reports={self.reports_count})>"