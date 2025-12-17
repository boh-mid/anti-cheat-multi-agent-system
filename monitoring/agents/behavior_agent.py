"""
Behavior Analysis Agent
-----------------------
Agent spécialisé dans l'analyse des comportements suspects.

Détecte :
- Absence prolongée (pas de visage pendant longtemps)
- Mouvements brusques répétés
- Changements soudains de luminosité (quelqu'un passe devant)
- Posture suspecte
"""

import cv2
import numpy as np
from typing import Dict, Any, List
from collections import deque
from .base_agent import BaseAgent


class BehaviorAgent(BaseAgent):
    """
    Agent d'analyse comportementale.
    Analyse les patterns de comportement sur plusieurs frames.
    """

    def __init__(self, history_size: int = 10):
        super().__init__(name="BehaviorAgent")

        # Historique pour analyser les tendances
        self.history_size = history_size
        self.brightness_history = deque(maxlen=history_size)
        self.motion_history = deque(maxlen=history_size)
        self.face_presence_history = deque(maxlen=history_size)

        # Seuils
        self.brightness_change_threshold = 30  # Changement de luminosité suspect
        self.absence_threshold = 5  # Nombre de frames sans visage = suspect
        self.high_motion_threshold = 0.3

        # Frame précédente pour détection de mouvement
        self.prev_frame = None

        print(f"✓ {self.name}: Initialized with history_size={history_size}")

    def analyze(self, frame, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Analyse le comportement de l'étudiant sur plusieurs frames.

        Args:
            frame: Image OpenCV (BGR)
            context: Contexte supplémentaire (peut contenir face_detected: bool)

        Returns:
            Rapport comportemental
        """
        if not self.is_active:
            return self.create_report(
                alert_detected=False,
                alert_type="AGENT_DISABLED",
                confidence=0.0,
                details="Agent is disabled"
            )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Analyser la luminosité
        brightness = float(np.mean(gray))
        self.brightness_history.append(brightness)

        # 2. Détecter le mouvement
        motion_score = self._calculate_motion(gray)
        self.motion_history.append(motion_score)

        # 3. Vérifier la présence de visage (du contexte ou détection simple)
        face_detected = self._detect_face_simple(gray)
        self.face_presence_history.append(face_detected)

        # Mettre à jour la frame précédente
        self.prev_frame = gray.copy()

        # Analyser les patterns
        analysis = self._analyze_patterns()

        if analysis["is_suspicious"]:
            return self.create_report(
                alert_detected=True,
                alert_type=analysis["alert_type"],
                confidence=analysis["confidence"],
                details=analysis["details"],
                metadata=analysis["metadata"]
            )
        else:
            return self.create_report(
                alert_detected=False,
                alert_type="BEHAVIOR_NORMAL",
                confidence=0.9,
                details="Normal behavior pattern detected",
                metadata={
                    "avg_brightness": float(np.mean(list(self.brightness_history))),
                    "avg_motion": float(np.mean(list(self.motion_history))),
                    "face_presence_rate": float(sum(self.face_presence_history) / len(
                        self.face_presence_history)) if self.face_presence_history else 0.0
                }
            )

    def _calculate_motion(self, gray_frame) -> float:
        """
        Calcule le niveau de mouvement entre frames.

        Returns:
            Score de mouvement (0.0 à 1.0)
        """
        if self.prev_frame is None:
            return 0.0

        # Différence absolue entre frames
        frame_diff = cv2.absdiff(self.prev_frame, gray_frame)

        # Seuil pour éliminer le bruit
        _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)

        # Calculer le pourcentage de pixels qui ont changé
        motion_pixels = np.sum(thresh > 0)
        total_pixels = thresh.size
        motion_score = motion_pixels / total_pixels

        return float(motion_score)

    def _detect_face_simple(self, gray_frame) -> bool:
        """
        Détection simple de visage (basée sur contraste).
        Alternative rapide si on n'a pas accès aux autres agents.

        Returns:
            True si un visage est probablement présent
        """
        # Vérifier si le centre de l'image a un contraste élevé
        # (typique d'un visage)
        h, w = gray_frame.shape
        center_region = gray_frame[h // 4:3 * h // 4, w // 4:3 * w // 4]

        contrast = float(np.std(center_region))
        brightness = float(np.mean(center_region))

        # Heuristique simple : visage = contraste moyen + luminosité moyenne
        return contrast > 30 and 50 < brightness < 200

    def _analyze_patterns(self) -> Dict[str, Any]:
        """
        Analyse les patterns de comportement sur l'historique.

        Returns:
            Dictionnaire avec analyse et alertes
        """
        if len(self.brightness_history) < 3:
            # Pas assez d'historique
            return {
                "is_suspicious": False,
                "alert_type": "INSUFFICIENT_DATA",
                "confidence": 0.0,
                "details": "Building behavior history...",
                "metadata": {}
            }

        # 1. Vérifier les absences prolongées
        faces_detected = sum(self.face_presence_history)
        total_frames = len(self.face_presence_history)
        presence_rate = faces_detected / total_frames if total_frames > 0 else 0

        if presence_rate < 0.3:  # Moins de 30% de présence
            return {
                "is_suspicious": True,
                "alert_type": "PROLONGED_ABSENCE",
                "confidence": 0.85,
                "details": f"Student absent or hidden for extended period (presence: {presence_rate * 100:.0f}%)",
                "metadata": {
                    "presence_rate": presence_rate,
                    "frames_analyzed": total_frames
                }
            }

        # 2. Vérifier les changements brusques de luminosité
        if len(self.brightness_history) >= 2:
            brightness_changes = [
                abs(self.brightness_history[i] - self.brightness_history[i - 1])
                for i in range(1, len(self.brightness_history))
            ]
            max_change = max(brightness_changes) if brightness_changes else 0

            if max_change > self.brightness_change_threshold:
                return {
                    "is_suspicious": True,
                    "alert_type": "SUDDEN_BRIGHTNESS_CHANGE",
                    "confidence": 0.7,
                    "details": f"Sudden brightness change detected - possible person passing (change: {max_change:.0f})",
                    "metadata": {
                        "brightness_change": float(max_change),
                        "avg_brightness": float(np.mean(list(self.brightness_history)))
                    }
                }

        # 3. Vérifier les mouvements excessifs répétés
        recent_motion = list(self.motion_history)[-5:]  # 5 dernières frames
        high_motion_count = sum(1 for m in recent_motion if m > self.high_motion_threshold)

        if high_motion_count >= 4:  # 4 sur 5 frames avec mouvement élevé
            avg_motion = float(np.mean(recent_motion))
            return {
                "is_suspicious": True,
                "alert_type": "EXCESSIVE_MOVEMENT",
                "confidence": 0.75,
                "details": f"Repeated excessive movement detected (avg motion: {avg_motion:.2f})",
                "metadata": {
                    "avg_motion": avg_motion,
                    "high_motion_frames": high_motion_count
                }
            }

        # 4. Tout semble normal
        return {
            "is_suspicious": False,
            "alert_type": "BEHAVIOR_OK",
            "confidence": 0.9,
            "details": "Normal behavior pattern",
            "metadata": {
                "presence_rate": presence_rate,
                "avg_motion": float(np.mean(list(self.motion_history))) if self.motion_history else 0.0,
                "avg_brightness": float(np.mean(list(self.brightness_history)))
            }
        }

    def reset_history(self):
        """Réinitialise l'historique (utile entre sessions)"""
        self.brightness_history.clear()
        self.motion_history.clear()
        self.face_presence_history.clear()
        self.prev_frame = None
        print(f"✓ {self.name}: History reset")