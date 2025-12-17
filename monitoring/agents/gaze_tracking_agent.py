"""
Gaze Tracking Agent
-------------------
Agent spécialisé dans le suivi du regard de l'étudiant.

Détecte :
- Regard vers le haut (lecture de notes au plafond)
- Regard vers le bas (téléphone sur les genoux)
- Regard vers les côtés (autre écran ou personne)
- Regard centré (normal)
"""

import cv2
import numpy as np
from typing import Dict, Any
from .base_agent import BaseAgent


class GazeTrackingAgent(BaseAgent):
    """
    Agent de suivi du regard utilisant la détection des yeux.
    Analyse la position des yeux dans le visage pour déduire la direction du regard.
    """

    def __init__(self):
        super().__init__(name="GazeTrackingAgent")

        # Charger les cascades pour visage et yeux
        try:
            cascade_path = cv2.data.haarcascades
            self.face_cascade = cv2.CascadeClassifier(
                cascade_path + 'haarcascade_frontalface_default.xml'
            )
            self.eye_cascade = cv2.CascadeClassifier(
                cascade_path + 'haarcascade_eye.xml'
            )

            if self.face_cascade.empty() or self.eye_cascade.empty():
                raise Exception("Failed to load cascades")

            print(f"✓ {self.name}: Cascades loaded successfully")

            # Paramètres de détection
            self.face_history = []  # Historique des positions du visage
            self.max_history = 5

        except Exception as e:
            print(f"❌ {self.name}: Error loading cascades: {e}")
            self.face_cascade = None
            self.eye_cascade = None

    def analyze(self, frame, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Analyse la direction du regard.

        Args:
            frame: Image OpenCV (BGR)
            context: Contexte supplémentaire

        Returns:
            Rapport sur la direction du regard
        """
        if not self.is_active:
            return self.create_report(
                alert_detected=False,
                alert_type="AGENT_DISABLED",
                confidence=0.0,
                details="Agent is disabled"
            )

        if self.face_cascade is None or self.eye_cascade is None:
            return self.create_report(
                alert_detected=True,
                alert_type="DETECTION_ERROR",
                confidence=0.0,
                details="Cascades not loaded"
            )

        # Convertir en niveaux de gris
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Détecter les visages
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            return self.create_report(
                alert_detected=True,
                alert_type="NO_FACE_FOR_GAZE",
                confidence=0.7,
                details="Cannot track gaze - no face detected",
                metadata={"num_faces": 0}
            )

        if len(faces) > 1:
            return self.create_report(
                alert_detected=True,
                alert_type="MULTIPLE_FACES_GAZE",
                confidence=0.8,
                details="Cannot track gaze reliably - multiple faces",
                metadata={"num_faces": len(faces)}
            )

        # Analyser le visage unique
        x, y, w, h = faces[0]
        roi_gray = gray[y:y + h, x:x + w]

        # Détecter les yeux dans le visage
        eyes = self.eye_cascade.detectMultiScale(roi_gray)

        if len(eyes) < 2:
            return self.create_report(
                alert_detected=True,
                alert_type="EYES_NOT_VISIBLE",
                confidence=0.75,
                details="Eyes not clearly visible - possible looking away",
                metadata={
                    "eyes_detected": len(eyes),
                    "face_position": self._get_face_position(x, y, w, h, frame)
                }
            )

        # Analyser la position du visage dans le frame
        face_position = self._get_face_position(x, y, w, h, frame)

        # Ajouter à l'historique
        self.face_history.append(face_position)
        if len(self.face_history) > self.max_history:
            self.face_history.pop(0)

        # Analyser la direction du regard
        gaze_analysis = self._analyze_gaze_direction(face_position, eyes, w, h)

        if gaze_analysis["is_suspicious"]:
            return self.create_report(
                alert_detected=True,
                alert_type=gaze_analysis["alert_type"],
                confidence=gaze_analysis["confidence"],
                details=gaze_analysis["details"],
                metadata={
                    "gaze_direction": gaze_analysis["direction"],
                    "face_position": face_position,
                    "eyes_detected": len(eyes)
                }
            )
        else:
            return self.create_report(
                alert_detected=False,
                alert_type="GAZE_CENTERED",
                confidence=0.9,
                details="Student looking at screen - normal behavior",
                metadata={
                    "gaze_direction": "center",
                    "face_position": face_position,
                    "eyes_detected": len(eyes)
                }
            )

    def _get_face_position(self, x, y, w, h, frame) -> str:
        """
        Détermine la position du visage dans le frame.

        Returns:
            "center", "left", "right", "top", "bottom"
        """
        frame_h, frame_w = frame.shape[:2]
        face_center_x = x + w // 2
        face_center_y = y + h // 2

        # Zones : diviser le frame en 3x3 grille
        left_threshold = frame_w * 0.35
        right_threshold = frame_w * 0.65
        top_threshold = frame_h * 0.35
        bottom_threshold = frame_h * 0.65

        if face_center_x < left_threshold:
            return "left"
        elif face_center_x > right_threshold:
            return "right"
        elif face_center_y < top_threshold:
            return "top"
        elif face_center_y > bottom_threshold:
            return "bottom"
        else:
            return "center"

    def _analyze_gaze_direction(self, face_position: str, eyes, face_w: int, face_h: int) -> Dict[str, Any]:
        """
        Analyse la direction du regard basé sur la position du visage.

        Returns:
            Dictionnaire avec analyse complète
        """
        # Si le visage n'est pas centré, c'est suspect
        if face_position == "left":
            return {
                "is_suspicious": True,
                "alert_type": "LOOKING_LEFT",
                "confidence": 0.8,
                "details": "Student looking to the left - possible other screen or person",
                "direction": "left"
            }
        elif face_position == "right":
            return {
                "is_suspicious": True,
                "alert_type": "LOOKING_RIGHT",
                "confidence": 0.8,
                "details": "Student looking to the right - possible other screen or person",
                "direction": "right"
            }
        elif face_position == "top":
            return {
                "is_suspicious": True,
                "alert_type": "LOOKING_UP",
                "confidence": 0.75,
                "details": "Student looking up - possible notes on wall/ceiling",
                "direction": "up"
            }
        elif face_position == "bottom":
            return {
                "is_suspicious": True,
                "alert_type": "LOOKING_DOWN",
                "confidence": 0.85,
                "details": "Student looking down - possible phone or notes on desk",
                "direction": "down"
            }
        else:
            return {
                "is_suspicious": False,
                "alert_type": "GAZE_OK",
                "confidence": 0.9,
                "details": "Gaze centered on screen",
                "direction": "center"
            }