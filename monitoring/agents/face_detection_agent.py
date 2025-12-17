"""
Face Detection Agent
--------------------
Agent spécialisé dans la détection de visages.

Détecte :
- Aucun visage (étudiant absent ou caché)
- Un visage (normal)
- Plusieurs visages (triche potentielle)
"""

import cv2
import numpy as np
from typing import Dict, Any
from .base_agent import BaseAgent


class FaceDetectionAgent(BaseAgent):
    """
    Agent de détection de visages utilisant Haar Cascades d'OpenCV.
    """

    def __init__(self):
        super().__init__(name="FaceDetectionAgent")

        # Charger le classifieur Haar Cascade pour les visages
        # Ce fichier est inclus avec OpenCV
        try:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)

            if self.face_cascade.empty():
                raise Exception("Failed to load face cascade")

            self.logger_info("Face cascade loaded successfully")
        except Exception as e:
            self.logger_error(f"Error loading face cascade: {e}")
            self.face_cascade = None

    def analyze(self, frame, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Analyse la frame pour détecter les visages.

        Args:
            frame: Image OpenCV (BGR)
            context: Contexte supplémentaire

        Returns:
            Rapport avec nombre de visages détectés
        """
        if not self.is_active:
            return self.create_report(
                alert_detected=False,
                alert_type="AGENT_DISABLED",
                confidence=0.0,
                details="Agent is disabled"
            )

        if self.face_cascade is None:
            return self.create_report(
                alert_detected=True,
                alert_type="DETECTION_ERROR",
                confidence=0.0,
                details="Face cascade not loaded"
            )

        # Convertir en niveaux de gris pour la détection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Détecter les visages
        # Parameters:
        # - scaleFactor: Réduit la taille de l'image à chaque échelle
        # - minNeighbors: Nombre de voisins requis pour garder une détection
        # - minSize: Taille minimale du visage
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        num_faces = len(faces)

        # Analyser le résultat
        if num_faces == 0:
            # Aucun visage détecté
            return self.create_report(
                alert_detected=True,
                alert_type="NO_FACE_DETECTED",
                confidence=0.9,
                details="No face detected - student may be absent or camera blocked",
                metadata={
                    "num_faces": 0,
                    "frame_brightness": float(np.mean(gray))
                }
            )

        elif num_faces == 1:
            # Un seul visage - situation normale
            x, y, w, h = faces[0]
            return self.create_report(
                alert_detected=False,
                alert_type="SINGLE_FACE_OK",
                confidence=0.95,
                details="Single face detected - normal situation",
                metadata={
                    "num_faces": 1,
                    "face_position": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
                    "face_area_ratio": float((w * h) / (frame.shape[0] * frame.shape[1]))
                }
            )

        else:
            # Plusieurs visages - triche potentielle
            face_positions = [
                {"x": int(x), "y": int(y), "width": int(w), "height": int(h)}
                for (x, y, w, h) in faces
            ]

            return self.create_report(
                alert_detected=True,
                alert_type="MULTIPLE_FACES_DETECTED",
                confidence=0.85,
                details=f"Multiple faces detected ({num_faces}) - potential cheating",
                metadata={
                    "num_faces": num_faces,
                    "face_positions": face_positions
                }
            )

    def logger_info(self, message: str):
        """Helper pour logger info"""
        print(f"[INFO] {self.name}: {message}")

    def logger_error(self, message: str):
        """Helper pour logger erreurs"""
        print(f"[ERROR] {self.name}: {message}")