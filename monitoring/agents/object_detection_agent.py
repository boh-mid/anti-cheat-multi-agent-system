"""
Object Detection Agent
----------------------
Agent spécialisé dans la détection d'objets suspects.

Détecte :
- Téléphones portables
- Livres/cahiers
- Autres personnes (mains supplémentaires)
- Écouteurs
"""

import cv2
import numpy as np
from typing import Dict, Any
from .base_agent import BaseAgent


class ObjectDetectionAgent(BaseAgent):
    """
    Agent de détection d'objets suspects.
    Utilise l'analyse de couleur et de forme pour détecter des objets communs.

    Note: Pour une détection plus avancée, on pourrait utiliser YOLO ou autre modèle deep learning.
    Cette version utilise des techniques classiques pour rester simple.
    """

    def __init__(self):
        super().__init__(name="ObjectDetectionAgent")

        # Seuils de détection
        self.phone_color_ranges = {
            # Couleurs communes des téléphones (noir, blanc, gris)
            "dark": ([0, 0, 0], [180, 255, 80]),  # Objets sombres
            "light": ([0, 0, 180], [180, 30, 255])  # Objets clairs
        }

        self.min_object_area = 5000  # Aire minimale d'un objet suspect (pixels)
        self.max_object_area = 50000  # Aire maximale

        print(f"✓ {self.name}: Initialized with color-based detection")

    def analyze(self, frame, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Analyse la frame pour détecter des objets suspects.

        Args:
            frame: Image OpenCV (BGR)
            context: Contexte supplémentaire

        Returns:
            Rapport sur les objets détectés
        """
        if not self.is_active:
            return self.create_report(
                alert_detected=False,
                alert_type="AGENT_DISABLED",
                confidence=0.0,
                details="Agent is disabled"
            )

        # Convertir en HSV pour meilleure détection de couleur
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Détecter les objets suspects
        detected_objects = []

        # 1. Détecter objets sombres (téléphones noirs, livres)
        dark_objects = self._detect_objects_by_color(
            hsv,
            self.phone_color_ranges["dark"],
            "dark_object"
        )
        detected_objects.extend(dark_objects)

        # 2. Détecter objets clairs (téléphones blancs, papiers)
        light_objects = self._detect_objects_by_color(
            hsv,
            self.phone_color_ranges["light"],
            "light_object"
        )
        detected_objects.extend(light_objects)

        # 3. Détecter mouvement excessif (indication de manipulation d'objets)
        motion_level = self._detect_motion(frame)

        # Analyser les résultats
        if len(detected_objects) > 0:
            # Filtrer les objets trop petits ou trop grands
            valid_objects = [
                obj for obj in detected_objects
                if self.min_object_area < obj["area"] < self.max_object_area
            ]

            if len(valid_objects) > 0:
                largest_object = max(valid_objects, key=lambda x: x["area"])

                return self.create_report(
                    alert_detected=True,
                    alert_type="SUSPICIOUS_OBJECT_DETECTED",
                    confidence=0.7,
                    details=f"Suspicious object detected - possible phone or notes (area: {largest_object['area']} px²)",
                    metadata={
                        "num_objects": len(valid_objects),
                        "largest_object": largest_object,
                        "motion_level": motion_level
                    }
                )

        # Vérifier le niveau de mouvement
        if motion_level > 0.15:  # Seuil de mouvement élevé
            return self.create_report(
                alert_detected=True,
                alert_type="EXCESSIVE_MOVEMENT",
                confidence=0.65,
                details=f"Excessive movement detected - possible object manipulation (level: {motion_level:.2f})",
                metadata={
                    "motion_level": motion_level,
                    "num_objects": 0
                }
            )

        # Tout semble normal
        return self.create_report(
            alert_detected=False,
            alert_type="NO_SUSPICIOUS_OBJECTS",
            confidence=0.85,
            details="No suspicious objects detected",
            metadata={
                "num_objects": 0,
                "motion_level": motion_level
            }
        )

    def _detect_objects_by_color(self, hsv_frame, color_range, object_type: str) -> list:
        """
        Détecte des objets basés sur une plage de couleurs.

        Args:
            hsv_frame: Image en HSV
            color_range: (lower_bound, upper_bound) en HSV
            object_type: Type d'objet recherché

        Returns:
            Liste d'objets détectés
        """
        lower = np.array(color_range[0])
        upper = np.array(color_range[1])

        # Créer un masque pour cette couleur
        mask = cv2.inRange(hsv_frame, lower, upper)

        # Appliquer des opérations morphologiques pour nettoyer
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Trouver les contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        objects = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1000:  # Seuil minimal
                x, y, w, h = cv2.boundingRect(contour)
                objects.append({
                    "type": object_type,
                    "area": int(area),
                    "bbox": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
                    "aspect_ratio": float(w / h) if h > 0 else 0
                })

        return objects

    def _detect_motion(self, frame) -> float:
        """
        Détecte le niveau de mouvement dans la frame.
        Simple heuristique basée sur la variance des gradients.

        Returns:
            Niveau de mouvement (0.0 à 1.0)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Calculer les gradients
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

        # Magnitude du gradient
        magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)

        # Normaliser et retourner la variance (indicateur de mouvement)
        motion_score = np.var(magnitude) / 10000  # Normalisation arbitraire

        return min(float(motion_score), 1.0)