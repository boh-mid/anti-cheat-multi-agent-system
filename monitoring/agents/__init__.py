"""
Multi-Agent System for Anti-Cheat Monitoring
"""
from .base_agent import BaseAgent
from .coordinator_agent import CoordinatorAgent
from .face_detection_agent import FaceDetectionAgent

# Import optionnels (ne causent pas d'erreur si absents)
try:
    from .gaze_tracking_agent import GazeTrackingAgent
except ImportError:
    GazeTrackingAgent = None
    print("⚠️ GazeTrackingAgent not available")

try:
    from .object_detection_agent import ObjectDetectionAgent
except ImportError:
    ObjectDetectionAgent = None
    print("⚠️ ObjectDetectionAgent not available")

try:
    from .behavior_agent import BehaviorAgent
except ImportError:
    BehaviorAgent = None
    print("⚠️ BehaviorAgent not available")

__all__ = [
    'BaseAgent',
    'FaceDetectionAgent',
    'GazeTrackingAgent',
    'ObjectDetectionAgent',
    'BehaviorAgent',
    'CoordinatorAgent'
]