from django.shortcuts import render
from django.http import HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.base import ContentFile
import numpy as np
import cv2
import uuid
import json

from .models import ExamSession, Alert
from .ai_engine import AIProctor

# -------------------------------
# Init AI Engine
# -------------------------------
try:
    ai = AIProctor()
except Exception as e:
    print(f"❌ Error initializing AI Engine: {e}")
    ai = None


# -------------------------------
# Home
# -------------------------------
def home(request):
    return HttpResponse("Multi-Agent Anti-Cheat System is running.")


# -------------------------------
# Camera page
# -------------------------------
def camera_view(request):
    """
    Render the enhanced camera page with multi-agent display.
    """
    return render(request, "monitoring/camera.html")


# -------------------------------
# Analyze frame with multi-agents
# -------------------------------
@csrf_exempt
def analyze_frame(request):
    """
    Accept multipart/form-data with key 'frame' (image/jpeg) and optional 'session_id'.
    Returns JSON with full multi-agent report.
    """
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=400)

    if 'frame' not in request.FILES:
        return JsonResponse({"error": "no frame provided"}, status=400)

    img_bytes = request.FILES['frame'].read()

    # Decode to OpenCV image
    nparr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        return JsonResponse({"error": "invalid image"}, status=400)

    alerts = []

    # Use AIProctor multi-agent system if available
    if ai:
        try:
            # Get full report from multi-agent system
            full_report = ai.get_full_report(frame)

            # Format for compatibility with old API
            alert_obj = {
                "type": full_report.get("final_alert_type", "UNKNOWN"),
                "reason": full_report.get("details", "No details"),
                "_full_report": full_report  # Include full report for enhanced UI
            }
            alerts.append(alert_obj)

        except Exception as e:
            print(f"❌ AI Error: {e}")
            alerts.append({
                "type": "AI_ERROR",
                "reason": str(e)
            })
    else:
        # Simple fallback detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if np.mean(gray) < 10:
            alerts.append({
                "type": "NO_FACE_DETECTED_SIMPLE",
                "reason": "Low brightness detected"
            })
        else:
            alerts.append({
                "type": "OK_SIMPLE",
                "reason": "Simple detection - all good"
            })

    # Save alerts if session_id is provided
    session_id = request.POST.get("session_id")
    if session_id and alerts:
        try:
            session = ExamSession.objects.get(id=session_id)

            # Save alerts to database
            for alert_obj in alerts:
                # Check if this is a real alert (not just OK status)
                alert_type = alert_obj.get("type", "UNKNOWN")

                # Get full report if available
                full_report = alert_obj.get("_full_report", {})
                is_real_alert = full_report.get("alert_detected", False)

                # Only save real alerts, not routine OK checks
                if is_real_alert or "ERROR" in alert_type:
                    alert = Alert(
                        session=session,
                        alert_type=alert_type,
                        details=alert_obj.get("reason", "")
                    )

                    # Save image
                    _, img_encoded = cv2.imencode('.jpg', frame)
                    fname = f"{session_id}_{alert_type}_{uuid.uuid4().hex[:6]}.jpg"
                    alert.image.save(fname, ContentFile(img_encoded.tobytes()))
                    alert.save()

        except ExamSession.DoesNotExist:
            print(f"⚠️ Session {session_id} not found")
        except Exception as e:
            print(f"❌ Error saving alert: {e}")

    return JsonResponse({"alerts": alerts})


# -------------------------------
# API endpoints from previous step
# -------------------------------
@csrf_exempt
def start_session(request):
    if request.method == "POST":
        data = json.loads(request.body)
        student_name = data.get("student_name")

        session = ExamSession.objects.create(student_name=student_name)

        return JsonResponse({
            "status": "success",
            "session_id": session.id,
            "student": session.student_name,
            "started_at": session.started_at.isoformat()
        })
    return JsonResponse({"error": "POST method required"}, status=400)


@csrf_exempt
def add_alert(request, session_id):
    if request.method == "POST":
        data = json.loads(request.body)
        alert_type = data.get("alert_type")
        details = data.get("details", "")

        try:
            session = ExamSession.objects.get(id=session_id)
        except ExamSession.DoesNotExist:
            return JsonResponse({"error": "Session not found"}, status=404)

        alert = Alert.objects.create(
            session=session,
            alert_type=alert_type,
            details=details
        )

        return JsonResponse({
            "status": "success",
            "alert_id": alert.id,
            "alert_type": alert.alert_type,
            "timestamp": alert.timestamp.isoformat()
        })
    return JsonResponse({"error": "POST method required"}, status=400)


def get_alerts(request, session_id):
    try:
        session = ExamSession.objects.get(id=session_id)
    except ExamSession.DoesNotExist:
        return JsonResponse({"error": "Session not found"}, status=404)

    alerts = Alert.objects.filter(session=session).values(
        "id", "alert_type", "timestamp", "details"
    )

    return JsonResponse({"alerts": list(alerts)})


@csrf_exempt
def end_session(request, session_id):
    if request.method == "POST":
        try:
            session = ExamSession.objects.get(id=session_id)
        except ExamSession.DoesNotExist:
            return JsonResponse({"error": "Session not found"}, status=404)

        session.active = False
        session.save()

        return JsonResponse({"status": "session ended"})

    return JsonResponse({"error": "POST method required"}, status=400)


# -------------------------------
# New endpoint: Get agent statistics
# -------------------------------
def get_agent_stats(request):
    """
    Returns statistics about all agents.
    """
    if ai:
        stats = ai.get_stats()
        return JsonResponse(stats)
    else:
        return JsonResponse({"error": "AI system not initialized"}, status=500)


# -------------------------------
# Dashboard views
# -------------------------------
def dashboard_view(request):
    """
    Render the admin dashboard.
    """
    return render(request, "monitoring/dashboard.html")


def api_dashboard_stats(request):
    """
    API endpoint for dashboard statistics.
    """
    from django.db.models import Count, Q

    total_sessions = ExamSession.objects.count()
    active_sessions = ExamSession.objects.filter(active=True).count()
    total_alerts = Alert.objects.count()

    # Calculate detection rate (sessions with alerts / total sessions)
    # Use 'alerts' (plural) instead of 'alert'
    sessions_with_alerts = ExamSession.objects.annotate(
        alert_count=Count('alerts')
    ).filter(alert_count__gt=0).count()

    detection_rate = (sessions_with_alerts / total_sessions * 100) if total_sessions > 0 else 0

    return JsonResponse({
        "total_sessions": total_sessions,
        "active_sessions": active_sessions,
        "total_alerts": total_alerts,
        "detection_rate": detection_rate
    })


def api_sessions(request):
    """
    API endpoint to get all sessions with alert counts.
    """
    from django.db.models import Count

    # Use 'alerts' (plural) instead of 'alert'
    sessions = ExamSession.objects.annotate(
        alert_count=Count('alerts')
    ).values(
        'id', 'student_name', 'started_at', 'active', 'alert_count'
    ).order_by('-started_at')

    return JsonResponse(list(sessions), safe=False)


def session_detail_view(request, session_id):
    """
    Detailed view of a specific session with all alerts.
    """
    try:
        session = ExamSession.objects.get(id=session_id)
        alerts = Alert.objects.filter(session=session).order_by('-timestamp')

        context = {
            'session': session,
            'alerts': alerts,
            'alert_count': alerts.count()
        }

        return render(request, "monitoring/session_detail.html", context)
    except ExamSession.DoesNotExist:
        return HttpResponse("Session not found", status=404)


@csrf_exempt
def control_agent(request, agent_name):
    """
    Enable or disable a specific agent.
    POST with {"action": "enable"} or {"action": "disable"}
    """
    if request.method == "POST":
        data = json.loads(request.body)
        action = data.get("action")

        if not ai:
            return JsonResponse({"error": "AI system not initialized"}, status=500)

        if action == "enable":
            success = ai.enable_agent(agent_name)
            return JsonResponse({
                "status": "success" if success else "failed",
                "agent": agent_name,
                "action": "enabled"
            })
        elif action == "disable":
            success = ai.disable_agent(agent_name)
            return JsonResponse({
                "status": "success" if success else "failed",
                "agent": agent_name,
                "action": "disabled"
            })
        else:
            return JsonResponse({"error": "Invalid action"}, status=400)

    return JsonResponse({"error": "POST method required"}, status=400)