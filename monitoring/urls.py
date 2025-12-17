from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('camera/', views.camera_view, name='camera'),
    path('analyze-frame/', views.analyze_frame, name='analyze_frame'),
    path('start-session/', views.start_session, name='start_session'),
    path('add-alert/<int:session_id>/', views.add_alert, name='add_alert'),
    path('alerts/<int:session_id>/', views.get_alerts, name='get_alerts'),
    path('end-session/<int:session_id>/', views.end_session, name='end_session'),

    # Multi-agent system endpoints
    path('agent-stats/', views.get_agent_stats, name='agent_stats'),
    path('control-agent/<str:agent_name>/', views.control_agent, name='control_agent'),

    # Dashboard endpoints (NEW)
    path('dashboard/', views.dashboard_view, name='dashboard'),
    path('api/dashboard-stats/', views.api_dashboard_stats, name='api_dashboard_stats'),
    path('api/sessions/', views.api_sessions, name='api_sessions'),
    path('session/<int:session_id>/', views.session_detail_view, name='session_detail'),
]