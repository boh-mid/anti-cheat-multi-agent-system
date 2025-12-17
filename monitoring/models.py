from django.db import models
import uuid

class ExamSession(models.Model):
    session_id = models.CharField(max_length=100, unique=True, default=uuid.uuid4)
    student_name = models.CharField(max_length=100, blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(auto_now_add=True)
    active = models.BooleanField(default=True)

    def __str__(self):
        return self.session_id


class Alert(models.Model):
    session = models.ForeignKey(ExamSession, on_delete=models.CASCADE, related_name="alerts")
    alert_type = models.CharField(max_length=100)
    score = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)
    image = models.ImageField(upload_to="alerts/", blank=True, null=True)
    timestamp = models.DateTimeField(auto_now_add=True)
    details = models.TextField(blank=True)

    def __str__(self):
        return f"{self.alert_type} - {self.session.session_id}"
