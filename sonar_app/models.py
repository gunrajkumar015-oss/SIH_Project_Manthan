from django.db import models
from django.conf import settings


class SonarSurvey(models.Model):
    STATUS_CHOICES = [
        ("PENDING", "Pending"),
        ("PROCESSING", "Processing"),
        ("COMPLETED", "Completed"),
        ("FAILED", "Failed"),
    ]

    MODEL_CHOICES = [
        ("gv-yolo26", "GhostVision YOLO26 (ONNX)"),
        ("gv-yolo12", "GhostVision YOLO12 (ONNX)"),
        ("gv-rf-detr", "GhostVision RE-DETR (ONNX)"),
        ("auto", "Auto (Best Available + Anomaly Fallback)"),
    ]

    title = models.CharField(max_length=200)
    location_name = models.CharField(max_length=200, blank=True)
    selected_model = models.CharField(max_length=30, choices=MODEL_CHOICES, default="auto")
    active_backend = models.CharField(max_length=80, blank=True, default="")
    confidence_threshold = models.FloatField(default=0.35)

    sonar_image = models.ImageField(upload_to="raw_sonar/")
    annotated_image = models.ImageField(upload_to="annotated/", blank=True, null=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="PENDING")

    total_detections = models.PositiveIntegerField(default=0)
    anomaly_count = models.PositiveIntegerField(default=0)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.title} ({self.get_status_display()})"


class Detection(models.Model):
    REVIEW_STATUS = [
        ("UNREVIEWED", "Unreviewed"),
        ("CONFIRMED", "Confirmed"),
        ("FALSE_POSITIVE", "False Positive"),
        ("NEEDS_SECOND_OPINION", "Needs Second Opinion"),
    ]

    REJECT_REASON = [
        ("", "-"),
        ("RIPPLES", "Sand Ripples / Seabed Texture"),
        ("ROCK_LEDGE", "Rock / Geological Ridge"),
        ("SONAR_ARTIFACT", "Nadir / Speckle / Tow Artifact"),
        ("OTHER_BIO", "Marine Life / Kelp"),
    ]

    survey = models.ForeignKey(SonarSurvey, on_delete=models.CASCADE, related_name="detections")
    label = models.CharField(max_length=100)  # e.g., "ghost_net", "debris", "seafloor_anomaly"
    detection_type = models.CharField(max_length=30, default="SUPERVISED")  # SUPERVISED vs ANOMALY
    model_source = models.CharField(max_length=60, default="gv-yolo26")
    confidence = models.FloatField()
    anomaly_score = models.FloatField(default=0.0)

    # Normalized or pixel bounding box coordinates
    x_min = models.FloatField()
    y_min = models.FloatField()
    x_max = models.FloatField()
    y_max = models.FloatField()

    # Optional georeference / sonar log metadata
    latitude = models.FloatField(blank=True, null=True)
    longitude = models.FloatField(blank=True, null=True)
    depth_m = models.FloatField(blank=True, null=True)

    review_status = models.CharField(max_length=24, choices=REVIEW_STATUS, default="UNREVIEWED")
    reject_reason = models.CharField(max_length=30, choices=REJECT_REASON, blank=True, default="")
    notes = models.TextField(blank=True)
    reviewed_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="sonar_reviewes"        
    )
    reviewed_at = models.DateTimeField(null=True, blank=True)
    export_for_retraining = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.label} ({self.confidence:.2f}) - {self.survey.title}"
