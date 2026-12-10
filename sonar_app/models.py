from django.db import models


class SonarSurvey(models.Model):
    STATUS_CHOICES = [
        ("PENDING", "Pending"),
        ("PROCESSING", "Processing"),
        ("COMPLETED", "Completed"),
        ("FAILED", "Failed"),
    ]

    title = models.CharField(max_length=200)
    location_name = models.CharField(max_length=200, blank=True)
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
    ]

    survey = models.ForeignKey(SonarSurvey, on_delete=models.CASCADE, related_name="detections")
    label = models.CharField(max_length=100)  # e.g., "ghost_net", "debris", "seafloor_anomaly"
    detection_type = models.CharField(max_length=30, default="SUPERVISED")  # SUPERVISED vs ANOMALY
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

    review_status = models.CharField(max_length=20, choices=REVIEW_STATUS, default="UNREVIEWED")
    notes = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.label} ({self.confidence:.2f}) - {self.survey.title}"
