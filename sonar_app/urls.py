from django.urls import path
from . import views

app_name = "sonar_app"

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("upload/", views.upload_survey, name="upload_survey"),
    path("survey/<int:pk>/", views.review_survey, name="review_survey"),
    path("survey/<int:pk>/export-csv/", views.export_survey_csv, name="export_survey_csv"),
    path("detection/<int:pk>/status/", views.update_detection_status, name="update_detection_status"),
]
