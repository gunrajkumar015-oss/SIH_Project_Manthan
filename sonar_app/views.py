import csv
from io import BytesIO
from django.contrib import messages
from django.core.files.base import ContentFile
from django.db.models import Sum
from django.http import HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_POST

from .forms import SonarSurveyForm
from .inference import run_detection_pipeline
from .models import Detection, SonarSurvey


def dashboard(request):
    surveys = SonarSurvey.objects.order_by("-uploaded_at")
    aggregates = surveys.aggregate(
        total_det=Sum("total_detections"),
        total_anom=Sum("anomaly_count"),
    )
    confirmed_count = Detection.objects.filter(review_status="CONFIRMED").count()
    retrain_ready_count = Detection.objects.filter(export_for_retraining=True).count()

    return render(
        request,
        "sonar_app/dashboard.html",
        {
            "surveys": surveys,
            "total_detections": aggregates["total_det"] or 0,
            "total_anomalies": aggregates["total_anom"] or 0,
            "confirmed_count": confirmed_count,
            "retrain_ready_count": retrain_ready_count,
        },
    )


def upload_survey(request):
    if request.method == "POST":
        form = SonarSurveyForm(request.POST, request.FILES)
        if form.is_valid():
            survey = form.save(commit=False)
            survey.status = "PROCESSING"
            survey.save()

            try:
                annotated_pil, results_data, backend_used = run_detection_pipeline(survey)

                buffer = BytesIO()
                annotated_pil.save(buffer, format="PNG")
                survey.annotated_image.save(
                    f"annotated_{survey.pk}.png",
                    ContentFile(buffer.getvalue()),
                    save=False,
                )

                detections_to_create = []
                anomaly_count = 0
                for item in results_data:
                    if item.get("detection_type") == "ANOMALY" or item.get("anomaly_score", 0) >= 0.5:
                        anomaly_count += 1
                    detections_to_create.append(
                        Detection(
                            survey=survey,
                            label=item["label"],
                            detection_type=item.get("detection_type", "SUPERVISED"),
                            model_source=item.get("model_source", "gv-yolo26"),
                            confidence=item["confidence"],
                            anomaly_score=item.get("anomaly_score", 0.0),
                            x_min=item["x_min"],
                            y_min=item["y_min"],
                            x_max=item["x_max"],
                            y_max=item["y_max"],
                        )
                    )

                if detections_to_create:
                    Detection.objects.bulk_create(detections_to_create)

                survey.active_backend = backend_used
                survey.total_detections = len(detections_to_create)
                survey.anomaly_count = anomaly_count
                survey.status = "COMPLETED"
                survey.save()

                messages.success(
                    request,
                    f"Scan processed with {backend_used}: {survey.total_detections} detections logged.",
                )
                return redirect("sonar_app:review_survey", pk=survey.pk)

            except Exception as exc:
                survey.status = "FAILED"
                survey.save(update_fields=["status"])
                messages.error(request, f"Processing failed: {exc}")
                return redirect("sonar_app:dashboard")
    else:
        form = SonarSurveyForm()

    return render(request, "sonar_app/upload.html", {"form": form})


def review_survey(request, pk):
    survey = get_object_or_404(SonarSurvey, pk=pk)
    status_filter = request.GET.get("status", "ALL")
    detections = survey.detections.order_by("-confidence")
    if status_filter != "ALL":
        detections = detections.filter(review_status=status_filter)

    return render(
        request,
        "sonar_app/review_detail.html",
        {
            "survey": survey,
            "detections": detections,
            "status_filter": status_filter,
            "reject_reasons": Detection.REJECT_REASON,
        },
    )


@require_POST
def update_detection_status(request, pk):
    detection = get_object_or_404(Detection, pk=pk)
    new_status = request.POST.get("review_status")
    reject_reason = request.POST.get("reject_reason", "")
    notes = request.POST.get("notes", "").strip()

    valid_statuses = {choice[0] for choice in Detection.REVIEW_STATUS}
    valid_reasons = {choice[0] for choice in Detection.REJECT_REASON}

    if new_status in valid_statuses:
        detection.review_status = new_status
        detection.reject_reason = reject_reason if (new_status == "FALSE_POSITIVE" and reject_reason in valid_reasons) else ""
        detection.notes = notes
        detection.reviewed_by = request.user if request.user.is_authenticated else None
        detection.reviewed_at = timezone.now()
        detection.export_for_retraining = new_status in {"CONFIRMED", "FALSE_POSITIVE"}
        detection.save()
        messages.success(request, f"Detection #{detection.pk} updated to {detection.get_review_status_display()}.")
    else:
        messages.error(request, "Invalid verification status.")

    return redirect("sonar_app:review_survey", pk=detection.survey_id)


def export_survey_csv(request, pk):
    survey = get_object_or_404(SonarSurvey, pk=pk)
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = f'attachment; filename="survey_{survey.pk}_verified_log.csv"'

    writer = csv.writer(response)
    writer.writerow([
        "ID", "Survey", "Backend", "Model Source", "Label", "Type",
        "Confidence", "Anomaly Score", "X_Min", "Y_Min", "X_Max", "Y_Max",
        "Review Status", "Reject Reason", "Reviewed By", "Reviewed At", "Notes",
    ])

    for det in survey.detections.all():
        writer.writerow([
            det.pk,
            survey.title,
            survey.active_backend,
            det.model_source,
            det.label,
            det.detection_type,
            f"{det.confidence:.4f}",
            f"{det.anomaly_score:.4f}",
            det.x_min,
            det.y_min,
            det.x_max,
            det.y_max,
            det.review_status,
            det.reject_reason,
            det.reviewed_by.username if det.reviewed_by else "anonymous",
            det.reviewed_at.isoformat() if det.reviewed_at else "",
            det.notes,
        ])

    return response
