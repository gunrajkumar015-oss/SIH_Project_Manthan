from django import forms
from .models import SonarSurvey


class SonarSurveyForm(forms.ModelForm):
    class Meta:
        model = SonarSurvey
        fields = ["title", "location_name", "sonar_image"]
        widgets = {
            "title": forms.TextInput(
                attrs={
                    "placeholder": "e.g., Bay of Bengal Sector-4 SSS Strip",
                    "class": (
                        "w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm "
                        "focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800"
                    ),
                }
            ),
            "location_name": forms.TextInput(
                attrs={
                    "placeholder": "e.g., Chennai Offshore / 13.08°N, 80.27°E",
                    "class": (
                        "w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm "
                        "focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800"
                    ),
                }
            ),
            "sonar_image": forms.ClearableFileInput(
                attrs={
                    "accept": "image/*",
                    "class": (
                        "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm "
                        "file:mr-3 file:rounded-md file:border-0 file:bg-cyan-600 file:px-3 file:py-1.5 "
                        "file:text-xs file:font-medium file:text-white hover:file:bg-cyan-500 "
                        "dark:border-slate-700 dark:bg-slate-800"
                    ),
                }
            ),
        }
