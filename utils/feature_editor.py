import math

import dash_bootstrap_components as dbc
from dash import html

from .feature_labels import FEATURE_LABELS, display_label


CATEGORIES = {
    "Male": {0: "Female", 1: "Male"},
    "Genotype": {0: "HbSS or HbSβ⁰", 1: "HbSC", 2: "HbSβ⁺"},
    "Ethnic_group": {0: "No", 1: "Yes"},
}


def field_name(key):
    label = display_label(key)
    return label.split(" (", 1)[0] if key in CATEGORIES else label


def format_edit_value(key, value):
    if value is None or math.isnan(value):
        return "Missing"
    if key in CATEGORIES and value in CATEGORIES[key]:
        return CATEGORIES[key][value]
    return f"{value:.6g}"


def build_feature_editor(values, observed, patient_id):
    rows = []
    for key in FEATURE_LABELS:
        label = field_name(key)
        checked = bool(observed[key])
        value = values[key] if checked else None
        control_id = {"type": "edit-value", "feature": key}
        if key in CATEGORIES:
            choices = CATEGORIES[key]
            control = dbc.Select(
                id=control_id, disabled=not checked, size="sm",
                options=[{"label": "Select…", "value": "", "disabled": True}] +
                        [{"label": name, "value": str(code)} for code, name in choices.items()],
                value=str(int(value)) if value in choices else "",
            )
        else:
            control = dbc.Input(id=control_id, type="number", step="any", size="sm",
                                value=value, disabled=not checked, placeholder="Enter value")
        rows.append(html.Div([
            html.Span(label, className="feature-edit-name"),
            html.Div(dbc.Checkbox(
                id={"type": "edit-observed", "feature": key}, value=checked,
                label=f"{label} observed", label_class_name="visually-hidden",
            ), className="observed-cell"),
            html.Label([html.Span(label, className="visually-hidden"), control],
                       className="feature-value-label"),
        ], id={"type": "edit-feature-row", "feature": key}, className="feature-edit-line"))
    headings = [html.Div([html.Span(title) for title in ("Variable", "Observed", "Value")],
                         className="feature-edit-line") for _ in range(2)]
    return html.Div([
        html.Div(headings, className="feature-edit-headings", **{"aria-hidden": "true"}),
        html.Div(rows, className="feature-edit-grid"),
    ], className="feature-edit-scroll", role="group", **{"aria-label": f"Edit features for patient {patient_id}"})


def collect_feature_edits(values, observed):
    if set(values) != FEATURE_LABELS.keys() or set(observed) != FEATURE_LABELS.keys():
        raise ValueError("Please wait for the patient's features to load.")
    edits = {}
    for key, checked in observed.items():
        if not checked:
            edits[key] = None
            continue
        try:
            value = float(values[key])
            valid = math.isfinite(value) and (key not in CATEGORIES or value in CATEGORIES[key])
        except (ValueError, TypeError):
            valid = False
        if not valid:
            raise ValueError(f"Enter a valid value for {field_name(key)} or clear its Observed checkbox.")
        edits[key] = value
    return edits
