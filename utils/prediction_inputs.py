"""Separate measured status, numeric input and reference-case preprocessing."""
import numpy as np
import pandas as pd


IMPUTED_COLUMN = "Imputed features"
REFERENCE_COLUMN = "Manuscript preprocessing"
DEVELOPMENT = "development"
EXTERNAL = "external validation"
# The paper used population SDs for development and hypothetical edits, and
# sample SDs for the unedited external baselines. The same 598 adults supply both.
N_DEVELOPMENT = 598


def read_input_metadata(frame):
    imputed = frame.pop(IMPUTED_COLUMN) if IMPUTED_COLUMN in frame else pd.Series("", index=frame.index)
    reference = frame.pop(REFERENCE_COLUMN) if REFERENCE_COLUMN in frame else pd.Series("", index=frame.index)
    reference = reference.fillna("")
    if not reference.isin(["", DEVELOPMENT, EXTERNAL]).all():
        raise ValueError("Unknown manuscript preprocessing setting.")
    return imputed.fillna(""), reference


def observation_flags(values, imputed):
    flags = values.notna()
    for row, names in imputed.items():
        if not names:
            continue
        fields = [key.strip() for key in str(names).split(";")]
        if any(key not in values.columns for key in fields):
            raise ValueError("Imputed features must list valid model feature keys, separated by semicolons.")
        flags.loc[row, fields] = False
    return flags


def population_sd(sample_sd, columns):
    scale = np.asarray(sample_sd).reshape(-1).copy()
    continuous = ~columns.isin(["Male", "Genotype", "Ethnic_group"])
    scale[continuous] *= np.sqrt((N_DEVELOPMENT - 1) / N_DEVELOPMENT)
    return scale


def scale_baselines(values, reference, mean, sd):
    scaled = (values - mean) / sd
    dev = reference.eq(DEVELOPMENT)
    if dev.any():
        scaled.loc[dev] = (values.loc[dev] - mean) / population_sd(sd, values.columns)
    return scaled.fillna(0)


def edited_inputs(edits, memory, index, columns, mean, sd):
    values = pd.DataFrame([edits["values"]], columns=columns, dtype=float)
    if "observed" in edits:
        present = pd.DataFrame([edits["observed"]], columns=columns, dtype=bool) & values.notna()
    else:
        present = values.notna()
    protocols = memory.get("manuscript_preprocessing")
    protocol = protocols[index] if protocols else ""
    if not protocol:
        return values, ((values - mean) / sd).fillna(0), present
    # Retain the exact baseline representation of unchanged predictors.
    original = pd.DataFrame([memory["df_features"][index]], columns=columns, dtype=float)
    changed = ~np.isclose(values, original, equal_nan=True, rtol=0, atol=1e-12)
    baseline = pd.DataFrame([memory["scaled_df"][index]], columns=columns)
    scenario = (values - mean) / population_sd(sd, columns)
    return values, baseline.mask(changed, scenario).fillna(0), present
