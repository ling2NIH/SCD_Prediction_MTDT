"""Regression checks for the published scenarios and ordinary CSV preprocessing."""
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import paddle
from app_v1_2_2 import model, model_columns, x_mean, x_std, get_waterfall_base64
from utils.feature_labels import MODEL_KEYS_BY_LABEL
from utils.prediction_inputs import read_input_metadata, observation_flags, scale_baselines, edited_inputs


class ManuscriptCases(unittest.TestCase):
    def test_figure_four(self):
        values = pd.read_csv(Path("utils/data_examples/example_scd_data.csv")).drop(columns="Patient ID")
        imputed, protocol = read_input_metadata(values)
        values = values.rename(columns=MODEL_KEYS_BY_LABEL)
        flags = observation_flags(values, imputed)
        scaled = scale_baselines(values, protocol, x_mean, x_std)
        memory = dict(df_features=values.to_dict("records"), scaled_df=scaled.to_dict("records"),
                      manuscript_preprocessing=protocol.tolist())
        scenarios = [
            (0, {"Alkaline.Phosphatase..Blood.":90, "Creatinine..Blood.":1, "Hemoglobin..Blood.":12}, 97.913736, 38.167217),
            (1, {"Calculated.eGFR":35, "LVESV.BSA":47, "Estimated.RVSP":60,
                 "Alkaline.Phosphatase..Blood.":220, "RA.Pressure..Entered.Value":10}, 0.03048847, 92.509198),
        ]
        samples = np.concatenate([scaled,flags],axis=1)
        display = pd.concat([values,flags.astype(float)],axis=1)
        _, order = get_waterfall_base64(samples, display, 1)
        self.assertEqual(model_columns[order[:3]].tolist(), ["Reticulocyte....Blood.", "Calculated.eGFR", "LVESV.BSA"])
        self.assertEqual((~flags).sum(axis=1).tolist(), [1, 17, 2, 12, 20])
        for index, changes, original, updated in scenarios:
            for modifications, expected in [({}, original), (changes, updated)]:
                edits = dict(values={**memory["df_features"][index], **modifications},
                             observed=flags.iloc[index].to_dict())
                _, x, m = edited_inputs(edits, memory, index, model_columns, x_mean, x_std)
                with paddle.no_grad():
                    pred = model.predict(paddle.to_tensor(x.values, dtype="float32"),
                                         paddle.to_tensor(m.values, dtype="float32"))[0]
                self.assertAlmostEqual(float(pred.numpy()[0,0,:5].sum()*100), expected, delta=0.0001)

    def test_ordinary_upload(self):
        values=pd.DataFrame([[1.0, np.nan],[2.,4.]], columns=["A","B"])
        imputed, protocol=read_input_metadata(values)
        flags=observation_flags(values,imputed)
        self.assertTrue(flags.equals(values.notna()))
        z=scale_baselines(values,protocol,[1.,2.],[2.,1.])
        np.testing.assert_array_equal(z,[[0.,0.],[.5,2.]])
        _,upd,m=edited_inputs({"values":{"A":3., "B":None}}, {},0,values.columns,[1.,2.],[2.,1.])
        np.testing.assert_array_equal(upd,[[1.,0.]])
        np.testing.assert_array_equal(m,[[True,False]])
