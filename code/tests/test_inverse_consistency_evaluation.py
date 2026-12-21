import ast
import csv
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch


code_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(code_path))
from imageTransformation import Transformation
from inferenceBatch import select_inference_cases


tree = ast.parse((code_path / "PredictionEvaluationWriter.py").read_text())
definition = next(node for node in tree.body if isinstance(node, ast.ClassDef))
namespace = {
    "Callback": object, "torch": torch, "np": np, "os": os, "csv": csv,
    "Transformation": Transformation,
    "select_inference_cases": select_inference_cases,
    "atlas_utils": types.SimpleNamespace(jacobianDeterminant=lambda flow, spacing: torch.ones_like(flow[:, :1])),
    "sitk": types.SimpleNamespace(ReadImage=Mock(return_value=None), sitkInt64=0),
    "tio": types.SimpleNamespace(LabelMap=types.SimpleNamespace(from_sitk=Mock()), DATA="data"),
}
exec(compile(ast.Module(body=[definition], type_ignores=[]), "PredictionEvaluationWriter.py", "exec"), namespace)
Writer = namespace["PredictionEvaluationWriter"]


class InverseConsistencyEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.writer = Writer.__new__(Writer)
        self.writer.transformer = Transformation()
        self.writer.meshSpacing = [2, 3, 4]
        self.flow = torch.zeros(1, 3, 5, 6, 7)

    def test_identity(self):
        values = self.writer._getInverseConsistencyValues(self.flow, self.flow)
        np.testing.assert_allclose(values, [0, 0, 0, 1] * 2)

    def test_inverse_translations_and_out_of_bounds_exclusion(self):
        positive = self.flow.clone()
        positive[:, 0] = 0.5
        values = self.writer._getInverseConsistencyValues(positive, -positive)
        np.testing.assert_allclose(values, [0, 0, 0, 0.8] * 2, atol=1e-6)

    def test_known_anisotropic_millimetre_residual(self):
        positive = self.flow.clone()
        positive[:, 0] = 0.5
        positive[:, 1] = 0.4
        values = self.writer._getInverseConsistencyValues(positive, self.flow)
        expected = np.sqrt(2 ** 2 + 3 ** 2)
        np.testing.assert_allclose(values[:3], expected, atol=1e-6)
        np.testing.assert_allclose(values[4:7], expected, atol=1e-6)
        self.assertAlmostEqual(values[3], 2 / 3, places=6)
        self.assertEqual(values[7], 1)

    def test_spatially_varying_inverse_affine_maps(self):
        identity = Transformation(self.flow.shape).identityTransform[None]
        positive = 0.2 * identity
        negative = (1 / 1.2 - 1) * identity
        values = self.writer._getInverseConsistencyValues(positive, negative)
        self.assertLess(max(values[:3] + values[4:7]), 1e-5)

    def test_no_valid_samples_returns_nan_and_zero_coverage(self):
        positive = self.flow + 3
        values = self.writer._getInverseConsistencyValues(positive, self.flow)
        self.assertTrue(all(np.isnan(value) for value in values[:3]))
        self.assertEqual(values[3], 0)

    def test_foreground_statistics_correlations_and_fold_comparison(self):
        residual = torch.tensor([1., 2., 3., 100.]).reshape(1, 2, 2, 1)
        jacobian = torch.tensor([-1., 0., 1., 100.]).reshape_as(residual)
        valid = torch.ones_like(residual, dtype=torch.bool)
        foreground = valid.clone()
        foreground.flatten()[-1] = False
        values = self.writer._getForegroundConsistencyValues(residual, valid, foreground, jacobian)
        self.assertAlmostEqual(values[0], 2)
        self.assertAlmostEqual(values[1], 2.9, places=6)
        self.assertEqual(values[2:5], [3, 1, 3])
        self.assertAlmostEqual(values[5], 1)
        self.assertAlmostEqual(values[6], -1)
        self.assertAlmostEqual(values[7], 1 / 3, places=6)
        self.assertEqual(values[8:], [1, 1, 2.5])

    def test_foreground_coverage_nonfinite_jacobians_and_empty_masks(self):
        residual = torch.arange(4.).reshape(1, 2, 2, 1)
        valid = torch.ones_like(residual, dtype=torch.bool)
        valid.flatten()[0] = False
        jacobian = torch.ones_like(residual)
        jacobian.flatten()[1] = float("nan")
        values = self.writer._getForegroundConsistencyValues(residual, valid, torch.ones_like(valid), jacobian)
        self.assertEqual(values[3:5], [0.5, 2])
        self.assertTrue(np.isnan(values[5]) and np.isnan(values[6]))
        self.assertEqual(values[7:9], [0, 0])
        self.assertTrue(np.isnan(values[9]))
        empty = self.writer._getForegroundConsistencyValues(residual, valid, torch.zeros_like(valid), jacobian)
        self.assertTrue(np.isnan(empty[3]))
        self.assertEqual(empty[4], 0)
        self.assertEqual(len(empty), 11)

    def test_direction_specific_foregrounds_and_jacobians(self):
        positive = self.flow.clone()
        positive[:, 0] = 0.5
        subject_foreground = torch.zeros_like(self.flow[:, :1], dtype=torch.bool)
        subject_foreground[:, :, :2] = True
        atlas_foreground = torch.ones_like(subject_foreground)
        values = self.writer._getInverseConsistencyValues(
            positive, -positive, foregrounds=(subject_foreground, atlas_foreground),
            jacobians=(-torch.ones_like(self.flow[:, :1]), torch.ones_like(self.flow[:, :1])),
        )
        self.assertEqual(len(values), 30)
        self.assertEqual(values[8 + 3], 1)
        self.assertAlmostEqual(values[19 + 3], 0.8, places=6)
        self.assertEqual(values[8 + 7], 1)
        self.assertEqual(values[19 + 7], 0)

    def test_test_stage_csv_column_order_and_values(self):
        labels = torch.ones(1, 1, 5, 6, 7)
        identity = Transformation(self.flow.shape).identityTransform[None]
        self.writer.atlasLabelImage = labels
        self.writer.atlasLabelValues = [1]
        self.writer.header = None
        self.writer.finalResultList = []
        self.writer.csvDelimiter = ";"
        namespace["tio"].LabelMap.from_sitk.return_value = types.SimpleNamespace(data=labels[0])
        model = types.SimpleNamespace(
            prepare_batch=lambda batch: (None, batch["samplingMesh"], None),
            getInputAtlasImage=lambda count: labels,
            getInputAtlasMesh=lambda count: identity,
        )
        batch = {"labelPath": ["label.nrrd"], "imagePath": ["case.nrrd"], "samplingMesh": identity}
        self.writer.on_test_batch_end(None, model, (self.flow, self.flow), batch, 0)
        negative_jacobian = torch.ones_like(labels)
        negative_jacobian.flatten()[:3] = torch.tensor([-0.25, -0.75, 0.0])
        positive_jacobian = torch.ones_like(labels)
        positive_jacobian.flatten()[0] = -2.0
        mixed_batch = {
            "imagePath": ["skipped.nrrd", "accepted.nrrd"], "labelPath": ["not-read.nrrd", "label.nrrd"],
            "samplingMesh": torch.cat((torch.zeros_like(identity), identity)),
            "image": [None, None], "label": [None, None],
        }
        with patch.object(namespace["atlas_utils"], "jacobianDeterminant",
                          side_effect=[negative_jacobian, positive_jacobian]), patch.object(
                              namespace["sitk"], "ReadImage", return_value=None) as read_label:
            self.writer.on_test_batch_end(None, model, (self.flow, self.flow, None, [1]), mixed_batch, 1)
            self.writer.on_predict_batch_end(None, model, (self.flow[:0], self.flow[:0], None, []), mixed_batch, 2, 0)
            read_label.assert_called_once_with("label.nrrd", 0)
        with TemporaryDirectory() as directory:
            self.writer.output_dir = directory
            self.writer.on_test_epoch_end(None, model)
            with open(Path(directory) / "EvaluationFigures.csv", newline="") as handle:
                header, row, folded_row = list(csv.reader(handle, delimiter=";"))
        index = header.index("Atlas To Img FoF") + 1
        self.assertEqual(header[index:index + 8], Writer.inverseConsistencyColumns)
        self.assertEqual(header[index + 8:-2], Writer.foregroundInverseConsistencyColumns)
        self.assertEqual(header[-2:], ["Img To Atlas Mean -detJ (Folded)", "Atlas To Img Mean -detJ (Folded)"])
        self.assertEqual(len(header), len(row))
        self.assertEqual(len(header), len(folded_row))
        self.assertEqual(folded_row[0], "accepted.nrrd")
        self.assertTrue(all(np.isnan(float(value)) for value in row[-2:]))
        self.assertEqual([float(value) for value in folded_row[-2:]], [0.5, 2.0])
        np.testing.assert_allclose([float(value) for value in folded_row[index - 2:index]], [2 / 210, 1 / 210])
        np.testing.assert_allclose([float(value) for value in row[index:index + 8]], [0, 0, 0, 1] * 2)
        for start in (index + 8, index + 19):
            np.testing.assert_allclose([float(value) for value in row[start:start + 5]], [0, 0, 0, 1, 210])
            self.assertTrue(np.isnan(float(row[start + 5])))
            self.assertTrue(np.isnan(float(row[start + 6])))
            self.assertEqual(float(row[start + 7]), 0)


if __name__ == "__main__":
    unittest.main()
