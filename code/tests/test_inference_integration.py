import ast
import logging
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import Mock

import torch
import torch.nn as nn


code_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(code_path))
import imageTransformation


def load_definition(filename, name, namespace):
    tree = ast.parse((code_path / filename).read_text())
    definition = next(node for node in tree.body if getattr(node, "name", None) == name)
    isolated = ast.Module(body=[definition], type_ignores=[])
    exec(compile(isolated, str(code_path / filename), "exec"), namespace)
    return namespace[name]


ScalingAndSquaring = load_definition("atlas_models.py", "ScalingAndSquaring", {
    "nn": nn, "imageTransformation": imageTransformation,
})


class InferenceIntegrationTests(unittest.TestCase):
    def test_override_matches_fresh_integrator(self):
        torch.manual_seed(42)
        integrator = ScalingAndSquaring(3)
        integrator.set_num_steps(7)
        self.assertEqual(integrator.num_steps, 7)
        self.assertEqual(integrator.scale, 1 / 128)
        velocity = torch.randn(1, 3, 5, 6, 7) * 0.02
        for actual, expected in zip(integrator(velocity), ScalingAndSquaring(7)(velocity)):
            torch.testing.assert_close(actual, expected)

    def test_zero_steps_and_invalid_values(self):
        integrator = ScalingAndSquaring(3)
        integrator.set_num_steps(0)
        velocity = torch.randn(1, 3, 3, 3, 3)
        positive, negative = integrator(velocity)
        torch.testing.assert_close(positive, velocity)
        torch.testing.assert_close(negative, -velocity)
        for invalid in (-1, 1.5, True, "7"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                integrator.set_num_steps(invalid)
            self.assertEqual(integrator.num_steps, 0)
            self.assertEqual(integrator.scale, 1)

    def test_inference_loader_applies_config_or_preserves_checkpoint(self):
        for requested in (None, 0, 5, 7):
            with self.subTest(requested=requested), TemporaryDirectory() as directory:
                (Path(directory) / "checkpoint.txt").write_text("saved.ckpt\n")
                integrator = ScalingAndSquaring(3)
                network = types.SimpleNamespace(
                    scaleAndSquare=integrator,
                    getShapeForModel=lambda shape: torch.tensor(shape),
                )
                model = types.SimpleNamespace(net=network)
                params = {
                    "checkPointPath": directory, "registrationGridsize": [16, 16, 16],
                    "scalingAndSquaringIterations": requested,
                }
                config = types.SimpleNamespace(getParam=params.get, setParam=params.__setitem__)
                data = Mock()
                atlas_module = types.SimpleNamespace(load_from_checkpoint=Mock(return_value=model))
                loader = load_definition("TrainAtlas.py", "getModelAndData", {
                    "torch": torch, "os": os, "logging": logging,
                    "getCheckPointString": lambda config: "checkpoint",
                    "AtlasModule": atlas_module, "AtlasDataModule": lambda config: data,
                })
                loaded_model, loaded_data = loader(config, "test")
                expected_steps = 3 if requested is None else requested
                self.assertEqual(integrator.num_steps, expected_steps)
                self.assertEqual(integrator.scale, 2 ** (-expected_steps))
                self.assertIs(loaded_model, model)
                self.assertIs(loaded_data, data)
                atlas_module.load_from_checkpoint.assert_called_once_with("saved.ckpt")
                data.setup.assert_called_once_with(stage="test")


if __name__ == "__main__":
    unittest.main()
