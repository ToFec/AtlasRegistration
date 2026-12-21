import ast
import logging
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import Mock

import torch
import torch.nn as nn
import torch.nn.functional as F


code_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(code_path))
import imageTransformation


def load_definition(filename, name, namespace):
    tree = ast.parse((code_path / filename).read_text())
    definition = next(node for node in tree.body if getattr(node, "name", None) == name)
    isolated = ast.Module(body=[definition], type_ignores=[])
    exec(compile(isolated, str(code_path / filename), "exec"), namespace)
    return namespace[name]


jacobian_determinant = load_definition("atlas_utils.py", "jacobianDeterminant", {"torch": torch})
ScalingAndSquaring = load_definition("atlas_models.py", "ScalingAndSquaring", {
    "nn": nn, "torch": torch, "imageTransformation": imageTransformation,
    "jacobianDeterminant": jacobian_determinant, "logging": logging, "math": math, "F": F,
})
AtlasModule = load_definition("atlasModule.py", "AtlasModule", {
    "pl": types.SimpleNamespace(LightningModule=nn.Module), "torch": torch, "logging": logging,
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
                if requested == 5:
                    params.update(velocityRepair=True, velocityRepairOptions={
                        "min_determinant": 0.01, "retry_scales": [0.8, 0.7], "strategy": "local_then_global",
                    })
                elif requested == 7:
                    params["velocityRepair"] = False
                config = types.SimpleNamespace(getParam=params.get, getParams=lambda: params,
                                               setParam=params.__setitem__)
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
                if requested == 5:
                    self.assertEqual(integrator.velocity_repair["min_determinant"], 0.01)
                    self.assertEqual(integrator.velocity_repair["retry_scales"], (0.8, 0.7))
                    self.assertEqual(integrator.velocity_repair["strategy"], "local_then_global")
                else:
                    self.assertIsNone(integrator.velocity_repair)
                self.assertIs(loaded_model, model)
                self.assertIs(loaded_data, data)
                atlas_module.load_from_checkpoint.assert_called_once_with("saved.ckpt")
                data.setup.assert_called_once_with(stage="test")

    def test_repair_checks_both_directions_and_keeps_passing_batch_items(self):
        identity = imageTransformation.Transformation((1, 3, 5, 6, 7)).identityTransform
        velocity = torch.zeros(2, 3, 5, 6, 7)
        velocity[0, 0] = 0.2 * identity[0]
        velocity[1, 0] = 1.2 * identity[0]
        integrator = ScalingAndSquaring(0).eval()
        integrator.set_velocity_repair(True, retry_scales=[0.9, 0.8, 0.7])
        with self.assertLogs(level="WARNING") as logs:
            positive, negative, accepted = integrator(velocity)
        self.assertEqual(accepted, [0, 1])
        self.assertIn("scale 0.8 for batch item 1", logs.output[0])
        expected = velocity.clone()
        expected[1] *= 0.8
        torch.testing.assert_close(positive, expected)
        torch.testing.assert_close(negative, -expected)
        self.assertTrue((jacobian_determinant(negative, (0.5, 0.4, 1 / 3)) >= 0.0001).all())
        integrator.set_velocity_repair(False)
        torch.testing.assert_close(integrator(velocity)[1], -velocity)

    def test_repair_skips_unfixable_and_nonfinite_fields(self):
        integrator = ScalingAndSquaring(0).eval()
        integrator.set_velocity_repair(True, retry_scales=[0.9, 0.8])
        identity = imageTransformation.Transformation((1, 3, 5, 6, 7)).identityTransform
        velocity = torch.zeros(3, 3, 5, 6, 7)
        velocity[0, 0] = 2 * identity[0]
        integrator.train()
        torch.testing.assert_close(integrator(velocity)[1], -velocity)
        integrator.eval()
        velocity[2, 0, 0, 0, 0] = float("nan")
        positive, negative, accepted = integrator(velocity)
        self.assertEqual(accepted, [1])
        torch.testing.assert_close(positive, velocity[1:2])
        torch.testing.assert_close(negative, -velocity[1:2])
        positive, negative, accepted = integrator(velocity[::2])
        self.assertEqual(accepted, [])
        self.assertEqual(positive.shape[0], 0)
        self.assertEqual(negative.shape[0], 0)

    def test_local_smoothing_removes_folds_without_changing_distant_velocity(self):
        velocity = torch.zeros(1, 3, 17, 17, 17)
        velocity[:, 0] = 0.04
        velocity[:, 0, 8, 8, 8] += 0.4
        velocity[:, 0, 0, 0, 0] += 0.02
        spacing = (0.125,) * 3
        self.assertTrue((jacobian_determinant(velocity, spacing) < 0).any())
        self.assertTrue((jacobian_determinant(-velocity, spacing) < 0).any())

        integrator = ScalingAndSquaring(0).eval()
        integrator.set_velocity_repair(True, strategy="local_smoothing")
        with self.assertLogs(level="WARNING") as logs:
            positive, negative, accepted = integrator(velocity)
        self.assertEqual(accepted, [0])
        self.assertIn("local smoothing sigma 0.75 voxels", logs.output[0])
        self.assertTrue(torch.equal(positive[:, :, :2], velocity[:, :, :2]))
        self.assertTrue(torch.equal(negative, -positive))
        for displacement in (positive, negative):
            self.assertTrue((jacobian_determinant(displacement, spacing) >= 0.0001).all())

    def test_local_smoothing_updates_mask_and_continues_from_latest_velocity(self):
        velocity = torch.zeros(1, 3, 9, 9, 9)
        first_fold = velocity.clone()
        first_fold[:, 0, 2, 4, 4] = 1
        moved_fold = velocity.clone()
        moved_fold[:, 0, 6, 4, 4] = 1
        integrator = ScalingAndSquaring(0).eval()
        integrator.set_velocity_repair(True, strategy="local_smoothing", max_iterations=4,
                                       smoothing_sigmas=[0.75])
        integrator._integrate = Mock(side_effect=[(first_fold.clone(), velocity.clone()), (velocity, moved_fold),
                                                  (velocity, velocity)])
        integrator._smooth_around_violations = Mock(side_effect=lambda current, mask, sigma: current + 0.01)

        with self.assertLogs(level="WARNING") as logs:
            _, _, accepted = integrator(velocity)
        self.assertEqual(accepted, [0])
        self.assertIn("after 2 pass(es)", logs.output[0])
        self.assertEqual(integrator._integrate.call_count, 3)
        first_pass, second_pass = integrator._smooth_around_violations.call_args_list
        torch.testing.assert_close(first_pass.args[1], jacobian_determinant(first_fold, (0.25,) * 3) < 0.0001)
        torch.testing.assert_close(second_pass.args[1], jacobian_determinant(moved_fold, (0.25,) * 3) < 0.0001)
        torch.testing.assert_close(second_pass.args[0], velocity + 0.01)
        self.assertEqual(second_pass.args[2], 0.75)

    def test_global_fallback_uses_original_velocity_after_failed_smoothing(self):
        identity = imageTransformation.Transformation((1, 3, 5, 6, 7)).identityTransform
        velocity = torch.zeros(1, 3, 5, 6, 7)
        velocity[:, 0] = 1.2 * identity[0]
        integrator = ScalingAndSquaring(0).eval()
        integrator._integrate = Mock(wraps=integrator._integrate)
        options = {"smoothing_sigmas": [0.1], "retry_scales": [0.8], "max_iterations": 2}
        integrator.set_velocity_repair(True, strategy="local_smoothing", **options)
        self.assertEqual(integrator(velocity)[2], [])
        self.assertEqual(integrator._integrate.call_count, 3)
        integrator._integrate.reset_mock()
        integrator.set_velocity_repair(True, strategy="local_then_global", **options)
        with self.assertLogs(level="WARNING") as logs:
            positive, negative, accepted = integrator(velocity)
        self.assertEqual(accepted, [0])
        self.assertEqual(integrator._integrate.call_count, 4)
        self.assertIn("scale 0.8", logs.output[0])
        torch.testing.assert_close(positive, velocity * 0.8)
        torch.testing.assert_close(negative, velocity * -0.8)

    def test_test_step_logs_and_evaluates_only_accepted_cases(self):
        model = AtlasModule.__new__(AtlasModule)
        nn.Module.__init__(model)
        meshes = torch.arange(2)
        images = ["bad image", "good image"]
        labels = ["bad label", "good label"]
        batch = {"imagePath": ["bad.nrrd", "good.nrrd"]}
        model.prepare_batch = Mock(return_value=(images, meshes, labels))
        model._createNetworkInput = Mock(return_value=(None, None))
        flow = torch.zeros(1, 3, 3, 3, 3)
        model.infer_batch = Mock(return_value=(flow, flow, [1]))
        model.gatherInfoOfTrainingValidationStep = Mock(return_value={"loss": 0.0})
        model.log = Mock()
        with self.assertLogs(level="WARNING") as logs:
            result = model.test_step(batch, 0)
        self.assertIn("bad.nrrd; skipping case", logs.output[0])
        self.assertEqual(result[3], [1])
        model.gatherInfoOfTrainingValidationStep.assert_called_once_with(
            flow, flow, ["good image"], meshes[1:], ["good label"],
        )
        model.log.assert_called_once_with("test_loss", 0.0, batch_size=1)

        model.infer_batch.return_value = (flow[:0], flow[:0], [])
        model.gatherInfoOfTrainingValidationStep.reset_mock()
        with self.assertLogs(level="WARNING"):
            self.assertEqual(model.test_step(batch, 1)[3], [])
        model.gatherInfoOfTrainingValidationStep.assert_not_called()

    def test_repair_rejects_invalid_options(self):
        integrator = ScalingAndSquaring(3)
        for scales in ([], [0.8, 0.9], [1], [0], [True], [float("nan")]):
            with self.subTest(scales=scales), self.assertRaisesRegex(ValueError, "retry_scales"):
                integrator.set_velocity_repair(True, retry_scales=scales)
        with self.assertRaisesRegex(ValueError, "min_determinant"):
            integrator.set_velocity_repair(True, min_determinant=0)
        for name, value in (("strategy", "unknown"), ("smoothing_sigmas", [2, 1]),
                            ("smoothing_sigmas", [float("inf")]), ("mask_radius", 0),
                            ("max_iterations", 0), ("max_iterations", True)):
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                integrator.set_velocity_repair(True, **{name: value})


if __name__ == "__main__":
    unittest.main()
