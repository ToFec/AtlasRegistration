import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as functional


code_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(code_path))
utils_stub = types.ModuleType("atlas_utils")
loss_spec = importlib.util.spec_from_file_location("compact_losses_under_test", code_path / "losses.py")
loss_module = importlib.util.module_from_spec(loss_spec)
with patch.dict(sys.modules, {"atlas_utils": utils_stub}):
    loss_spec.loader.exec_module(loss_module)
calculator_spec = importlib.util.spec_from_file_location("compact_calculator_under_test", code_path / "lossCalculator.py")
calculator_module = importlib.util.module_from_spec(calculator_spec)
with patch.dict(sys.modules, {"losses": loss_module}):
    calculator_spec.loader.exec_module(calculator_module)
from imageTransformation import Transformation


class Config:
    def __init__(self, **options):
        self.options = {
            "labelLoss": "EncodedLabelDistance", "convertToDistanceMaps": True,
            "registrationGridsize": [3, 3, 3], **options,
        }

    def getParam(self, name):
        return self.options.get(name)


class EncodedLabelDistanceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.source = torch.randint(0, 4, (1, 1, 3, 3, 3)).double() + 1.125
        self.target = torch.randint(0, 4, (1, 1, 3, 3, 3)).double() + 1.375
        self.grid = (torch.rand(1, 3, 2, 2, 2, dtype=torch.double) * 1.5 - 0.75).requires_grad_()
        self.other_grid = (torch.rand_like(self.grid) * 1.5 - 0.75).requires_grad_()
        self.loss = loss_module.EncodedLabelDistanceLoss(chunk_size=3)

    @staticmethod
    def renumber(volume):
        integer = volume.floor()
        mapping = volume.new_tensor([0, 3, 1, 2])
        return mapping[(integer - 1).long()] + 1 + volume - integer

    def test_identity_and_categorical_mismatch(self):
        self.assertEqual(float(self.loss(self.source, self.source)), 0)
        source = torch.full((1, 1, 2, 2, 2), 2.25)
        self.assertEqual(float(self.loss(source, source + 17)), 1)
        self.assertAlmostEqual(float(self.loss(source, source + 0.5)), 0.0625)

    def test_label_permutation_preserves_loss_and_grid_gradients(self):
        original = self.loss(self.source, self.target, source_grid=self.grid, target_grid=self.other_grid)
        permuted = self.loss(
            self.renumber(self.source), self.renumber(self.target),
            source_grid=self.grid, target_grid=self.other_grid,
        )
        torch.testing.assert_close(original, permuted)
        original_gradient = torch.autograd.grad(original, (self.grid, self.other_grid))
        permuted_gradient = torch.autograd.grad(permuted, (self.grid, self.other_grid))
        for original_value, permuted_value in zip(original_gradient, permuted_gradient):
            torch.testing.assert_close(original_value, permuted_value)

    def test_dense_one_hot_reference_for_two_grids(self):
        def sample(volume, grid):
            return functional.grid_sample(
                volume, grid.movedim(1, -1).flip(-1), align_corners=True, padding_mode="border"
            )

        correct = torch.zeros(1, 1, 2, 2, 2, dtype=torch.double)
        distance = torch.zeros_like(correct)
        for label in range(4):
            source_mask = (self.source.floor() - 1 == label).double()
            target_mask = (self.target.floor() - 1 == label).double()
            source_fraction = self.source - self.source.floor()
            target_fraction = self.target - self.target.floor()
            source_probability = sample(source_mask, self.grid)
            target_probability = sample(target_mask, self.other_grid)
            correct = correct + source_probability * target_probability
            distance = distance + (
                sample(source_mask * source_fraction.square(), self.grid) * target_probability
                + source_probability * sample(target_mask * target_fraction.square(), self.other_grid)
                - 2 * sample(source_mask * source_fraction, self.grid)
                * sample(target_mask * target_fraction, self.other_grid)
            )
        anchor_weights = []
        for volume, grid in ((self.source, self.grid), (self.target, self.other_grid)):
            nearest = functional.grid_sample(
                volume, grid.movedim(1, -1).flip(-1), mode="nearest", align_corners=True, padding_mode="border"
            ).floor()
            weight = torch.zeros_like(nearest)
            unique = nearest.unique()
            for label in unique:
                selected = nearest == label
                weight[selected] = 1 / (selected.sum() * len(unique))
            anchor_weights.append(weight)
        expected = ((1 - correct + 0.25 * distance) * sum(anchor_weights) / 2).sum()
        actual = self.loss(self.source, self.target, source_grid=self.grid, target_grid=self.other_grid)
        torch.testing.assert_close(actual, expected)
        for actual_gradient, expected_gradient in zip(
            torch.autograd.grad(actual, (self.grid, self.other_grid)),
            torch.autograd.grad(expected, (self.grid, self.other_grid)),
        ):
            torch.testing.assert_close(actual_gradient, expected_gradient)

    def test_grid_gradcheck(self):
        self.assertTrue(torch.autograd.gradcheck(
            lambda source_grid, target_grid: self.loss(
                self.source, self.target, source_grid=source_grid, target_grid=target_grid
            ), (self.grid, self.other_grid), fast_mode=True,
        ))

    def test_chunks_and_variable_shape_lists(self):
        sources = [self.source[0], self.source[0, :, :2]]
        targets = [self.target[0], self.target[0]]
        grids = self.grid.detach().expand(2, -1, -1, -1, -1)
        expected = sum(self.loss(
            [source], [target], source_grid=grids[:1], target_grid=grids[:1]
        ) for source, target in zip(sources, targets)) / 2
        actual = loss_module.EncodedLabelDistanceLoss(chunk_size=100)(
            sources, targets, source_grid=grids, target_grid=grids,
        )
        torch.testing.assert_close(actual, expected)

    def test_empty_mask_and_background(self):
        masked = self.loss(
            self.source, self.target, mask=torch.zeros(1, 1, 2, 2, 2),
            source_grid=self.grid, target_grid=self.other_grid,
        )
        self.assertEqual(float(masked.detach()), 0)
        self.assertTrue(torch.isfinite(torch.autograd.grad(masked, self.grid)[0]).all())
        self.loss.setIgnoreBackground(True, 0, 8)
        background = torch.full_like(self.source, 1.5)
        self.assertEqual(float(self.loss(background, background)), 0)
        foreground = torch.full_like(self.source, 2.5)
        self.assertAlmostEqual(float(self.loss(foreground, foreground + 1)), 1)

    def test_one_grid_matches_binary_membership_and_distance(self):
        target = torch.full((1, 1, 2, 2, 2), 2.375, dtype=torch.double)
        source_mask = (self.source.floor() == 2).double()
        fraction = self.source - self.source.floor()
        grid = self.grid.movedim(1, -1).flip(-1)
        membership = functional.grid_sample(source_mask, grid, align_corners=True, padding_mode="border")
        distance = functional.grid_sample(
            source_mask * (fraction - 0.375).square(), grid, align_corners=True, padding_mode="border"
        )
        actual = self.loss(self.source, target, source_grid=self.grid)
        nearest = functional.grid_sample(
            self.source, grid, mode="nearest", align_corners=True, padding_mode="border"
        ).floor()
        source_weights = torch.zeros_like(nearest)
        for label in nearest.unique():
            selected = nearest == label
            source_weights[selected] = 1 / (selected.sum() * nearest.unique().numel())
        target_weights = torch.ones_like(target) / target.numel()
        expected = ((1 - membership + 0.25 * distance) * (source_weights + target_weights) / 2).sum()
        torch.testing.assert_close(actual, expected)

    def test_border_padding_and_singleton_axes(self):
        source = torch.tensor([[[[[2.25, 3.25]]]]], dtype=torch.double)
        target = torch.full((1, 1, 1, 1, 1), 2.25, dtype=torch.double)
        grid = torch.tensor([[[[[4.0]]], [[[-3.0]]], [[[-2.0]]]]], dtype=torch.double, requires_grad=True)
        value = self.loss(source, target, source_grid=grid)
        self.assertEqual(float(value.detach()), 0)
        torch.testing.assert_close(torch.autograd.grad(value, grid)[0], torch.zeros_like(grid))

    def test_legacy_ncc_and_odd_batch_reporting(self):
        calculator = calculator_module.LossCalculator(Config(labelLoss="NCC", labelSimilarityFactorAtlasSpace=1))
        self.assertIsInstance(calculator.diceLoss, loss_module.NCCLoss)
        identity = Transformation((1, 1, 3, 3, 3)).identityTransform.double()[None]
        flow = torch.zeros_like(identity)
        calculator.calculateLoss(flow, flow, self.source, identity, self.source, identity, self.source, self.source)
        self.assertAlmostEqual(float(calculator.lossWrapper.getUnweightedLoss("labelSimilarityLossAtlasSpace")), 0)
        compact = calculator_module.LossCalculator(Config(atlasSpaceLabelSimFactor=1))
        compact.calculateLoss(flow, flow, self.source, identity, self.source, identity, self.source, self.source)
        self.assertEqual(float(compact.lossWrapper.getUnweightedLoss("atlasSpaceLabelLoss")), 0)
        self.assertEqual(float(compact.getDiceLosses(flow, flow, self.source, identity)[1]), 0)

    def test_calculator_all_label_paths_and_reporting(self):
        calculator = calculator_module.LossCalculator(Config(
            labelSimilarityFactor=1, labelSimilarityFactorAtlasSpace=1,
            imageSpaceLabelSimFactor=1, atlasSpaceLabelSimFactor=1,
        ))
        labels = [self.source[0], self.target[0]]
        identity = Transformation((2, 1, 3, 3, 3)).identityTransform.double()[None].expand(2, -1, -1, -1, -1)
        positive = torch.full_like(identity, 0.013, requires_grad=True)
        negative = torch.full_like(identity, -0.017, requires_grad=True)
        atlas = self.source.expand(2, -1, -1, -1, -1)
        calculator.calculateLoss(positive, negative, labels, identity, atlas, identity, atlas, labels)
        values = [calculator.lossWrapper.getUnweightedLoss(name) for name in (
            "labelSimilarityLoss", "labelSimilarityLossAtlasSpace", "imgSpaceLabelLoss", "atlasSpaceLabelLoss"
        )]
        self.assertTrue(all(torch.isfinite(value) for value in values))
        sum(values).backward()
        self.assertTrue(torch.isfinite(positive.grad).all())
        self.assertTrue(torch.isfinite(negative.grad).all())
        self.assertGreater(float(positive.grad.abs().sum()), 0)
        self.assertGreater(float(negative.grad.abs().sum()), 0)
        reporting = calculator.getDiceLosses(positive.detach(), negative.detach(), labels, identity)
        self.assertTrue(all(torch.isfinite(value) for value in reporting))

    def test_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            calculator_module.LossCalculator(Config(convertToDistanceMaps=False))
        with self.assertRaises(ValueError):
            loss_module.EncodedLabelDistanceLoss(distance_weight=1)
        with self.assertRaises(ValueError):
            self.loss(self.source.expand(1, 2, 3, 3, 3), self.target)


if __name__ == "__main__":
    unittest.main()
