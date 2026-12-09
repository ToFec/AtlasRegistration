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
        self.source = self.source.floor() + torch.rand_like(self.source) * 0.75
        self.target = self.target.floor() + torch.rand_like(self.target) * 0.75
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
        self.source = self.source.floor() + torch.rand_like(self.source) * 0.75
        self.target = self.target.floor() + torch.rand_like(self.target) * 0.75
        def sample(volume, grid):
            return functional.grid_sample(
                volume, grid.movedim(1, -1).flip(-1), align_corners=True, padding_mode="border"
            )

        categorical = torch.zeros(1, 1, 2, 2, 2, dtype=torch.double)
        distance = torch.zeros_like(categorical)
        for label in range(4):
            source_mask = (self.source.floor() - 1 == label).double()
            target_mask = (self.target.floor() - 1 == label).double()
            source_fraction = self.source - self.source.floor()
            target_fraction = self.target - self.target.floor()
            source_probability = sample(source_mask, self.grid)
            target_probability = sample(target_mask, self.other_grid)
            categorical = categorical + 0.5 * (source_probability - target_probability).square()
            source_denominator = torch.where(source_probability > 0, source_probability, 1)
            target_denominator = torch.where(target_probability > 0, target_probability, 1)
            source_mean = sample(source_mask * source_fraction, self.grid) / source_denominator
            target_mean = sample(target_mask * target_fraction, self.other_grid) / target_denominator
            distance = distance + source_probability * target_probability * (source_mean - target_mean).square()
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
        expected = ((categorical + 0.25 * distance) * sum(anchor_weights) / 2).sum()
        actual = self.loss(self.source, self.target, source_grid=self.grid, target_grid=self.other_grid)
        torch.testing.assert_close(actual, expected)
        for actual_gradient, expected_gradient in zip(
            torch.autograd.grad(actual, (self.grid, self.other_grid)),
            torch.autograd.grad(expected, (self.grid, self.other_grid)),
        ):
            torch.testing.assert_close(actual_gradient, expected_gradient)

    def test_grid_gradcheck(self):
        self.source = self.source.floor() + torch.rand_like(self.source) * 0.75
        self.target = self.target.floor() + torch.rand_like(self.target) * 0.75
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
        distance_numerator = functional.grid_sample(
            source_mask * fraction, grid, align_corners=True, padding_mode="border"
        )
        denominator = torch.where(membership > 0, membership, 1)
        distance = membership * (distance_numerator / denominator - 0.375).square()
        actual = self.loss(self.source, target, source_grid=self.grid)
        nearest = functional.grid_sample(
            self.source, grid, mode="nearest", align_corners=True, padding_mode="border"
        ).floor()
        source_weights = torch.zeros_like(nearest)
        for label in nearest.unique():
            selected = nearest == label
            source_weights[selected] = 1 / (selected.sum() * nearest.unique().numel())
        target_weights = torch.ones_like(target) / target.numel()
        categorical = torch.zeros_like(membership)
        for label in range(4):
            label_membership = functional.grid_sample(
                (self.source.floor() - 1 == label).double(), grid,
                align_corners=True, padding_mode="border",
            )
            categorical = categorical + 0.5 * (label_membership - float(label == 1)).square()
        expected = ((categorical + 0.25 * distance) * (source_weights + target_weights) / 2).sum()
        torch.testing.assert_close(actual, expected)

    def test_identical_mixed_memberships_have_zero_categorical_loss_and_gradient(self):
        loss = loss_module.EncodedLabelDistanceLoss(distance_weight=0, chunk_size=3)
        source_grid = self.grid.detach().clone().requires_grad_()
        target_grid = self.grid.detach().clone().requires_grad_()
        value = loss(self.source, self.source, source_grid=source_grid, target_grid=target_grid)
        self.assertAlmostEqual(float(value.detach()), 0, places=12)
        for gradient in torch.autograd.grad(value, (source_grid, target_grid)):
            torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=1e-12, rtol=0)

    def test_identical_boundary_mixtures_do_not_sharpen(self):
        volume = torch.tensor([2.25, 3.25], dtype=torch.double).reshape(1, 1, 2, 1, 1)
        for fraction in (0.1, 0.25, 0.5, 0.75, 0.9):
            with self.subTest(fraction=fraction):
                source_grid = torch.tensor([2 * fraction - 1, 0, 0], dtype=torch.double).reshape(1, 3, 1, 1, 1).requires_grad_()
                target_grid = source_grid.detach().clone().requires_grad_()
                value = self.loss(volume, volume, source_grid=source_grid, target_grid=target_grid)
                self.assertAlmostEqual(float(value.detach()), 0, places=12)
                for gradient in torch.autograd.grad(value, (source_grid, target_grid)):
                    torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=1e-12, rtol=0)

    def test_boundary_misalignment_has_restoring_gradients(self):
        volume = torch.tensor([2.25, 3.25], dtype=torch.double).reshape(1, 1, 2, 1, 1)
        source_grid = torch.tensor([-0.4, 0, 0], dtype=torch.double).reshape(1, 3, 1, 1, 1).requires_grad_()
        target_grid = torch.tensor([0.4, 0, 0], dtype=torch.double).reshape(1, 3, 1, 1, 1).requires_grad_()
        value = self.loss(volume, volume, source_grid=source_grid, target_grid=target_grid)
        self.assertAlmostEqual(float(value.detach()), 0.16)
        source_gradient, target_gradient = torch.autograd.grad(value, (source_grid, target_grid))
        self.assertLess(float(source_gradient.flatten()[0]), 0)
        self.assertGreater(float(target_gradient.flatten()[0]), 0)

    def test_interdigitating_3d_structures_recover_small_translation(self):
        shape = (12, 12, 8)
        first, second, third = torch.meshgrid(
            *(torch.arange(size) for size in shape), indexing="ij"
        )
        labels = torch.where(first < 5 + 2 * ((second // 2) % 2), 1, 2)
        labels = torch.where(third >= 4, labels + 19, labels)
        volume = labels[None, None].double() + 1.25
        reference_grid = torch.stack(torch.meshgrid(
            *(torch.linspace(-0.85, 0.85, size, dtype=torch.double) for size in shape), indexing="ij"
        ))[None]
        loss = loss_module.EncodedLabelDistanceLoss(chunk_size=128)
        for initial_shift in (-0.035, 0.035):
            with self.subTest(initial_shift=initial_shift):
                shift = torch.tensor(initial_shift, dtype=torch.double, requires_grad=True)
                optimizer = torch.optim.SGD([shift], lr=0.02)
                direction = torch.zeros_like(reference_grid)
                direction[:, 0] = 1
                initial_loss = None
                for iteration in range(60):
                    optimizer.zero_grad()
                    value = loss(volume, volume, source_grid=reference_grid + shift * direction, target_grid=reference_grid)
                    if initial_loss is None:
                        initial_loss = float(value.detach())
                    value.backward()
                    optimizer.step()
                self.assertLess(abs(float(shift.detach())), abs(initial_shift) * 0.05)
                self.assertLess(float(value.detach()), initial_loss * 0.01)

    def test_identical_variable_distance_mixtures_have_zero_full_loss_and_gradients(self):
        volume = torch.tensor([2.125, 2.625], dtype=torch.double).reshape(1, 1, 2, 1, 1)
        source_grid = torch.zeros(1, 3, 1, 1, 1, dtype=torch.double, requires_grad=True)
        target_grid = source_grid.detach().clone().requires_grad_()
        value = self.loss(volume, volume, source_grid=source_grid, target_grid=target_grid)
        self.assertAlmostEqual(float(value.detach()), 0, places=12)
        for gradient in torch.autograd.grad(value, (source_grid, target_grid)):
            torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=1e-12, rtol=0)

    def test_identical_multilabel_variable_distances_have_zero_full_loss(self):
        volume = self.source.floor() + torch.rand_like(self.source) * 0.75
        source_grid = self.grid.detach().clone().requires_grad_()
        target_grid = self.grid.detach().clone().requires_grad_()
        value = self.loss(volume, volume, source_grid=source_grid, target_grid=target_grid)
        self.assertAlmostEqual(float(value.detach()), 0, places=12)
        for gradient in torch.autograd.grad(value, (source_grid, target_grid)):
            torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=1e-12, rtol=0)

    def test_label_conditioned_distance_known_offset_and_membership_weight(self):
        source = torch.tensor([2.125, 2.625], dtype=torch.double).reshape(1, 1, 2, 1, 1)
        target = torch.tensor([2.25, 2.75], dtype=torch.double).reshape(1, 1, 2, 1, 1)
        grid = torch.zeros(1, 3, 1, 1, 1, dtype=torch.double)
        value = self.loss(source, target, source_grid=grid, target_grid=grid)
        self.assertAlmostEqual(float(value), 0.25 * 0.125 ** 2)
        mixed_source = torch.tensor([2.25, 3.875], dtype=torch.double).reshape(1, 1, 2, 1, 1)
        fixed_target = torch.tensor([2.75], dtype=torch.double).reshape(1, 1, 1, 1, 1)
        value = self.loss(mixed_source, fixed_target, source_grid=grid)
        self.assertAlmostEqual(float(value), 0.25 + 0.25 * 0.5 * 0.5 ** 2)

    def test_distance_ramp_recovers_sampling_position(self):
        volume = torch.tensor([2.125, 2.875], dtype=torch.double).reshape(1, 1, 2, 1, 1)
        target_grid = torch.tensor([0.2, 0, 0], dtype=torch.double).reshape(1, 3, 1, 1, 1)
        coordinate = torch.tensor(-0.4, dtype=torch.double, requires_grad=True)
        optimizer = torch.optim.SGD([coordinate], lr=2.0)
        initial_loss = None
        for iteration in range(40):
            optimizer.zero_grad()
            source_grid = torch.stack((coordinate, coordinate * 0, coordinate * 0)).reshape(1, 3, 1, 1, 1)
            value = self.loss(volume, volume, source_grid=source_grid, target_grid=target_grid)
            if initial_loss is None:
                initial_loss = float(value.detach())
            value.backward()
            optimizer.step()
        self.assertLess(abs(float(coordinate.detach()) - 0.2), 0.002)
        self.assertLess(float(value.detach()), initial_loss * 0.0001)

    def test_zero_and_tiny_memberships_have_finite_gradients(self):
        volume = torch.tensor([2.125, 3.625], dtype=torch.double).reshape(1, 1, 2, 1, 1)
        for coordinate in (-1.0, -1.0 + 1e-12, 1.0):
            grid = torch.tensor([coordinate, 0, 0], dtype=torch.double).reshape(1, 3, 1, 1, 1).requires_grad_()
            value = self.loss(volume, volume, source_grid=grid, target_grid=grid)
            self.assertTrue(torch.isfinite(value))
            gradient = torch.autograd.grad(value, grid)[0]
            self.assertTrue(torch.isfinite(gradient).all())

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
