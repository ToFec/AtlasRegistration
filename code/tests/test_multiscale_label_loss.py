import unittest

import torch
import torch.nn.functional as functional

from test_encoded_label_distance import loss_module, calculator_module, Config, Transformation


class MultiscaleLabelLossTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.shape = (17, 9, 9)
        axes = [torch.linspace(-1, 1, size, dtype=torch.double) for size in self.shape]
        self.identity = torch.stack(torch.meshgrid(*axes, indexing="ij"))[None]
        self.source = torch.ones(1, 1, *self.shape, dtype=torch.double) * 1.25
        self.source[:, :, 5:8, 2:7, 2:7] = 2.25
        self.target = torch.ones_like(self.source) * 1.25
        self.target[:, :, 9:12, 2:7, 2:7] = 2.25
        self.loss = loss_module.EncodedLabelDistanceLoss(
            coarse_weight=1, coarse_sigmas=[2.0], coarse_downsample=2,
        )

    def test_disabled_matches_existing_fine_loss(self):
        default = loss_module.EncodedLabelDistanceLoss()
        disabled = loss_module.EncodedLabelDistanceLoss(coarse_weight=0)
        torch.testing.assert_close(default(self.source, self.target), disabled(self.source, self.target))

    def test_identical_inputs_have_zero_full_loss_and_grid_gradients(self):
        grid = self.identity.clone().requires_grad_()
        other = self.identity.clone().requires_grad_()
        value = self.loss(self.source, self.source, source_grid=grid, target_grid=other)
        self.assertAlmostEqual(float(value.detach()), 0, places=12)
        for gradient in torch.autograd.grad(value, (grid, other)):
            torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=1e-12, rtol=0)

    def test_disjoint_structures_have_coarse_attraction(self):
        shift = torch.tensor(0.0, dtype=torch.double, requires_grad=True)
        direction = torch.zeros_like(self.identity)
        direction[:, 0] = 1
        self.loss.setIgnoreBackground(True)
        value = self.loss._coarse_loss(
            self.source[0, 0], self.target[0, 0], (self.identity + shift * direction)[0],
            None, None, None, self.shape, None,
        )
        gradient = torch.autograd.grad(value, shift)[0]
        self.assertGreater(float(gradient), 0)
        improved = self.loss._coarse_loss(
            self.source[0, 0], self.target[0, 0], (self.identity - 0.02 * direction)[0],
            None, None, None, self.shape, None,
        )
        self.assertLess(float(improved), float(value.detach()))

    def test_label_ids_do_not_change_values_or_gradients(self):
        grid = (self.identity * 0.9).requires_grad_()
        original = self.loss(self.source, self.target, source_grid=grid)
        source = torch.where(self.source.floor() == 2, self.source + 19, self.source)
        target = torch.where(self.target.floor() == 2, self.target + 19, self.target)
        permuted = self.loss(source, target, source_grid=grid)
        torch.testing.assert_close(original, permuted)
        torch.testing.assert_close(torch.autograd.grad(original, grid)[0], torch.autograd.grad(permuted, grid)[0])

    def test_coarse_coordinate_conversion_matches_affine_mesh(self):
        base = self.identity[0] * torch.tensor([0.6, 0.8, -0.7])[:, None, None, None] + 0.1
        converted = self.loss._registration_grid(self.source[0, 0], base, base, self.shape)
        torch.testing.assert_close(converted, self.identity[0])

    def test_separable_smoothing_matches_full_3d_gaussian(self):
        torch.manual_seed(42)
        volume = torch.rand(1, 1, 5, 6, 7, dtype=torch.double)
        sigma = 0.7
        radius = 3
        coordinates = torch.arange(-radius, radius + 1, dtype=torch.double)
        kernel = torch.exp(-0.5 * (coordinates / sigma).square())
        kernel = kernel / kernel.sum()
        full_kernel = kernel[:, None, None] * kernel[None, :, None] * kernel[None, None, :]
        expected = functional.conv3d(
            functional.pad(volume, [radius] * 6, mode="replicate"), full_kernel[None, None],
        )
        torch.testing.assert_close(self.loss._smooth_mask(volume, sigma), expected)

    def test_coarse_gradient_matches_finite_differences(self):
        grid = (self.identity * 0.81 + 0.013)[0].requires_grad_()
        loss = loss_module.EncodedLabelDistanceLoss(coarse_weight=1, coarse_sigmas=[1.0])
        self.assertTrue(torch.autograd.gradcheck(
            lambda coordinates: loss._coarse_loss(
                self.source[0, 0], self.target[0, 0], coordinates,
                None, None, None, grid.shape[1:], None,
            ), (grid,), fast_mode=True,
        ))

    def test_disjoint_structure_translation_optimization_reduces_coarse_loss(self):
        shift = torch.tensor(0.0, dtype=torch.double, requires_grad=True)
        optimizer = torch.optim.SGD([shift], lr=0.05)
        direction = torch.zeros_like(self.identity[0])
        direction[0] = 1
        self.loss.setIgnoreBackground(True)
        first_loss = None
        for iteration in range(30):
            optimizer.zero_grad()
            value = self.loss._coarse_loss(
                self.source[0, 0], self.target[0, 0], self.identity[0] + shift * direction,
                None, None, None, self.shape, None,
            )
            if first_loss is None:
                first_loss = float(value.detach())
            value.backward()
            optimizer.step()
        self.assertLess(float(value.detach()), first_loss * 0.1)
        self.assertLess(abs(float(shift.detach()) + 0.5), 0.1)

    def test_masks_empty_foreground_and_invalid_options(self):
        self.assertEqual(float(self.loss(self.source, self.target, mask=torch.zeros_like(self.source))), 0)
        self.loss.setIgnoreBackground(True)
        background = torch.ones_like(self.source) * 1.25
        self.assertEqual(float(self.loss(background, background)), 0)
        for options in ({"coarse_weight": -1}, {"coarse_sigmas": []}, {"coarse_sigmas": [0]}, {"coarse_downsample": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                loss_module.EncodedLabelDistanceLoss(**options)

    def test_calculator_uses_base_meshes_for_native_sized_sources(self):
        calculator = calculator_module.LossCalculator(Config(
            labelSimilarityFactor=1, labelSimilarityFactorAtlasSpace=1,
            imageSpaceLabelSimFactor=1, atlasSpaceLabelSimFactor=1,
            encodedLabelDistanceOptions={"coarse_weight": 0.1, "coarse_sigmas": [1.0]},
        ))
        identity = Transformation((2, 1, 3, 3, 3)).identityTransform.double()[None].expand(2, -1, -1, -1, -1)
        labels = [self.source[0], self.target[0]]
        atlas = torch.ones(2, 1, 3, 3, 3, dtype=torch.double) * 2.25
        positive = torch.full_like(identity, 0.013, requires_grad=True)
        negative = torch.full_like(identity, -0.017, requires_grad=True)
        calculator.calculateLoss(positive, negative, labels, identity, atlas, identity, atlas, labels)
        total = sum(calculator.lossWrapper.getWeightedLoss(name) for name in calculator.lossWrapper.getLossNames())
        total.backward()
        self.assertTrue(torch.isfinite(positive.grad).all())
        self.assertTrue(torch.isfinite(negative.grad).all())


if __name__ == "__main__":
    unittest.main()
