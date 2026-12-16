import unittest

import torch

from test_encoded_label_distance import loss_module, calculator_module, Config, Transformation


class LocalNCCTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        torch.set_num_threads(2)
        self.source = torch.randn(1, 1, 7, 8, 9, dtype=torch.double)
        self.loss = loss_module.LocalNCCLoss(window_size=3)

    def test_identity_affine_intensity_and_anticorrelation(self):
        self.assertAlmostEqual(float(self.loss(self.source, self.source)), 0, places=12)
        self.assertAlmostEqual(float(self.loss(self.source, self.source * 2.5 + 3)), 0, places=12)
        self.assertAlmostEqual(float(self.loss(self.source, -self.source)), 1, places=12)

    def test_batch_average_independent_of_batch_size(self):
        target = self.source + torch.randn_like(self.source) * 0.5
        value = self.loss(self.source, target)
        torch.testing.assert_close(value, self.loss(self.source.repeat(2, 1, 1, 1, 1), target.repeat(2, 1, 1, 1, 1)))

    def test_mask_excludes_samples_from_statistics_and_gradients(self):
        target = self.source.clone()
        mask = torch.ones_like(target)
        mask[:, :, 2:5, 2:5, 2:5] = 0
        target[:, :, 2:5, 2:5, 2:5] = 1e6
        target.requires_grad_()
        value = self.loss(self.source, target, mask)
        self.assertAlmostEqual(float(value.detach()), 0, places=12)
        gradient = torch.autograd.grad(value, target)[0]
        self.assertEqual(float(gradient[mask == 0].abs().max()), 0)

    def test_empty_and_constant_windows_finite_zero(self):
        source = torch.ones_like(self.source, requires_grad=True)
        for mask in (None, torch.zeros_like(source)):
            value = self.loss(source, source, mask)
            self.assertEqual(float(value.detach()), 0)
            self.assertTrue(torch.isfinite(torch.autograd.grad(value, source)[0]).all())

    def test_matches_explicit_window_reference(self):
        target = self.source * 0.6 + torch.randn_like(self.source) * 0.4
        values = []
        for first in range(1, 6):
            for second in range(1, 7):
                for third in range(1, 8):
                    source = self.source[0, 0, first-1:first+2, second-1:second+2, third-1:third+2].flatten()
                    reference = target[0, 0, first-1:first+2, second-1:second+2, third-1:third+2].flatten()
                    source, reference = source - source.mean(), reference - reference.mean()
                    correlation = (source * reference).sum() / (source.square().sum() * reference.square().sum()).sqrt()
                    values.append((1 - correlation) / 2)
        loss = loss_module.LocalNCCLoss(window_size=3, min_valid_fraction=1)
        reference_loss = loss(self.source, target)
        torch.testing.assert_close(reference_loss, torch.stack(values).mean())

    def test_numerical_gradients(self):
        source = self.source[:, :, :3, :3, :3].clone().requires_grad_()
        target = torch.randn_like(source)
        self.assertTrue(torch.autograd.gradcheck(self.loss, (source, target), fast_mode=True))

    def test_calculator_foreground_and_deformation_gradients(self):
        calculator = calculator_module.LossCalculator(Config(
            similarityLoss="LocalNCC", similarityFactor=0.01,
            localNCCOptions={"window_size": 3},
        ))
        identity = Transformation((1, 1, 7, 8, 9)).identityTransform.double()[None]
        flow = torch.full_like(identity, 0.017, requires_grad=True)
        labels = torch.full_like(self.source, 2.25)
        labels[:, :, 0] = 1.25
        target = self.source + 0.2 * torch.randn_like(self.source)
        calculator.calculateLoss(flow, -flow, [target[0]], identity, self.source, identity, labels, [labels[0]])
        value = calculator.lossWrapper.getWeightedLoss("sim_loss")
        gradient = torch.autograd.grad(value, flow)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0)
        foreground = calculator._intensityForegroundMask(labels, [labels[0]], identity, identity)
        self.assertFalse(foreground[:, :, 0].any())
        torch.testing.assert_close(
            calculator._getImageSpaceSimilarityLoss(self.source, target),
            calculator._getImageSpaceSimilarityLoss(self.source.repeat(2,1,1,1,1), target.repeat(2,1,1,1,1)),
        )

    def test_options_validation(self):
        for options in ({"window_size": 2}, {"window_size": True}, {"min_valid_fraction": 0},
                        {"variance_epsilon": -1}, {"max_window_loss": 2}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                loss_module.LocalNCCLoss(**options)

    def test_intensity_shift_optimization_improves_alignment(self):
        identity = Transformation((1, 1, 7, 8, 9)).identityTransform.double()[None]
        transform = Transformation()
        shift = torch.tensor(0.06, dtype=torch.double, requires_grad=True)
        direction = torch.zeros_like(identity)
        direction[:, 0] = 1
        optimizer = torch.optim.SGD([shift], lr=0.005)
        first_loss = None
        for iteration in range(160):
            optimizer.zero_grad()
            warped = transform.sampleImage(self.source, identity + shift * direction)
            value = self.loss(warped, self.source)
            if first_loss is None:
                first_loss = float(value.detach())
            value.backward()
            optimizer.step()
        self.assertLess(abs(float(shift.detach())), 0.006)
        self.assertLess(float(value.detach()), first_loss * 0.01)


if __name__ == "__main__":
    unittest.main()
