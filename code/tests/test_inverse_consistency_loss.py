import unittest

import torch

from test_encoded_label_distance import loss_module, calculator_module, Config, Transformation


class ForegroundInverseConsistencyLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(21)
        self.flow = torch.zeros(1, 3, 5, 6, 7, dtype=torch.double)
        self.mask = torch.ones_like(self.flow[:, :1], dtype=torch.bool)
        self.loss = loss_module.ForegroundInverseConsistencyLoss([2, 3, 4])

    def test_identity_zero_loss_and_gradients(self):
        positive = self.flow.clone().requires_grad_()
        negative = self.flow.clone().requires_grad_()
        value = self.loss(positive, negative, self.mask, self.mask)
        self.assertEqual(float(value.detach()), 0)
        for gradient in torch.autograd.grad(value, (positive, negative)):
            torch.testing.assert_close(gradient, torch.zeros_like(gradient))

    def test_inverse_translations_and_affine_maps(self):
        positive = self.flow.clone()
        positive[:, 0] = 0.5
        self.assertAlmostEqual(float(self.loss(positive, -positive, self.mask, self.mask)), 0)
        identity = Transformation(self.flow.shape).identityTransform.double()[None]
        self.assertAlmostEqual(float(self.loss(0.2 * identity, (1 / 1.2 - 1) * identity, self.mask, self.mask)), 0, places=12)

    def test_anisotropic_huber_value(self):
        positive = self.flow.clone()
        positive[:, 0] = 0.5
        positive[:, 1] = 0.4
        norm = (2 ** 2 + 3 ** 2) ** 0.5
        self.assertAlmostEqual(float(self.loss(positive, self.flow, self.mask, self.mask)), norm - 0.5)
        small = positive * 0.1
        self.assertAlmostEqual(float(self.loss(small, self.flow, self.mask, self.mask)), 0.5 * (norm * 0.1) ** 2)

    def test_foreground_exclusion_empty_and_out_of_bounds(self):
        positive = self.flow.clone()
        positive[:, 0, 0] = 0.2
        mask = self.mask.clone()
        mask[:, :, 0] = False
        self.assertEqual(float(self.loss(positive, self.flow, mask, mask)), 0)
        positive.requires_grad_()
        empty = torch.zeros_like(mask)
        value = self.loss(positive, self.flow, empty, empty)
        self.assertEqual(float(value.detach()), 0)
        self.assertTrue(torch.isfinite(torch.autograd.grad(value, positive)[0]).all())
        invalid = (self.flow + 3).requires_grad_()
        value = self.loss(invalid, invalid, self.mask, self.mask)
        self.assertEqual(float(value.detach()), 0)
        self.assertTrue(torch.isfinite(torch.autograd.grad(value, invalid)[0]).all())

    def test_direction_and_batch_symmetry(self):
        positive = self.flow + torch.rand_like(self.flow) * 0.04
        negative = self.flow - torch.rand_like(self.flow) * 0.03
        value = self.loss(positive, negative, self.mask, self.mask)
        torch.testing.assert_close(value, self.loss(negative, positive, self.mask, self.mask))
        torch.testing.assert_close(value, self.loss(
            positive.repeat(2, 1, 1, 1, 1), negative.repeat(2, 1, 1, 1, 1),
            self.mask.repeat(2, 1, 1, 1, 1), self.mask.repeat(2, 1, 1, 1, 1),
        ))

    def test_numerical_gradients(self):
        positive = (torch.rand(1, 3, 3, 3, 3, dtype=torch.double) * 0.01 + 0.02).requires_grad_()
        negative = (-torch.rand_like(positive) * 0.01 - 0.015).requires_grad_()
        mask = torch.ones_like(positive[:, :1], dtype=torch.bool)
        self.assertTrue(torch.autograd.gradcheck(
            lambda first, second: self.loss(first, second, mask, mask), (positive, negative), fast_mode=True,
        ))

    def test_optimization_reduces_composition_error(self):
        translation = torch.tensor(0.05, dtype=torch.double, requires_grad=True)
        optimizer = torch.optim.SGD([translation], lr=0.01)
        direction = torch.zeros_like(self.flow)
        direction[:, 0] = 1
        for iteration in range(40):
            optimizer.zero_grad()
            value = self.loss(translation * direction, self.flow, self.mask, self.mask)
            value.backward()
            optimizer.step()
        self.assertLess(abs(float(translation.detach())), 0.0001)

    def test_calculator_configuration_and_mask_decoding(self):
        calculator = calculator_module.LossCalculator(Config(
            inverseConsistencyLoss="ForegroundInverseConsistency",
            inverseConsistencyOptions={"delta_mm": 1.0},
            defDieldInverseConsistencyLossFactor=0.001,
            registrationGridSpacing=[2, 3, 4],
        ))
        self.assertIsInstance(calculator.defFieldInverseConsistencyLoss, loss_module.ForegroundInverseConsistencyLoss)
        self.assertEqual(calculator.lossWrapper.getLossFactor("defFieldInverseConsistencyLoss"), 0.001)
        identity = Transformation(self.flow.shape).identityTransform.double()[None]
        positive = (self.flow + 0.01).requires_grad_()
        negative = (self.flow - 0.007).requires_grad_()
        labels = torch.full_like(self.mask, 2.25, dtype=torch.double)
        labels[:, :, 0] = 1.25
        calculator.calculateLoss(positive, negative, [labels[0]], identity, labels, identity, labels, [labels[0]])
        value = calculator.lossWrapper.getUnweightedLoss("defFieldInverseConsistencyLoss")
        expected = self.loss(positive, negative, labels.floor() > 1, labels.floor() > 1)
        torch.testing.assert_close(value, expected)
        for gradient in torch.autograd.grad(value, (positive, negative)):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0)
        legacy = calculator_module.LossCalculator(Config())
        self.assertIsInstance(legacy.defFieldInverseConsistencyLoss, loss_module.MissingCorrespondencesLoss)

    def test_validation(self):
        for spacing in (None, [0, 1, 1], [1, 1]):
            with self.subTest(spacing=spacing), self.assertRaises(ValueError):
                loss_module.ForegroundInverseConsistencyLoss(spacing)
        with self.assertRaises(ValueError):
            loss_module.ForegroundInverseConsistencyLoss([1, 1, 1], delta_mm=0)


if __name__ == "__main__":
    unittest.main()
