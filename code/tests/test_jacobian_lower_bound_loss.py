import unittest

import numpy as np
import torch

from test_encoded_label_distance import loss_module, calculator_module, Config


class JacobianLowerBoundTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.shape = (5, 6, 7)
        self.identity = torch.stack(torch.meshgrid(
            *(torch.linspace(-1, 1, size, dtype=torch.double) for size in self.shape), indexing="ij"
        ))[None]
        self.zero = torch.zeros_like(self.identity)
        self.mask = torch.ones_like(self.zero[:, :1], dtype=torch.bool)
        self.loss = loss_module.ForegroundJacobianLowerBoundLoss()

    def affine_flow(self, matrix):
        matrix = torch.as_tensor(matrix, dtype=torch.double)
        return torch.einsum("ij,bjxyz->bixyz", matrix - torch.eye(3, dtype=torch.double), self.identity)

    def test_analytic_determinants_including_shear_and_rotation(self):
        for matrix in (
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[0.7, 0.3, 0.1], [0.2, 1.3, -0.2], [0.1, 0.4, 0.8]],
            [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
            [[-0.5, 0, 0], [0, 1, 0], [0, 0, 1]],
        ):
            with self.subTest(matrix=matrix):
                determinant = self.loss.determinant(self.affine_flow(matrix))
                torch.testing.assert_close(determinant, torch.full_like(determinant, np.linalg.det(matrix)))

    def test_identity_translation_and_positive_scaling_unpenalized(self):
        for flow in (self.zero, self.zero + 0.2, self.affine_flow(torch.diag(torch.tensor([0.5, 1.2, 0.8])))):
            self.assertEqual(float(self.loss(flow, flow, self.mask, self.mask)), 0)

    def test_known_negative_and_near_zero_determinants(self):
        for determinant in (-0.5, 0, 0.02, 0.1):
            flow = self.affine_flow(torch.diag(torch.tensor([determinant, 1., 1.], dtype=torch.double)))
            expected = max(0, 0.05 - determinant) ** 2
            self.assertAlmostEqual(float(self.loss(flow, flow, self.mask, self.mask)), expected)
            self.assertAlmostEqual(float(self.loss(flow, self.zero, self.mask, self.mask)), expected / 2)

    def test_physical_anisotropic_coordinate_equivalence(self):
        matrix = torch.tensor([[0.2, 0.4, 0.1], [0.3, 1.2, 0.5], [0.1, -0.2, 0.9]], dtype=torch.double)
        spacing = torch.tensor([1., 2., 4.], dtype=torch.double)
        extent = (torch.tensor(self.shape, dtype=torch.double) - 1) * spacing / 2
        physical_identity = self.identity * extent[None, :, None, None, None]
        displacement = torch.einsum("ij,bjxyz->bixyz", matrix - torch.eye(3), physical_identity)
        normalized = displacement / extent[None, :, None, None, None]
        determinants = self.loss.determinant(normalized)
        torch.testing.assert_close(determinants, torch.full_like(determinants, torch.linalg.det(matrix)))

    def test_empty_masks_dilution_and_outer_layer_exclusion(self):
        folded = self.affine_flow(torch.diag(torch.tensor([-0.5, 1., 1.])))
        empty = torch.zeros_like(self.mask)
        value = self.loss(folded.requires_grad_(), self.zero, empty, empty)
        self.assertEqual(float(value.detach()), 0)
        self.assertTrue(torch.isfinite(torch.autograd.grad(value, folded)[0]).all())
        border = torch.ones_like(empty)
        border[:, :, 1:-1, 1:-1, 1:-1] = False
        self.assertEqual(float(self.loss(folded, self.zero, border, empty).detach()), 0)
        localized = torch.zeros_like(self.zero)
        localized[:, 0, 2] = -1
        determinants = self.loss.determinant(localized)
        expected = torch.relu(0.05 - determinants).square().mean() / 2
        torch.testing.assert_close(self.loss(localized, self.zero, self.mask, self.mask), expected)

    def test_symmetry_and_batch_averaging(self):
        first = self.affine_flow(torch.diag(torch.tensor([-0.2, 1., 1.])))
        second = self.affine_flow(torch.diag(torch.tensor([0.02, 1., 1.])))
        value = self.loss(first, second, self.mask, self.mask)
        torch.testing.assert_close(value, self.loss(second, first, self.mask, self.mask))
        torch.testing.assert_close(value, self.loss(
            first.repeat(2,1,1,1,1), second.repeat(2,1,1,1,1),
            self.mask.repeat(2,1,1,1,1), self.mask.repeat(2,1,1,1,1),
        ))

    def test_numerical_gradients_both_directions(self):
        first = (self.affine_flow(torch.diag(torch.tensor([-0.2,1.,1.]))) + torch.rand_like(self.zero) * 0.001).requires_grad_()
        second = (self.affine_flow(torch.diag(torch.tensor([0.02,1.,1.]))) + torch.rand_like(self.zero) * 0.001).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(
            lambda positive, negative: self.loss(positive, negative, self.mask, self.mask),
            (first, second), fast_mode=True,
        ))

    def test_gradient_descent_increases_folded_determinant(self):
        determinant = torch.tensor(-0.5, dtype=torch.double, requires_grad=True)
        optimizer = torch.optim.SGD([determinant], lr=0.1)
        for iteration in range(30):
            optimizer.zero_grad()
            direction = torch.zeros_like(self.identity)
            direction[:, 0] = self.identity[:, 0]
            flow = (determinant - 1) * direction
            value = self.loss(flow, flow, self.mask, self.mask)
            value.backward()
            if iteration == 0:
                self.assertLess(float(determinant.grad), 0)
            optimizer.step()
        self.assertGreater(float(determinant.detach()), 0.049)

    def test_calculator_opt_in_and_legacy_default(self):
        calculator = calculator_module.LossCalculator(Config(
            jacobianLoss="ForegroundJacobianLowerBound", jacobianLossFactor=0.01,
            jacobianLossOptions={"margin": 0.05},
        ))
        first = self.affine_flow(torch.diag(torch.tensor([-0.5,1.,1.]))).requires_grad_()
        second = self.affine_flow(torch.diag(torch.tensor([-0.2,1.,1.]))).requires_grad_()
        labels = torch.full_like(self.mask, 2.25, dtype=torch.double)
        labels[:, :, 0] = 1.25
        calculator.calculateLoss(first, second, [labels[0]], self.identity, labels, self.identity, labels, [labels[0]])
        value = calculator.lossWrapper.getUnweightedLoss("jacobianLoss")
        torch.testing.assert_close(value, self.loss(first, second, labels.floor() > 1, labels.floor() > 1))
        for gradient in torch.autograd.grad(value, (first, second)):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0)
        legacy = calculator_module.LossCalculator(Config())
        self.assertIsInstance(legacy.defFieldJacobianLoss, loss_module.JacobianLoss)
        one_hot = torch.cat((torch.zeros_like(labels), torch.ones_like(labels)), dim=1)
        calculator.labelsAreEncodedDistances = False
        subject, atlas = calculator._fixedForegroundMasks([one_hot[0]], self.identity, one_hot)
        self.assertTrue(subject.all() and atlas.all())

    def test_invalid_margin_and_shapes(self):
        for margin in (-0.1, 1, float("nan"), True):
            with self.subTest(margin=margin), self.assertRaises(ValueError):
                loss_module.ForegroundJacobianLowerBoundLoss(margin)
        with self.assertRaises(ValueError):
            self.loss.determinant(torch.zeros(1,3,2,3,3))


if __name__ == "__main__":
    unittest.main()
