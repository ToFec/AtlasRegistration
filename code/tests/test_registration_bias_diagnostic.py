import importlib.util
from pathlib import Path
import unittest

import numpy as np
import SimpleITK as sitk
import torch


diagnostic_path = Path(__file__).resolve().parents[2] / "imagesCodeAnalysis" / "analyze_registration_bias.py"
spec = importlib.util.spec_from_file_location("registration_bias_diagnostic", diagnostic_path)
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


class RegistrationBiasDiagnosticTests(unittest.TestCase):
    def test_relabeling_preserves_fractional_distances_and_background(self):
        encoded = torch.tensor([1.25, 2.5, 3.75, 4.0])
        result = diagnostic.relabel_encoded(encoded, [0, 3, 1, 2])
        torch.testing.assert_close(result, torch.tensor([1.25, 4.5, 2.75, 3.0]))
        torch.testing.assert_close(result - result.floor(), encoded - encoded.floor())

    def test_ncc_ignores_common_affine_intensity_change(self):
        source = torch.tensor([1.0, 2.0, 4.0, 8.0])
        self.assertAlmostEqual(float(diagnostic.ncc_loss(source, source * 3 + 7)), 0.0, places=6)

    def test_dice_is_invariant_to_consistent_label_permutation(self):
        source = np.array([0, 1, 2, 2, 1])
        target = np.array([0, 1, 1, 2, 2])
        mapping = np.array([0, 2, 1])
        self.assertEqual(
            diagnostic.dice(source, target, 1),
            diagnostic.dice(mapping[source], mapping[target], 2),
        )

    def test_mesh_geometry_matches_oblique_physical_coordinates(self):
        image = sitk.Image([7, 8, 9], sitk.sitkFloat32)
        image.SetOrigin((5.0, -3.0, 11.0))
        image.SetSpacing((0.5, 1.0, 2.0))
        image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
        origin = torch.tensor([1.0, -2.0, 12.0])
        spacing = [1.0, 1.0, 1.0]
        mesh = torch.empty(1, 3, 3, 4, 5)
        for index in np.ndindex(3, 4, 5):
            point = tuple(float(origin[axis]) + index[axis] for axis in range(3))
            continuous = np.array(image.TransformPhysicalPointToContinuousIndex(point))
            normalized = continuous / (np.array(image.GetSize()) - 1) * 2 - 1
            mesh[(0, slice(None)) + index] = torch.tensor(normalized)
        error = diagnostic.mesh_geometry_error(mesh, image, origin, spacing)
        self.assertLess(error, 1e-6)


if __name__ == "__main__":
    unittest.main()
