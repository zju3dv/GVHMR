import unittest

import numpy as np
import torch

from hmr4d.utils.eval.eval_utils import compute_camcoord_metrics


class MaskedAccelerationTest(unittest.TestCase):
    def setUp(self):
        target = torch.eye(3).repeat(7, 1, 1)
        pred = target.clone()
        # Only one joint moves, at constant velocity relative to the pelvis.
        pred[:, 0, 0] += torch.arange(7)
        self.batch = dict(pred_j3d=pred, target_j3d=target, pred_verts=pred, target_verts=target)

    def test_gap_does_not_create_acceleration(self):
        mask = torch.tensor([True, True, True, False, True, True, True])
        result = compute_camcoord_metrics(self.batch, mask=mask)
        np.testing.assert_array_equal(result["accel"], [0., 0.])
        self.assertEqual(len(result["mpjpe"]), 6)

    def test_all_frames_valid_matches_unmasked(self):
        all_valid = compute_camcoord_metrics(self.batch, mask=torch.ones(7, dtype=torch.bool))
        unmasked = compute_camcoord_metrics(self.batch)
        np.testing.assert_array_equal(unmasked["accel"], np.zeros(5))
        for key in unmasked:
            np.testing.assert_allclose(all_valid[key], unmasked[key])
