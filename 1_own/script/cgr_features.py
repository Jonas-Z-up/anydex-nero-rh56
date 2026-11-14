"""Shared NumPy feature convention for future RH56F1 training and inference.

Matches robot_inspire.py:get_graspgroup_features in graspnet/AnyDexGrasp.
Input is the first 480 channels of stage3_grasp_features (raw logits),
not stage3_grasp_scores/normalized_grasp_widths (sigmoid outputs).
"""

import numpy as np


FEATURE_CONVENTION = "anydex_raw_logits_2x48x5_flip24_then_roll_minus_angle_v1"


def canonicalize_grasp_features(raw_logits, angle_classes, if_flip=None):
    """Swap opposing angle halves if flipped, then rotate both 48x5 blocks.

    angle_classes are the decoder's original 48-bin indices, NOT radians or
    the training JSON's 12-bin two_fingers_pose_angle_type. A future training
    loader must call this same function on raw data, or load already prepared
    grasp_preds_features directly; never normalize those prepared features twice.
    if_flip describes a pose flip already performed by the caller; this function
    only transforms features and never changes a grasp pose.
    """
    raw = np.asarray(raw_logits, dtype=np.float32)
    angles = np.asarray(angle_classes)
    if raw.ndim != 2 or raw.shape[1] != 480 or not np.isfinite(raw).all():
        raise ValueError("Expected finite Nx480 raw score/width logits")
    if angles.shape != (len(raw),) or angles.dtype.kind not in "iu" or np.any((angles < 0) | (angles >= 48)):
        raise ValueError("Expected one integer angle class in 0..47 per feature row")
    flips = np.zeros(len(raw), dtype=bool) if if_flip is None else np.asarray(if_flip)
    if flips.shape != (len(raw),) or not np.isin(flips, [0, 1]).all():
        raise ValueError("Expected one boolean flip flag per feature row")
    blocks = raw.reshape(-1, 2, 48, 5).copy()
    for i, (angle, flipped) in enumerate(zip(angles, flips)):
        if flipped:
            blocks[i] = np.roll(blocks[i], 24, axis=1)
        blocks[i] = np.roll(blocks[i], -int(angle), axis=1)
    return blocks.reshape(-1, 480)
