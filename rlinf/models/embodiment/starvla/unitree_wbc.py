# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from StarVLA (MIT). See LICENSE.starvla in the starvla package.

"""Unitree action_mapping, se3_utils and RTC transforms from starvla_action_adapter."""

import numpy as np
from scipy.spatial.transform import Rotation

# Action slice definitions
SLICES = {
    "left_xyz_rotvec": slice(0, 6),
    "left_gripper": slice(6, 7),
    "left_fig6d": slice(7, 13),
    "right_xyz_rotvec": slice(13, 19),
    "right_gripper": slice(19, 20),
    "right_fig6d": slice(20, 26),
    "waist_joint": slice(26, 29),
    "torso_joint": slice(29, 32),
    "base_vx_vy": slice(32, 34),
    "base_vw": slice(34, 35),
    "base_rotvec": slice(35, 41),  # EXPANDED: relative xyz [35:38] + axis-angle [38:41]
    "height": slice(41, 42),
    "left_leg_joint": slice(42, 48),
    "right_leg_joint": slice(48, 54),
}

# State layout: 60 dimensions
# EE state uses xyz + rotation-6D, while action keeps xyz + rotvec.
STATE_SLICES = {
    "left_xyz_rot6d": slice(0, 9),
    "left_gripper": slice(9, 10),
    "left_fig6d": slice(10, 16),
    "right_xyz_rot6d": slice(16, 25),
    "right_gripper": slice(25, 26),
    "right_fig6d": slice(26, 32),
    "waist_joint": slice(32, 35),
    "torso_joint": slice(35, 38),
    "base_vx_vy": slice(38, 40),
    "base_vw": slice(40, 41),
    "base_rotvec": slice(41, 47),
    "height": slice(47, 48),
    "left_leg_joint": slice(48, 54),
    "right_leg_joint": slice(54, 60),
}


def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Convert rotation vector (axis-angle) to rotation matrix.

    Args:
        rotvec: (..., 3) rotation vectors
    Returns:
        (..., 3, 3) rotation matrices
    """
    shape = rotvec.shape[:-1]
    rotvec_flat = rotvec.reshape(-1, 3)
    R = Rotation.from_rotvec(rotvec_flat).as_matrix()
    return R.reshape(*shape, 3, 3)


def matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to rotation vector (axis-angle).

    Args:
        R: (..., 3, 3) rotation matrices
    Returns:
        (..., 3) rotation vectors
    """
    shape = R.shape[:-2]
    R_flat = R.reshape(-1, 3, 3)
    rotvec = Rotation.from_matrix(R_flat).as_rotvec()
    return rotvec.reshape(*shape, 3)


def matrix_to_rot6d(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to 6D representation.

    Uses the first two matrix columns in column-major order:
    [R00, R10, R20, R01, R11, R21].
    """
    first_two_cols = R[..., :, :2]
    return np.swapaxes(first_two_cols, -1, -2).reshape(*R.shape[:-2], 6)


def pose_to_se3(xyz: np.ndarray, rot_matrix: np.ndarray) -> np.ndarray:
    """Build SE(3) homogeneous matrix from position and rotation.

    Args:
        xyz: (..., 3) positions
        rot_matrix: (..., 3, 3) rotation matrices
    Returns:
        (..., 4, 4) SE(3) matrices
    """
    shape = xyz.shape[:-1]
    T = np.zeros((*shape, 4, 4), dtype=np.float64)
    T[..., :3, :3] = rot_matrix
    T[..., :3, 3] = xyz
    T[..., 3, 3] = 1.0
    return T


def se3_inverse(T: np.ndarray) -> np.ndarray:
    """Compute inverse of SE(3) matrix efficiently.

    For SE(3): T_inv = [[R^T, -R^T @ t], [0, 1]]

    Args:
        T: (..., 4, 4) SE(3) matrices
    Returns:
        (..., 4, 4) inverse SE(3) matrices
    """
    R = T[..., :3, :3]
    t = T[..., :3, 3:]
    R_T = np.swapaxes(R, -2, -1)

    shape = T.shape[:-2]
    T_inv = np.zeros((*shape, 4, 4), dtype=T.dtype)
    T_inv[..., :3, :3] = R_T
    T_inv[..., :3, 3:] = -R_T @ t
    T_inv[..., 3, 3] = 1.0
    return T_inv


WBC_IMAGE_ROLES = ["head_left", "cam_wrist_left", "cam_wrist_right"]


def build_unitree_fullbody_action_mask() -> np.ndarray:
    """Select the trained Unitree slots, including both grippers and the base command."""
    mask = np.zeros(54, dtype=bool)
    for slot in (
        "left_xyz_rotvec",
        "left_gripper",
        "right_xyz_rotvec",
        "right_gripper",
        "waist_joint",
        "left_leg_joint",
        "right_leg_joint",
        "base_vx_vy",
        "base_vw",
        "height",
    ):
        mask[SLICES[slot]] = True
    return mask


def _rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """(...,6) rot6d -> (...,3,3) via Gram-Schmidt (same convention as
    `se3_utils.matrix_to_rot6d`'s inverse)."""
    shape = rot6d.shape[:-1]
    r = rot6d.reshape(-1, 6)
    a1, a2 = r[:, 0:3], r[:, 3:6]
    b1 = a1 / (np.linalg.norm(a1, axis=1, keepdims=True) + 1e-8)
    dot = np.sum(b1 * a2, axis=1, keepdims=True)
    b2 = a2 - dot * b1
    b2 = b2 / (np.linalg.norm(b2, axis=1, keepdims=True) + 1e-8)
    b3 = np.cross(b1, b2, axis=1)
    R = np.stack([b1, b2, b3], axis=-1)
    return R.reshape(*shape, 3, 3)


def _compose_ee9(anchor_9: np.ndarray, rel_6_chunk: np.ndarray) -> np.ndarray:
    """Compose a (T,6) xyz+rotvec relative action chunk onto a (9,) xyz+rot6d
    absolute state anchor (EE convention: STATE_SLICES["*_xyz_rot6d"]).

    Returns (T,9) absolute xyz+rot6d.
    """
    xyz_curr = anchor_9[:3]
    R_curr = _rot6d_to_matrix(anchor_9[3:9].reshape(1, 6))[0]
    T_curr = pose_to_se3(xyz_curr, R_curr)  # (4,4)

    R_rel = rotvec_to_matrix(rel_6_chunk[:, 3:6])  # (T,3,3)
    T_rel = pose_to_se3(rel_6_chunk[:, :3], R_rel)  # (T,4,4)
    T_abs = T_curr @ T_rel  # (T,4,4) broadcast

    xyz_abs = T_abs[:, :3, 3]
    rot6d_abs = matrix_to_rot6d(T_abs[:, :3, :3])
    return np.concatenate([xyz_abs, rot6d_abs], axis=1).astype(np.float32)


def encode_executed_actions(actions: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Invert WBC decoding for [B,H,40] commands against [B,60] initial states."""
    if (
        actions.ndim != 3
        or actions.shape[-1] != 40
        or anchors.shape != (len(actions), 60)
    ):
        raise ValueError(
            f"Expected WBC [B,H,40] and [B,60], got {actions.shape} and {anchors.shape}"
        )
    batch, horizon, _ = actions.shape
    encoded = np.zeros((batch, horizon, 54), dtype=np.float32)
    for i, side in enumerate(("left", "right")):
        # Every pose in a chunk is relative to the same measured SE(3) anchor.
        start = anchors[:, STATE_SLICES[f"{side}_xyz_rot6d"]]
        pose = actions[..., i * 6 : i * 6 + 6]
        base = pose_to_se3(start[:, :3], _rot6d_to_matrix(start[:, 3:]))
        rotation = Rotation.from_euler("xyz", pose[..., 3:].reshape(-1, 3)).as_matrix()
        absolute = pose_to_se3(pose[..., :3], rotation.reshape(batch, horizon, 3, 3))
        relative = se3_inverse(base)[:, None] @ absolute
        encoded[..., SLICES[f"{side}_xyz_rotvec"]] = np.concatenate(
            (relative[..., :3, 3], matrix_to_rotvec(relative[..., :3, :3])), axis=-1
        )
        encoded[..., SLICES[f"{side}_gripper"]] = actions[..., 12 + i : 13 + i]
        encoded[..., SLICES[f"{side}_leg_joint"]] = actions[
            ..., 14 + 6 * i : 20 + 6 * i
        ]
    encoded[..., SLICES["waist_joint"]] = actions[..., 26:29]
    encoded[..., SLICES["base_vx_vy"]] = actions[..., 29:31]
    encoded[..., SLICES["base_vw"]] = actions[..., 31:32]
    encoded[..., SLICES["height"]] = actions[..., 32:33]
    return encoded


def normalize_executed_actions(
    encoded: np.ndarray,
    offset: np.ndarray,
    scale: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Normalize active action dimensions; inactive or constant slots stay zero."""
    width = len(offset)
    if encoded.shape[-1] != width or scale.shape != (width,) or mask.shape != (width,):
        raise ValueError(
            f"Expected action width {width} with matching statistics and mask, "
            f"got {encoded.shape[-1]}, {scale.shape} and {mask.shape}."
        )
    normalized = np.zeros_like(encoded, dtype=np.float32)
    active = mask.astype(bool) & (scale != 0)
    normalized[..., active] = (encoded[..., active] - offset[active]) / scale[active]
    return normalized


def reanchor_relative_prefix(
    prefix_norm: np.ndarray,  # (d, 54) normalized action prefix, relative to old_state_unnorm
    old_state_unnorm: np.ndarray,  # (60,) state anchor the prefix was originally computed against
    new_state_unnorm: np.ndarray,  # (60,) state anchor the upcoming RTC forward pass conditions on
    offset: np.ndarray,  # (54,) action norm offset
    scale: np.ndarray,  # (54,) action norm scale
) -> np.ndarray:
    """Express committed EE and base poses relative to the new observation."""
    if prefix_norm.shape[0] == 0:
        return prefix_norm

    unnorm = (prefix_norm * scale + offset).astype(np.float32)
    out = unnorm.copy()

    def _reanchor_6d(
        slice_key: str,
        old_anchor: np.ndarray,
        new_anchor: np.ndarray,
        anchor_is_rot6d: bool,
    ):
        rel_old = unnorm[:, SLICES[slice_key]]  # (d, 6) xyz+rotvec

        def _anchor_se3(anchor):
            if anchor_is_rot6d:
                R = _rot6d_to_matrix(anchor[3:9].reshape(1, 6))[0]
            else:
                R = rotvec_to_matrix(anchor[3:6].reshape(1, 3))[0]
            return pose_to_se3(anchor[:3], R)

        T_old = _anchor_se3(old_anchor)  # (4,4)
        R_rel_old = rotvec_to_matrix(rel_old[:, 3:6])  # (d,3,3)
        T_rel_old = pose_to_se3(rel_old[:, :3], R_rel_old)  # (d,4,4)
        T_abs = T_old @ T_rel_old  # (d,4,4): true absolute pose

        T_new = _anchor_se3(new_anchor)
        T_rel_new = se3_inverse(T_new) @ T_abs  # (d,4,4): pose relative to new anchor

        xyz_new = T_rel_new[:, :3, 3]
        rotvec_new = matrix_to_rotvec(T_rel_new[:, :3, :3])
        out[:, SLICES[slice_key]] = np.concatenate([xyz_new, rotvec_new], axis=1)

    _reanchor_6d(
        "left_xyz_rotvec",
        old_state_unnorm[STATE_SLICES["left_xyz_rot6d"]],
        new_state_unnorm[STATE_SLICES["left_xyz_rot6d"]],
        anchor_is_rot6d=True,
    )
    _reanchor_6d(
        "right_xyz_rotvec",
        old_state_unnorm[STATE_SLICES["right_xyz_rot6d"]],
        new_state_unnorm[STATE_SLICES["right_xyz_rot6d"]],
        anchor_is_rot6d=True,
    )
    _reanchor_6d(
        "base_rotvec",
        old_state_unnorm[STATE_SLICES["base_rotvec"]],
        new_state_unnorm[STATE_SLICES["base_rotvec"]],
        anchor_is_rot6d=False,
    )

    renorm = (out - offset) / scale
    return renorm.astype(np.float32)
