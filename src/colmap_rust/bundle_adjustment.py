from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_array


@dataclass(slots=True)
class BundleAdjustmentResult:
    rotations: list[np.ndarray]
    translations: list[np.ndarray]
    points3d: np.ndarray
    mean_reprojection_error: float


def run_bundle_adjustment(
    camera_matrix: np.ndarray,
    rotations: list[np.ndarray],
    translations: list[np.ndarray],
    points3d: np.ndarray,
    observations: list[tuple[int, int, np.ndarray]],
    *,
    max_nfev: int = 20,
) -> BundleAdjustmentResult:
    if len(rotations) != len(translations):
        raise ValueError("Rotation and translation lists must have the same length.")
    if len(rotations) < 2:
        raise ValueError("Bundle adjustment requires at least two views.")
    if points3d.shape[0] == 0:
        raise ValueError("Bundle adjustment requires at least one 3D point.")
    if not observations:
        raise ValueError("Bundle adjustment requires at least one observation.")

    x0 = _pack_parameters(rotations, translations, points3d)
    jacobian_sparsity = _build_jacobian_sparsity(len(rotations), points3d.shape[0], observations)
    result = least_squares(
        _residuals,
        x0,
        method="trf",
        loss="soft_l1",
        f_scale=1.0,
        x_scale="jac",
        max_nfev=max_nfev,
        jac_sparsity=jacobian_sparsity,
        args=(camera_matrix, len(rotations), points3d.shape[0], observations),
    )
    refined_rotations, refined_translations, refined_points = _unpack_parameters(
        result.x,
        len(rotations),
        points3d.shape[0],
    )
    mean_error = float(np.mean(np.abs(_residuals(result.x, camera_matrix, len(rotations), points3d.shape[0], observations))))
    return BundleAdjustmentResult(
        rotations=refined_rotations,
        translations=refined_translations,
        points3d=refined_points,
        mean_reprojection_error=mean_error,
    )


def _pack_parameters(
    rotations: list[np.ndarray],
    translations: list[np.ndarray],
    points3d: np.ndarray,
) -> np.ndarray:
    pose_params: list[np.ndarray] = []
    for rotation, translation in zip(rotations[1:], translations[1:], strict=True):
        rotation_vector, _ = cv2.Rodrigues(rotation)
        pose_params.append(rotation_vector.reshape(3))
        pose_params.append(translation.reshape(3))
    pose_vector = np.concatenate(pose_params) if pose_params else np.empty(0, dtype=float)
    return np.concatenate([pose_vector, points3d.reshape(-1)])


def _unpack_parameters(
    parameters: np.ndarray,
    num_views: int,
    num_points: int,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    rotations = [np.eye(3)]
    translations = [np.zeros(3)]
    cursor = 0
    for _ in range(1, num_views):
        rotation_vector = parameters[cursor : cursor + 3]
        translation = parameters[cursor + 3 : cursor + 6]
        cursor += 6
        rotation, _ = cv2.Rodrigues(rotation_vector.reshape(3, 1))
        rotations.append(rotation)
        translations.append(translation)
    points = parameters[cursor : cursor + num_points * 3].reshape(num_points, 3)
    return rotations, translations, points


def _project_point(
    camera_matrix: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    point3d: np.ndarray,
) -> np.ndarray:
    camera_point = rotation @ point3d + translation
    pixel_h = camera_matrix @ camera_point
    return pixel_h[:2] / pixel_h[2]


def _residuals(
    parameters: np.ndarray,
    camera_matrix: np.ndarray,
    num_views: int,
    num_points: int,
    observations: list[tuple[int, int, np.ndarray]],
) -> np.ndarray:
    rotations, translations, points3d = _unpack_parameters(parameters, num_views, num_points)
    residuals: list[float] = []
    for view_index, point_index, observation in observations:
        projection = _project_point(
            camera_matrix,
            rotations[view_index],
            translations[view_index],
            points3d[point_index],
        )
        diff = projection - observation
        residuals.extend(diff.tolist())
    return np.asarray(residuals, dtype=float)


def _build_jacobian_sparsity(
    num_views: int,
    num_points: int,
    observations: list[tuple[int, int, np.ndarray]],
):
    num_residuals = len(observations) * 2
    num_camera_params = max(0, num_views - 1) * 6
    num_params = num_camera_params + num_points * 3
    sparsity = lil_array((num_residuals, num_params), dtype=int)

    for observation_index, (view_index, point_index, _) in enumerate(observations):
        row = observation_index * 2
        if view_index > 0:
            camera_offset = (view_index - 1) * 6
            sparsity[row : row + 2, camera_offset : camera_offset + 6] = 1
        point_offset = num_camera_params + point_index * 3
        sparsity[row : row + 2, point_offset : point_offset + 3] = 1

    return sparsity.tocsr()
