from __future__ import annotations

import numpy as np

from .types import ReconstructionResult, TwoViewData


def _to_h(points: np.ndarray) -> np.ndarray:
    ones = np.ones((points.shape[0], 1), dtype=float)
    return np.hstack([points, ones])


def normalize_pixels(points: np.ndarray, camera_matrix: np.ndarray) -> np.ndarray:
    points_h = _to_h(points)
    normalized = (np.linalg.inv(camera_matrix) @ points_h.T).T
    return normalized[:, :2] / normalized[:, 2:3]


def estimate_essential_matrix(points1_norm: np.ndarray, points2_norm: np.ndarray) -> np.ndarray:
    if points1_norm.shape != points2_norm.shape:
        raise ValueError("Point arrays must have the same shape.")
    if points1_norm.shape[0] < 8:
        raise ValueError("At least eight correspondences are required.")

    x1 = points1_norm[:, 0]
    y1 = points1_norm[:, 1]
    x2 = points2_norm[:, 0]
    y2 = points2_norm[:, 1]
    design = np.column_stack(
        [
            x2 * x1,
            x2 * y1,
            x2,
            y2 * x1,
            y2 * y1,
            y2,
            x1,
            y1,
            np.ones_like(x1),
        ]
    )
    _, _, vt = np.linalg.svd(design)
    essential = vt[-1].reshape(3, 3)

    u, singular_values, vt = np.linalg.svd(essential)
    sigma = 0.5 * (singular_values[0] + singular_values[1])
    constrained = u @ np.diag([sigma, sigma, 0.0]) @ vt
    return constrained / np.linalg.norm(constrained)


def decompose_essential_matrix(essential: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    u, _, vt = np.linalg.svd(essential)
    if np.linalg.det(u) < 0:
        u[:, -1] *= -1
    if np.linalg.det(vt) < 0:
        vt[-1, :] *= -1

    w = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    rotations = [u @ w @ vt, u @ w.T @ vt]
    translations = [u[:, 2], -u[:, 2]]

    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    for rotation in rotations:
        if np.linalg.det(rotation) < 0:
            rotation *= -1.0
        for translation in translations:
            candidates.append((rotation, translation / np.linalg.norm(translation)))
    return candidates


def projection_matrix(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return np.hstack([rotation, translation.reshape(3, 1)])


def triangulate_point(
    projection1: np.ndarray,
    projection2: np.ndarray,
    point1_norm: np.ndarray,
    point2_norm: np.ndarray,
) -> np.ndarray:
    system = np.vstack(
        [
            point1_norm[0] * projection1[2] - projection1[0],
            point1_norm[1] * projection1[2] - projection1[1],
            point2_norm[0] * projection2[2] - projection2[0],
            point2_norm[1] * projection2[2] - projection2[1],
        ]
    )
    _, _, vt = np.linalg.svd(system)
    point_h = vt[-1]
    point = point_h[:3] / point_h[3]
    return point


def triangulate_points(
    projection1: np.ndarray,
    projection2: np.ndarray,
    points1_norm: np.ndarray,
    points2_norm: np.ndarray,
) -> np.ndarray:
    points = [
        triangulate_point(projection1, projection2, point1, point2)
        for point1, point2 in zip(points1_norm, points2_norm, strict=True)
    ]
    return np.asarray(points, dtype=float)


def reprojection_error(
    camera_matrix: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    points3d: np.ndarray,
    image_points: np.ndarray,
    reference_index: int,
) -> np.ndarray:
    if reference_index == 0:
        rotation = np.eye(3)
        translation = np.zeros(3)

    projection = camera_matrix @ projection_matrix(rotation, translation)
    points_h = np.hstack([points3d, np.ones((points3d.shape[0], 1), dtype=float)])
    projected = (projection @ points_h.T).T
    projected = projected[:, :2] / projected[:, 2:3]
    return np.linalg.norm(projected - image_points, axis=1)


def select_pose_and_points(
    essential: np.ndarray,
    points1_norm: np.ndarray,
    points2_norm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    projection1 = projection_matrix(np.eye(3), np.zeros(3))
    best_rotation: np.ndarray | None = None
    best_translation: np.ndarray | None = None
    best_points: np.ndarray | None = None
    best_positive_depth = -1

    for rotation, translation in decompose_essential_matrix(essential):
        projection2 = projection_matrix(rotation, translation)
        points3d = triangulate_points(projection1, projection2, points1_norm, points2_norm)
        depths1 = points3d[:, 2]
        depths2 = (rotation @ points3d.T + translation.reshape(3, 1))[2]
        positive_depth = int(np.count_nonzero((depths1 > 0) & (depths2 > 0)))
        if positive_depth > best_positive_depth:
            best_rotation = rotation
            best_translation = translation
            best_points = points3d
            best_positive_depth = positive_depth

    if best_rotation is None or best_translation is None or best_points is None:
        raise RuntimeError("Failed to recover a valid camera pose.")

    return best_rotation, best_translation, best_points, best_positive_depth


def reconstruct_two_view(data: TwoViewData) -> ReconstructionResult:
    points1_norm = normalize_pixels(data.points1, data.camera_matrix)
    points2_norm = normalize_pixels(data.points2, data.camera_matrix)
    essential = estimate_essential_matrix(points1_norm, points2_norm)
    rotation, translation, points3d, positive_depth = select_pose_and_points(
        essential,
        points1_norm,
        points2_norm,
    )
    error1 = reprojection_error(
        data.camera_matrix,
        rotation,
        translation,
        points3d,
        data.points1,
        reference_index=0,
    )
    error2 = reprojection_error(
        data.camera_matrix,
        rotation,
        translation,
        points3d,
        data.points2,
        reference_index=1,
    )
    mean_error = float(np.mean(np.concatenate([error1, error2])))
    return ReconstructionResult(
        essential_matrix=essential,
        rotation=rotation,
        translation=translation,
        points3d=points3d,
        mean_reprojection_error=mean_error,
        cheirality_inliers=positive_depth,
    )
