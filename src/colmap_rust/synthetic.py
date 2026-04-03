from __future__ import annotations

import numpy as np

from .types import MultiViewData, TwoViewData


def rotation_y(angle_radians: float) -> np.ndarray:
    cosine = np.cos(angle_radians)
    sine = np.sin(angle_radians)
    return np.array(
        [
            [cosine, 0.0, sine],
            [0.0, 1.0, 0.0],
            [-sine, 0.0, cosine],
        ],
        dtype=float,
    )


def project_points(
    camera_matrix: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    world_points: np.ndarray,
) -> np.ndarray:
    camera_points = (rotation @ world_points.T + translation.reshape(3, 1)).T
    pixels_h = (camera_matrix @ camera_points.T).T
    return pixels_h[:, :2] / pixels_h[:, 2:3]


def generate_synthetic_scene(
    *,
    seed: int = 7,
    num_points: int = 32,
    focal_length: float = 800.0,
    image_width: int = 1280,
    image_height: int = 720,
    baseline: float = 0.75,
    yaw_degrees: float = 8.0,
) -> TwoViewData:
    rng = np.random.default_rng(seed)
    world_points = np.empty((num_points, 3), dtype=float)
    world_points[:, 0] = rng.uniform(-1.2, 1.2, size=num_points)
    world_points[:, 1] = rng.uniform(-0.7, 0.7, size=num_points)
    world_points[:, 2] = rng.uniform(4.0, 8.0, size=num_points)

    camera_matrix = np.array(
        [
            [focal_length, 0.0, image_width / 2.0],
            [0.0, focal_length, image_height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    rotation = rotation_y(np.deg2rad(yaw_degrees))
    translation = np.array([baseline, 0.02, 0.0], dtype=float)

    points1 = project_points(camera_matrix, np.eye(3), np.zeros(3), world_points)
    points2 = project_points(camera_matrix, rotation, translation, world_points)

    return TwoViewData(
        camera_matrix=camera_matrix,
        points1=points1,
        points2=points2,
        world_points=world_points,
        rotation_gt=rotation,
        translation_gt=translation,
    )


def generate_synthetic_sequence(
    *,
    seed: int = 7,
    num_views: int = 4,
    num_points: int = 48,
    focal_length: float = 800.0,
    image_width: int = 1280,
    image_height: int = 720,
    baseline_step: float = 0.75,
    yaw_step_degrees: float = 5.0,
) -> MultiViewData:
    if num_views < 2:
        raise ValueError("At least two views are required for a sequence.")

    rng = np.random.default_rng(seed)
    world_points = np.empty((num_points, 3), dtype=float)
    world_points[:, 0] = rng.uniform(-1.5, 1.5, size=num_points)
    world_points[:, 1] = rng.uniform(-0.8, 0.8, size=num_points)
    world_points[:, 2] = rng.uniform(4.0, 9.0, size=num_points)

    camera_matrix = np.array(
        [
            [focal_length, 0.0, image_width / 2.0],
            [0.0, focal_length, image_height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )

    rotations: list[np.ndarray] = []
    translations: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    for view_index in range(num_views):
        rotation = rotation_y(np.deg2rad(view_index * yaw_step_degrees))
        translation = np.array(
            [view_index * baseline_step, 0.02 * view_index, 0.03 * view_index],
            dtype=float,
        )
        rotations.append(rotation)
        translations.append(translation)
        image_points.append(project_points(camera_matrix, rotation, translation, world_points))

    return MultiViewData(
        camera_matrix=camera_matrix,
        image_points=image_points,
        world_points=world_points,
        rotations_gt=rotations,
        translations_gt=translations,
    )
