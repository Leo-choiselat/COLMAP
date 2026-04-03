from __future__ import annotations

import cv2
import numpy as np

from .bundle_adjustment import run_bundle_adjustment
from .geometry import reconstruct_two_view, reprojection_error
from .types import MultiViewData, MultiViewReconstructionResult, TwoViewData


def reconstruct_multi_view(data: MultiViewData) -> MultiViewReconstructionResult:
    if len(data.image_points) < 2:
        raise ValueError("At least two views are required.")

    initial = reconstruct_two_view(
        TwoViewData(
            camera_matrix=data.camera_matrix,
            points1=data.image_points[0],
            points2=data.image_points[1],
        )
    )

    rotations = [np.eye(3), initial.rotation]
    translations = [np.zeros(3), initial.translation]
    points3d = initial.points3d

    reprojection_errors: list[np.ndarray] = [
        reprojection_error(
            data.camera_matrix,
            np.eye(3),
            np.zeros(3),
            points3d,
            data.image_points[0],
            reference_index=0,
        ),
        reprojection_error(
            data.camera_matrix,
            initial.rotation,
            initial.translation,
            points3d,
            data.image_points[1],
            reference_index=1,
        ),
    ]

    for image_points in data.image_points[2:]:
        success, rotation_vector, translation_vector = cv2.solvePnP(
            points3d.astype(np.float64),
            image_points.astype(np.float64),
            data.camera_matrix.astype(np.float64),
            None,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not success:
            raise RuntimeError("PnP pose estimation failed for one of the sequence views.")

        success, rotation_vector, translation_vector = cv2.solvePnP(
            points3d.astype(np.float64),
            image_points.astype(np.float64),
            data.camera_matrix.astype(np.float64),
            None,
            rotation_vector,
            translation_vector,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            raise RuntimeError("PnP pose refinement failed for one of the sequence views.")

        rotation, _ = cv2.Rodrigues(rotation_vector)
        translation = translation_vector.reshape(3)
        rotations.append(rotation)
        translations.append(translation)
        reprojection_errors.append(
            reprojection_error(
                data.camera_matrix,
                rotation,
                translation,
                points3d,
                image_points,
                reference_index=1,
            )
        )

    observations = [
        (view_index, point_index, image_point)
        for view_index, image_points in enumerate(data.image_points)
        for point_index, image_point in enumerate(image_points)
    ]
    ba_result = run_bundle_adjustment(
        data.camera_matrix,
        rotations,
        translations,
        points3d,
        observations,
    )
    rotations = ba_result.rotations
    translations = ba_result.translations
    points3d = ba_result.points3d

    return MultiViewReconstructionResult(
        rotations=rotations,
        translations=translations,
        points3d=points3d,
        mean_reprojection_error=ba_result.mean_reprojection_error,
        registered_views=len(rotations),
    )
