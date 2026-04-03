from __future__ import annotations

from dataclasses import dataclass

import numpy as np


Array = np.ndarray


@dataclass(slots=True)
class TwoViewData:
    camera_matrix: Array
    points1: Array
    points2: Array
    world_points: Array | None = None
    rotation_gt: Array | None = None
    translation_gt: Array | None = None


@dataclass(slots=True)
class ReconstructionResult:
    essential_matrix: Array
    rotation: Array
    translation: Array
    points3d: Array
    mean_reprojection_error: float
    cheirality_inliers: int
    matches_used: int = 0


@dataclass(slots=True)
class MultiViewData:
    camera_matrix: Array
    image_points: list[Array]
    world_points: Array | None = None
    rotations_gt: list[Array] | None = None
    translations_gt: list[Array] | None = None


@dataclass(slots=True)
class MultiViewReconstructionResult:
    rotations: list[Array]
    translations: list[Array]
    points3d: Array
    mean_reprojection_error: float
    registered_views: int
    new_points_added: int = 0
    graph_edges_used: int = 0
    total_candidate_edges: int = 0
    largest_component_size: int = 0
    tracks_built: int = 0


@dataclass(slots=True)
class ImageGraphDiagnostics:
    num_images: int
    total_candidate_edges: int
    retained_edges: int
    largest_component_size: int
    tracks_built: int
    isolated_images: list[int]
    edge_match_counts: list[tuple[int, int, int]]
