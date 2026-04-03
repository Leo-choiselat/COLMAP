from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .types import (
    ImageGraphDiagnostics,
    MultiViewData,
    MultiViewReconstructionResult,
    ReconstructionResult,
    TwoViewData,
)


def _as_array(data: list[list[float]] | list[float] | None) -> np.ndarray | None:
    if data is None:
        return None
    return np.asarray(data, dtype=float)


def load_two_view_data(path: str | Path) -> TwoViewData:
    payload = json.loads(Path(path).read_text())
    return TwoViewData(
        camera_matrix=np.asarray(payload["camera_matrix"], dtype=float),
        points1=np.asarray(payload["points1"], dtype=float),
        points2=np.asarray(payload["points2"], dtype=float),
        world_points=_as_array(payload.get("world_points")),
        rotation_gt=_as_array(payload.get("rotation_gt")),
        translation_gt=_as_array(payload.get("translation_gt")),
    )


def save_two_view_data(path: str | Path, data: TwoViewData) -> None:
    payload = {
        "camera_matrix": data.camera_matrix.tolist(),
        "points1": data.points1.tolist(),
        "points2": data.points2.tolist(),
        "world_points": None if data.world_points is None else data.world_points.tolist(),
        "rotation_gt": None if data.rotation_gt is None else data.rotation_gt.tolist(),
        "translation_gt": None if data.translation_gt is None else data.translation_gt.tolist(),
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2))


def load_multi_view_data(path: str | Path) -> MultiViewData:
    payload = json.loads(Path(path).read_text())
    return MultiViewData(
        camera_matrix=np.asarray(payload["camera_matrix"], dtype=float),
        image_points=[np.asarray(points, dtype=float) for points in payload["image_points"]],
        world_points=_as_array(payload.get("world_points")),
        rotations_gt=None
        if payload.get("rotations_gt") is None
        else [np.asarray(rotation, dtype=float) for rotation in payload["rotations_gt"]],
        translations_gt=None
        if payload.get("translations_gt") is None
        else [np.asarray(translation, dtype=float) for translation in payload["translations_gt"]],
    )


def save_multi_view_data(path: str | Path, data: MultiViewData) -> None:
    payload = {
        "camera_matrix": data.camera_matrix.tolist(),
        "image_points": [points.tolist() for points in data.image_points],
        "world_points": None if data.world_points is None else data.world_points.tolist(),
        "rotations_gt": None if data.rotations_gt is None else [rotation.tolist() for rotation in data.rotations_gt],
        "translations_gt": None
        if data.translations_gt is None
        else [translation.tolist() for translation in data.translations_gt],
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2))


def save_reconstruction(path: str | Path, result: ReconstructionResult) -> None:
    payload = {
        "essential_matrix": result.essential_matrix.tolist(),
        "rotation": result.rotation.tolist(),
        "translation": result.translation.tolist(),
        "points3d": result.points3d.tolist(),
        "mean_reprojection_error": result.mean_reprojection_error,
        "cheirality_inliers": result.cheirality_inliers,
        "matches_used": result.matches_used,
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2))


def save_multi_view_reconstruction(path: str | Path, result: MultiViewReconstructionResult) -> None:
    payload = {
        "rotations": [rotation.tolist() for rotation in result.rotations],
        "translations": [translation.tolist() for translation in result.translations],
        "points3d": result.points3d.tolist(),
        "mean_reprojection_error": result.mean_reprojection_error,
        "registered_views": result.registered_views,
        "new_points_added": result.new_points_added,
        "graph_edges_used": result.graph_edges_used,
        "total_candidate_edges": result.total_candidate_edges,
        "largest_component_size": result.largest_component_size,
        "tracks_built": result.tracks_built,
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2))


def save_image_graph_diagnostics(path: str | Path, diagnostics: ImageGraphDiagnostics) -> None:
    payload = {
        "num_images": diagnostics.num_images,
        "total_candidate_edges": diagnostics.total_candidate_edges,
        "retained_edges": diagnostics.retained_edges,
        "largest_component_size": diagnostics.largest_component_size,
        "tracks_built": diagnostics.tracks_built,
        "isolated_images": diagnostics.isolated_images,
        "edge_match_counts": [
            {"left": left, "right": right, "matches": matches}
            for left, right, matches in diagnostics.edge_match_counts
        ],
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2))


def write_ply(path: str | Path, points3d: np.ndarray) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {points3d.shape[0]}",
        "property float x",
        "property float y",
        "property float z",
        "end_header",
    ]
    lines.extend(f"{x:.8f} {y:.8f} {z:.8f}" for x, y, z in points3d)
    target.write_text("\n".join(lines) + "\n")
