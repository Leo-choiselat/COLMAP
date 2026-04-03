from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from colmap_rust.bundle_adjustment import run_bundle_adjustment
from colmap_rust.demo_images import generate_demo_image_pair, generate_demo_image_sequence
from colmap_rust.geometry import estimate_essential_matrix, normalize_pixels, reconstruct_two_view
from colmap_rust.image_pipeline import (
    analyze_image_graph,
    ImageReconstructionConfig,
    reconstruct_from_images,
    reconstruct_sequence_from_images,
)
from colmap_rust.io import load_two_view_data
from colmap_rust.multi_view import reconstruct_multi_view
from colmap_rust.synthetic import generate_synthetic_scene, generate_synthetic_sequence


def _normalized(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def test_estimated_essential_matrix_satisfies_epipolar_constraint() -> None:
    data = generate_synthetic_scene(seed=3, num_points=24)
    points1_norm = normalize_pixels(data.points1, data.camera_matrix)
    points2_norm = normalize_pixels(data.points2, data.camera_matrix)

    essential = estimate_essential_matrix(points1_norm, points2_norm)
    points1_h = np.hstack([points1_norm, np.ones((points1_norm.shape[0], 1))])
    points2_h = np.hstack([points2_norm, np.ones((points2_norm.shape[0], 1))])
    residuals = np.sum(points2_h * (essential @ points1_h.T).T, axis=1)

    assert np.mean(np.abs(residuals)) < 1e-10


def test_reconstruction_recovers_pose_direction_and_low_reprojection_error() -> None:
    data = generate_synthetic_scene(seed=11, num_points=40)
    result = reconstruct_two_view(data)

    assert result.cheirality_inliers == 40
    assert result.mean_reprojection_error < 1e-6
    assert np.allclose(result.rotation, data.rotation_gt, atol=1e-6)
    assert np.allclose(
        _normalized(result.translation),
        _normalized(data.translation_gt),
        atol=1e-6,
    )


def test_cli_round_trip_on_small_synthetic_dataset(tmp_path: Path) -> None:
    dataset_path = tmp_path / "tiny_scene.json"
    reconstruction_path = tmp_path / "reconstruction.json"
    point_cloud_path = tmp_path / "points.ply"

    subprocess.run(
        [
            "uv",
            "run",
            "colmap-rust",
            "synthetic",
            "--output",
            str(dataset_path),
            "--points",
            "12",
            "--seed",
            "5",
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )

    subprocess.run(
        [
            "uv",
            "run",
            "colmap-rust",
            "reconstruct",
            "--input",
            str(dataset_path),
            "--output",
            str(reconstruction_path),
            "--ply",
            str(point_cloud_path),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )

    dataset = load_two_view_data(dataset_path)
    reconstruction = json.loads(reconstruction_path.read_text())

    assert dataset.points1.shape == (12, 2)
    assert len(reconstruction["points3d"]) == 12
    assert reconstruction["mean_reprojection_error"] < 1e-6
    assert point_cloud_path.exists()


def test_image_pipeline_reconstructs_small_synthetic_image_pair(tmp_path: Path) -> None:
    image1_path, image2_path = generate_demo_image_pair(tmp_path, seed=13, num_points=64)
    config = ImageReconstructionConfig(focal_length=800.0, max_features=3000)

    result, matched1, matched2 = reconstruct_from_images(
        str(image1_path),
        str(image2_path),
        config,
    )

    assert matched1.shape[0] == matched2.shape[0]
    assert result.matches_used >= 20
    assert result.cheirality_inliers >= 20
    assert result.mean_reprojection_error < 2.0


def test_image_pipeline_can_use_default_focal_length_heuristic(tmp_path: Path) -> None:
    image1_path, image2_path = generate_demo_image_pair(tmp_path, seed=21, num_points=64)
    config = ImageReconstructionConfig(max_features=3000)

    result, _, _ = reconstruct_from_images(str(image1_path), str(image2_path), config)

    assert result.matches_used >= 20
    assert result.cheirality_inliers >= 20


def test_bundle_adjustment_reduces_noisy_synthetic_sequence_error() -> None:
    data = generate_synthetic_sequence(seed=41, num_views=4, num_points=24)
    rng = np.random.default_rng(41)

    noisy_rotations = [data.rotations_gt[0]]
    noisy_translations = [data.translations_gt[0]]
    for rotation, translation in zip(data.rotations_gt[1:], data.translations_gt[1:], strict=True):
        delta_rotvec = rng.normal(scale=0.01, size=3)
        delta_rotation, _ = cv2.Rodrigues(delta_rotvec.reshape(3, 1))
        noisy_rotations.append(delta_rotation @ rotation)
        noisy_translations.append(translation + rng.normal(scale=0.03, size=3))
    noisy_points = data.world_points + rng.normal(scale=0.05, size=data.world_points.shape)

    observations = [
        (view_index, point_index, image_point)
        for view_index, image_points in enumerate(data.image_points)
        for point_index, image_point in enumerate(image_points)
    ]
    before = run_bundle_adjustment(
        data.camera_matrix,
        noisy_rotations,
        noisy_translations,
        noisy_points,
        observations,
        max_nfev=1,
    ).mean_reprojection_error
    after = run_bundle_adjustment(
        data.camera_matrix,
        noisy_rotations,
        noisy_translations,
        noisy_points,
        observations,
        max_nfev=25,
    ).mean_reprojection_error

    assert after < before
    assert after < 1.0


def test_multi_view_reconstruction_registers_all_views_with_low_error() -> None:
    data = generate_synthetic_sequence(seed=17, num_views=4, num_points=64)
    result = reconstruct_multi_view(data)

    assert result.registered_views == 4
    assert result.points3d.shape == (64, 3)
    assert result.mean_reprojection_error < 1e-6
    assert np.allclose(result.rotations[1], data.rotations_gt[1], atol=1e-6)
    assert np.allclose(result.rotations[3], data.rotations_gt[3], atol=1e-6)
    assert np.allclose(
        _normalized(result.translations[3]),
        _normalized(data.translations_gt[3]),
        atol=1e-6,
    )


def test_sequence_cli_round_trip(tmp_path: Path) -> None:
    dataset_path = tmp_path / "sequence.json"
    reconstruction_path = tmp_path / "sequence_reconstruction.json"
    point_cloud_path = tmp_path / "sequence_points.ply"

    subprocess.run(
        [
            "uv",
            "run",
            "colmap-rust",
            "synthetic-sequence",
            "--output",
            str(dataset_path),
            "--views",
            "4",
            "--points",
            "24",
            "--seed",
            "19",
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )

    subprocess.run(
        [
            "uv",
            "run",
            "colmap-rust",
            "reconstruct-sequence",
            "--input",
            str(dataset_path),
            "--output",
            str(reconstruction_path),
            "--ply",
            str(point_cloud_path),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )

    reconstruction = json.loads(reconstruction_path.read_text())
    assert reconstruction["registered_views"] == 4
    assert len(reconstruction["points3d"]) == 24
    assert reconstruction["mean_reprojection_error"] < 1e-6
    assert point_cloud_path.exists()


def test_real_image_sequence_pipeline_registers_multiple_views(tmp_path: Path) -> None:
    image_paths = generate_demo_image_sequence(tmp_path, seed=29, num_views=4, num_points=48)
    config = ImageReconstructionConfig(max_features=4000)

    initial_result, _, _ = reconstruct_from_images(str(image_paths[0]), str(image_paths[1]), config)
    result = reconstruct_sequence_from_images([str(path) for path in image_paths], config)

    assert initial_result.points3d.shape[0] >= 20
    assert result.registered_views == 4
    assert result.points3d.shape[0] >= 20
    assert result.new_points_added > 0
    assert result.graph_edges_used >= 3
    assert result.total_candidate_edges >= result.graph_edges_used
    assert result.largest_component_size == 4
    assert result.tracks_built >= result.points3d.shape[0]
    assert result.mean_reprojection_error < 2.0


def test_image_graph_analysis_reports_connectivity(tmp_path: Path) -> None:
    image_paths = generate_demo_image_sequence(tmp_path, seed=43, num_views=4, num_points=48)
    diagnostics = analyze_image_graph([str(path) for path in image_paths], ImageReconstructionConfig())

    assert diagnostics.num_images == 4
    assert diagnostics.total_candidate_edges >= diagnostics.retained_edges >= 3
    assert diagnostics.largest_component_size == 4
    assert diagnostics.tracks_built > 0
    assert diagnostics.isolated_images == []
    assert len(diagnostics.edge_match_counts) == diagnostics.retained_edges


def test_real_image_sequence_cli_round_trip(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    reconstruction_path = tmp_path / "image_sequence_reconstruction.json"
    point_cloud_path = tmp_path / "image_sequence_points.ply"

    subprocess.run(
        [
            "uv",
            "run",
            "colmap-rust",
            "demo-image-sequence",
            "--output-dir",
            str(image_dir),
            "--views",
            "4",
            "--points",
            "48",
            "--seed",
            "31",
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )

    subprocess.run(
        [
            "uv",
            "run",
            "colmap-rust",
            "reconstruct-image-sequence",
            "--image-dir",
            str(image_dir),
            "--output",
            str(reconstruction_path),
            "--ply",
            str(point_cloud_path),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )

    reconstruction = json.loads(reconstruction_path.read_text())
    assert reconstruction["registered_views"] == 4
    assert len(reconstruction["points3d"]) >= 20
    assert reconstruction["new_points_added"] > 0
    assert reconstruction["graph_edges_used"] >= 3
    assert reconstruction["total_candidate_edges"] >= reconstruction["graph_edges_used"]
    assert reconstruction["largest_component_size"] == 4
    assert reconstruction["tracks_built"] >= len(reconstruction["points3d"])
    assert reconstruction["mean_reprojection_error"] < 2.0
    assert point_cloud_path.exists()


def test_image_graph_analysis_cli_round_trip(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    diagnostics_path = tmp_path / "graph_diagnostics.json"

    subprocess.run(
        [
            "uv",
            "run",
            "colmap-rust",
            "demo-image-sequence",
            "--output-dir",
            str(image_dir),
            "--views",
            "4",
            "--points",
            "48",
            "--seed",
            "47",
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )

    subprocess.run(
        [
            "uv",
            "run",
            "colmap-rust",
            "analyze-image-graph",
            "--image-dir",
            str(image_dir),
            "--output",
            str(diagnostics_path),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )

    diagnostics = json.loads(diagnostics_path.read_text())
    assert diagnostics["num_images"] == 4
    assert diagnostics["retained_edges"] >= 3
    assert diagnostics["largest_component_size"] == 4
    assert diagnostics["tracks_built"] > 0
