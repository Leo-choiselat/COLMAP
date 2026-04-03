from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .synthetic import generate_synthetic_scene, generate_synthetic_sequence


def generate_demo_image_pair(
    output_dir: str | Path,
    *,
    seed: int = 7,
    num_points: int = 48,
) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scene = generate_synthetic_scene(seed=seed, num_points=num_points)
    height = int(scene.camera_matrix[1, 2] * 2)
    width = int(scene.camera_matrix[0, 2] * 2)

    image1 = np.full((height, width), 20, dtype=np.uint8)
    image2 = np.full((height, width), 20, dtype=np.uint8)
    rng = np.random.default_rng(seed + 101)

    for point1, point2 in zip(scene.points1, scene.points2, strict=True):
        patch = rng.integers(0, 256, size=(15, 15), dtype=np.uint8)
        _stamp_patch(image1, patch, point1)
        _stamp_patch(image2, patch, point2)

    image1_path = output_dir / "image_1.png"
    image2_path = output_dir / "image_2.png"
    cv2.imwrite(str(image1_path), image1)
    cv2.imwrite(str(image2_path), image2)
    return image1_path, image2_path


def generate_demo_image_sequence(
    output_dir: str | Path,
    *,
    seed: int = 7,
    num_views: int = 4,
    num_points: int = 64,
) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scene = generate_synthetic_sequence(seed=seed, num_views=num_views, num_points=num_points)
    height = int(scene.camera_matrix[1, 2] * 2)
    width = int(scene.camera_matrix[0, 2] * 2)

    images = [np.full((height, width), 20, dtype=np.uint8) for _ in range(num_views)]
    rng = np.random.default_rng(seed + 303)

    for point_tracks in zip(*scene.image_points, strict=True):
        patch = rng.integers(0, 256, size=(15, 15), dtype=np.uint8)
        for image, point in zip(images, point_tracks, strict=True):
            _stamp_patch(image, patch, point)

    paths: list[Path] = []
    for index, image in enumerate(images, start=1):
        path = output_dir / f"image_{index}.png"
        cv2.imwrite(str(path), image)
        paths.append(path)
    return paths


def _stamp_patch(image: np.ndarray, patch: np.ndarray, point: np.ndarray) -> None:
    x = int(round(point[0]))
    y = int(round(point[1]))
    half = patch.shape[0] // 2
    top = max(0, y - half)
    left = max(0, x - half)
    bottom = min(image.shape[0], top + patch.shape[0])
    right = min(image.shape[1], left + patch.shape[1])

    patch_top = 0
    patch_left = 0
    if bottom - top < patch.shape[0]:
        patch_top = patch.shape[0] - (bottom - top)
    if right - left < patch.shape[1]:
        patch_left = patch.shape[1] - (right - left)

    image[top:bottom, left:right] = np.maximum(
        image[top:bottom, left:right],
        patch[patch_top : patch_top + (bottom - top), patch_left : patch_left + (right - left)],
    )
