from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .bundle_adjustment import run_bundle_adjustment
from .geometry import reprojection_error
from .types import MultiViewReconstructionResult, ReconstructionResult


@dataclass(slots=True)
class ImageReconstructionConfig:
    focal_length: float | None = None
    cx: float | None = None
    cy: float | None = None
    max_features: int = 4000
    ratio_test: float = 0.75
    ransac_threshold: float = 1.0
    confidence: float = 0.999
    min_pair_matches: int = 20


@dataclass(slots=True)
class ImageGraphDiagnostics:
    num_images: int
    total_candidate_edges: int
    retained_edges: int
    largest_component_size: int
    tracks_built: int
    isolated_images: list[int]
    edge_match_counts: list[tuple[int, int, int]]


def _camera_matrix(image_shape: tuple[int, int], config: ImageReconstructionConfig) -> np.ndarray:
    height, width = image_shape
    focal_length = max(width, height) if config.focal_length is None else config.focal_length
    cx = width / 2.0 if config.cx is None else config.cx
    cy = height / 2.0 if config.cy is None else config.cy
    return np.array(
        [
            [focal_length, 0.0, cx],
            [0.0, focal_length, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def _load_gray_image(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def _extract_features(
    image: np.ndarray,
    config: ImageReconstructionConfig,
) -> tuple[list[cv2.KeyPoint], np.ndarray]:
    orb = cv2.ORB_create(nfeatures=config.max_features)
    keypoints, descriptors = orb.detectAndCompute(image, None)
    if descriptors is None:
        raise RuntimeError("Failed to extract descriptors from an image.")
    return keypoints, descriptors


def _extract_and_match(
    image1: np.ndarray,
    image2: np.ndarray,
    config: ImageReconstructionConfig,
) -> tuple[np.ndarray, np.ndarray]:
    keypoints1, descriptors1 = _extract_features(image1, config)
    keypoints2, descriptors2 = _extract_features(image2, config)

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn_matches = matcher.knnMatch(descriptors1, descriptors2, k=2)

    matched_points1: list[tuple[float, float]] = []
    matched_points2: list[tuple[float, float]] = []
    for candidates in knn_matches:
        if len(candidates) < 2:
            continue
        best, second = candidates
        if best.distance < config.ratio_test * second.distance:
            matched_points1.append(keypoints1[best.queryIdx].pt)
            matched_points2.append(keypoints2[best.trainIdx].pt)

    if len(matched_points1) < 8:
        raise RuntimeError(
            f"Not enough reliable matches for pose recovery: found {len(matched_points1)}."
        )

    return np.asarray(matched_points1, dtype=float), np.asarray(matched_points2, dtype=float)


def _match_descriptors(
    keypoints1: list[cv2.KeyPoint],
    descriptors1: np.ndarray,
    keypoints2: list[cv2.KeyPoint],
    descriptors2: np.ndarray,
    config: ImageReconstructionConfig,
) -> list[cv2.DMatch]:
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    forward_matches = matcher.knnMatch(descriptors1, descriptors2, k=2)
    reverse_matches = matcher.knnMatch(descriptors2, descriptors1, k=2)

    accepted_forward: dict[int, cv2.DMatch] = {}
    for candidates in forward_matches:
        if len(candidates) < 2:
            continue
        best, second = candidates
        if best.distance < config.ratio_test * second.distance:
            accepted_forward[best.queryIdx] = best

    accepted_reverse: dict[int, cv2.DMatch] = {}
    for candidates in reverse_matches:
        if len(candidates) < 2:
            continue
        best, second = candidates
        if best.distance < config.ratio_test * second.distance:
            accepted_reverse[best.queryIdx] = best

    accepted: list[cv2.DMatch] = []
    for match in accepted_forward.values():
        reverse_match = accepted_reverse.get(match.trainIdx)
        if reverse_match is not None and reverse_match.trainIdx == match.queryIdx:
            accepted.append(match)
    if len(accepted) < 8:
        raise RuntimeError(f"Not enough reliable matches for pose recovery: found {len(accepted)}.")
    return accepted


def reconstruct_from_images(
    image1_path: str,
    image2_path: str,
    config: ImageReconstructionConfig,
) -> tuple[ReconstructionResult, np.ndarray, np.ndarray]:
    image1 = _load_gray_image(image1_path)
    image2 = _load_gray_image(image2_path)
    if image1.shape != image2.shape:
        raise ValueError("Input images must have the same dimensions.")

    camera_matrix = _camera_matrix(image1.shape, config)
    matched_points1, matched_points2 = _extract_and_match(image1, image2, config)

    essential, mask = cv2.findEssentialMat(
        matched_points1,
        matched_points2,
        cameraMatrix=camera_matrix,
        method=cv2.RANSAC,
        prob=config.confidence,
        threshold=config.ransac_threshold,
    )
    if essential is None or mask is None:
        raise RuntimeError("Failed to estimate the essential matrix from matched features.")

    inlier_mask = mask.ravel().astype(bool)
    inlier_points1 = matched_points1[inlier_mask]
    inlier_points2 = matched_points2[inlier_mask]
    if inlier_points1.shape[0] < 8:
        raise RuntimeError(
            f"RANSAC rejected too many matches: only {inlier_points1.shape[0]} inliers remain."
        )

    _, rotation, translation, pose_mask = cv2.recoverPose(
        essential,
        inlier_points1,
        inlier_points2,
        cameraMatrix=camera_matrix,
    )
    pose_inliers = pose_mask.ravel() > 0
    pose_points1 = inlier_points1[pose_inliers]
    pose_points2 = inlier_points2[pose_inliers]
    if pose_points1.shape[0] < 8:
        raise RuntimeError(f"Pose recovery kept only {pose_points1.shape[0]} correspondences.")

    projection1 = camera_matrix @ np.hstack([np.eye(3), np.zeros((3, 1), dtype=float)])
    projection2 = camera_matrix @ np.hstack([rotation, translation.reshape(3, 1)])
    points4d = cv2.triangulatePoints(projection1, projection2, pose_points1.T, pose_points2.T)
    points3d = (points4d[:3] / points4d[3]).T

    error1 = reprojection_error(
        camera_matrix,
        rotation,
        translation.reshape(3),
        points3d,
        pose_points1,
        reference_index=0,
    )
    error2 = reprojection_error(
        camera_matrix,
        rotation,
        translation.reshape(3),
        points3d,
        pose_points2,
        reference_index=1,
    )
    result = ReconstructionResult(
        essential_matrix=np.asarray(essential, dtype=float),
        rotation=np.asarray(rotation, dtype=float),
        translation=np.asarray(translation.reshape(3), dtype=float),
        points3d=np.asarray(points3d, dtype=float),
        mean_reprojection_error=float(np.mean(np.concatenate([error1, error2]))),
        cheirality_inliers=int(points3d.shape[0]),
        matches_used=int(pose_points1.shape[0]),
    )
    return result, pose_points1, pose_points2


def reconstruct_sequence_from_images(
    image_paths: list[str],
    config: ImageReconstructionConfig,
) -> MultiViewReconstructionResult:
    if len(image_paths) < 2:
        raise ValueError("At least two images are required.")

    images = [_load_gray_image(path) for path in image_paths]
    if any(image.shape != images[0].shape for image in images[1:]):
        raise ValueError("All input images must have the same dimensions.")

    camera_matrix = _camera_matrix(images[0].shape, config)
    keypoints: list[list[cv2.KeyPoint]] = []
    descriptors: list[np.ndarray] = []
    for image in images:
        image_keypoints, image_descriptors = _extract_features(image, config)
        keypoints.append(image_keypoints)
        descriptors.append(image_descriptors)
    pairwise_matches = _compute_pairwise_matches(keypoints, descriptors, config)
    total_candidate_edges = len(pairwise_matches)
    pairwise_matches, largest_component_size = _prune_match_graph(
        pairwise_matches,
        len(images),
        config.min_pair_matches,
    )
    tracks, observation_to_track = _build_feature_tracks(keypoints, pairwise_matches)

    anchor_view, second_view = _select_initial_pair(pairwise_matches)
    pose_inlier_matches, second_rotation, second_translation, points3d = _initialize_from_match_pair(
        anchor_view,
        second_view,
        keypoints,
        pairwise_matches[(anchor_view, second_view)],
        camera_matrix,
        config,
    )
    initial_point_count = int(points3d.shape[0])
    total_new_points_added = 0

    view_track_maps: list[dict[int, int]] = [dict() for _ in images]
    point_by_track: dict[int, int] = {}
    for point_index, match in enumerate(pose_inlier_matches):
        track_id = observation_to_track.get((anchor_view, match.queryIdx))
        if track_id is None:
            continue
        point_by_track[track_id] = point_index
        for view_index, keypoint_index in tracks[track_id]:
            if view_index in {anchor_view, second_view}:
                view_track_maps[view_index][keypoint_index] = point_index

    rotations_by_view: list[np.ndarray | None] = [None] * len(images)
    translations_by_view: list[np.ndarray | None] = [None] * len(images)
    rotations_by_view[anchor_view] = np.eye(3)
    translations_by_view[anchor_view] = np.zeros(3)
    rotations_by_view[second_view] = second_rotation
    translations_by_view[second_view] = second_translation
    registered_views: set[int] = {anchor_view, second_view}

    while len(registered_views) < len(images):
        candidate_view, object_points_array, image_points_array, observed_tracks = _select_next_view(
            tracks,
            point_by_track,
            keypoints,
            registered_views,
            len(images),
            points3d,
        )
        if candidate_view is None or object_points_array is None or image_points_array is None:
            raise RuntimeError("Failed to find a registerable next view from the match graph.")

        pnp_result = _solve_pnp_with_fallback(
            object_points_array,
            image_points_array,
            camera_matrix.astype(np.float64),
            config,
        )
        if pnp_result is None:
            raise RuntimeError(f"PnP registration failed for image {candidate_view + 1}.")
        rotation_vector, translation_vector, inlier_indices = pnp_result
        success, rotation_vector, translation_vector = cv2.solvePnP(
            object_points_array[inlier_indices],
            image_points_array[inlier_indices],
            camera_matrix.astype(np.float64),
            None,
            rotation_vector,
            translation_vector,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            raise RuntimeError(f"PnP refinement failed for image {candidate_view + 1}.")

        image_rotation, _ = cv2.Rodrigues(rotation_vector)
        image_translation = translation_vector.reshape(3)
        rotations_by_view[candidate_view] = image_rotation
        translations_by_view[candidate_view] = image_translation
        registered_views.add(candidate_view)
        for track_id in observed_tracks:
            point_index = point_by_track[track_id]
            keypoint_index = _track_observation_for_view(tracks[track_id], candidate_view)
            if keypoint_index is not None:
                view_track_maps[candidate_view][keypoint_index] = point_index
        points3d, added_count = _update_tracks_and_grow_map(
            points3d,
            view_track_maps,
            keypoints,
            tracks,
            point_by_track,
            rotations_by_view,
            translations_by_view,
            camera_matrix,
            registered_views,
        )
        total_new_points_added += added_count

    ordered_views = [anchor_view] + sorted(view for view in registered_views if view != anchor_view)
    compact_rotations = [rotations_by_view[view] for view in ordered_views]
    compact_translations = [translations_by_view[view] for view in ordered_views]
    view_index_map = {view: index for index, view in enumerate(ordered_views)}
    observations = [
        (view_index_map[view_index], point_index, observation)
        for view_index, point_index, observation in _collect_observations(
            keypoints,
            view_track_maps,
            registered_views,
        )
    ]
    ba_points, ba_observations, point_index_map = _select_bundle_adjustment_subset(points3d, observations)
    ba_result = run_bundle_adjustment(
        camera_matrix,
        compact_rotations,
        compact_translations,
        ba_points,
        ba_observations,
        max_nfev=15,
    )
    for view, compact_index in view_index_map.items():
        rotations_by_view[view] = ba_result.rotations[compact_index]
        translations_by_view[view] = ba_result.translations[compact_index]
    points3d = points3d.copy()
    for original_index, local_index in point_index_map.items():
        points3d[original_index] = ba_result.points3d[local_index]
    points3d, view_track_maps = _prune_high_error_points(
        camera_matrix,
        rotations_by_view,
        translations_by_view,
        points3d,
        keypoints,
        view_track_maps,
        registered_views,
    )

    reprojection_errors = _collect_reprojection_errors(
        camera_matrix,
        rotations_by_view,
        translations_by_view,
        points3d,
        keypoints,
        view_track_maps,
        registered_views,
    )
    mean_error = float(np.mean(np.concatenate(reprojection_errors)))
    return MultiViewReconstructionResult(
        rotations=[rotations_by_view[view] for view in sorted(registered_views)],
        translations=[translations_by_view[view] for view in sorted(registered_views)],
        points3d=np.asarray(points3d, dtype=float),
        mean_reprojection_error=mean_error,
        registered_views=len(registered_views),
        new_points_added=total_new_points_added,
        graph_edges_used=len(pairwise_matches),
        total_candidate_edges=total_candidate_edges,
        largest_component_size=largest_component_size,
        tracks_built=len(tracks),
    )


def analyze_image_graph(
    image_paths: list[str],
    config: ImageReconstructionConfig,
) -> ImageGraphDiagnostics:
    if len(image_paths) < 2:
        raise ValueError("At least two images are required.")

    images = [_load_gray_image(path) for path in image_paths]
    if any(image.shape != images[0].shape for image in images[1:]):
        raise ValueError("All input images must have the same dimensions.")

    keypoints: list[list[cv2.KeyPoint]] = []
    descriptors: list[np.ndarray] = []
    for image in images:
        image_keypoints, image_descriptors = _extract_features(image, config)
        keypoints.append(image_keypoints)
        descriptors.append(image_descriptors)

    pairwise_matches = _compute_pairwise_matches(keypoints, descriptors, config)
    total_candidate_edges = len(pairwise_matches)
    pruned_matches, largest_component_size = _prune_match_graph(
        pairwise_matches,
        len(images),
        config.min_pair_matches,
    )
    tracks, _ = _build_feature_tracks(keypoints, pruned_matches)
    isolated_images = _find_isolated_images(pruned_matches, len(images))
    edge_match_counts = sorted(
        [(left, right, len(matches)) for (left, right), matches in pruned_matches.items()],
        key=lambda item: (-item[2], item[0], item[1]),
    )
    return ImageGraphDiagnostics(
        num_images=len(images),
        total_candidate_edges=total_candidate_edges,
        retained_edges=len(pruned_matches),
        largest_component_size=largest_component_size,
        tracks_built=len(tracks),
        isolated_images=isolated_images,
        edge_match_counts=edge_match_counts,
    )


def _solve_pnp_with_fallback(
    object_points: np.ndarray,
    image_points: np.ndarray,
    camera_matrix: np.ndarray,
    config: ImageReconstructionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    thresholds = [
        config.ransac_threshold,
        max(2.0, config.ransac_threshold * 2.0),
        max(4.0, config.ransac_threshold * 4.0),
    ]
    for threshold in thresholds:
        success, rotation_vector, translation_vector, inliers = cv2.solvePnPRansac(
            object_points,
            image_points,
            camera_matrix,
            None,
            reprojectionError=threshold,
            confidence=config.confidence,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if success and inliers is not None and len(inliers) >= 8:
            return rotation_vector, translation_vector, inliers.ravel()

    success, rotation_vector, translation_vector = cv2.solvePnP(
        object_points,
        image_points,
        camera_matrix,
        None,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success:
        return None
    return rotation_vector, translation_vector, np.arange(object_points.shape[0])


def _compute_pairwise_matches(
    keypoints: list[list[cv2.KeyPoint]],
    descriptors: list[np.ndarray],
    config: ImageReconstructionConfig,
) -> dict[tuple[int, int], list[cv2.DMatch]]:
    pairwise_matches: dict[tuple[int, int], list[cv2.DMatch]] = {}
    for left_index in range(len(keypoints) - 1):
        for right_index in range(left_index + 1, len(keypoints)):
            try:
                matches = _match_descriptors(
                    keypoints[left_index],
                    descriptors[left_index],
                    keypoints[right_index],
                    descriptors[right_index],
                    config,
                )
            except RuntimeError:
                continue
            pairwise_matches[(left_index, right_index)] = matches
    if not pairwise_matches:
        raise RuntimeError("Failed to build any reliable image-to-image matches.")
    return pairwise_matches


def _prune_match_graph(
    pairwise_matches: dict[tuple[int, int], list[cv2.DMatch]],
    num_views: int,
    min_pair_matches: int,
) -> tuple[dict[tuple[int, int], list[cv2.DMatch]], int]:
    filtered = {
        edge: matches
        for edge, matches in pairwise_matches.items()
        if len(matches) >= min_pair_matches
    }
    if not filtered:
        raise RuntimeError("All image-graph edges were pruned as too weak.")

    adjacency: dict[int, set[int]] = {view: set() for view in range(num_views)}
    for left, right in filtered:
        adjacency[left].add(right)
        adjacency[right].add(left)

    components: list[set[int]] = []
    seen: set[int] = set()
    for start in range(num_views):
        if start in seen or not adjacency[start]:
            continue
        stack = [start]
        component: set[int] = set()
        while stack:
            view = stack.pop()
            if view in seen:
                continue
            seen.add(view)
            component.add(view)
            stack.extend(adjacency[view] - seen)
        components.append(component)

    if not components:
        raise RuntimeError("The pruned image graph has no connected component.")

    best_component = max(components, key=len)
    pruned = {
        edge: matches
        for edge, matches in filtered.items()
        if edge[0] in best_component and edge[1] in best_component
    }
    if not pruned:
        raise RuntimeError("The strongest connected component has no usable edges.")
    return pruned, len(best_component)


def _select_initial_pair(
    pairwise_matches: dict[tuple[int, int], list[cv2.DMatch]],
) -> tuple[int, int]:
    return max(pairwise_matches.items(), key=lambda item: len(item[1]))[0]


def _initialize_from_match_pair(
    left_index: int,
    right_index: int,
    keypoints: list[list[cv2.KeyPoint]],
    matches: list[cv2.DMatch],
    camera_matrix: np.ndarray,
    config: ImageReconstructionConfig,
) -> tuple[list[cv2.DMatch], np.ndarray, np.ndarray, np.ndarray]:
    matched_points1 = np.asarray([keypoints[left_index][match.queryIdx].pt for match in matches], dtype=float)
    matched_points2 = np.asarray([keypoints[right_index][match.trainIdx].pt for match in matches], dtype=float)
    essential, mask = cv2.findEssentialMat(
        matched_points1,
        matched_points2,
        cameraMatrix=camera_matrix,
        method=cv2.RANSAC,
        prob=config.confidence,
        threshold=config.ransac_threshold,
    )
    if essential is None or mask is None:
        raise RuntimeError("Failed to estimate the essential matrix from the selected initial pair.")
    inlier_matches = [match for match, keep in zip(matches, mask.ravel().astype(bool), strict=True) if keep]
    if len(inlier_matches) < 8:
        raise RuntimeError("The selected initial pair does not have enough geometric inliers.")
    inlier_points1 = np.asarray([keypoints[left_index][match.queryIdx].pt for match in inlier_matches], dtype=float)
    inlier_points2 = np.asarray([keypoints[right_index][match.trainIdx].pt for match in inlier_matches], dtype=float)
    _, rotation, translation, pose_mask = cv2.recoverPose(
        essential,
        inlier_points1,
        inlier_points2,
        cameraMatrix=camera_matrix,
    )
    pose_inlier_matches = [
        match for match, keep in zip(inlier_matches, pose_mask.ravel() > 0, strict=True) if keep
    ]
    if len(pose_inlier_matches) < 8:
        raise RuntimeError("Pose recovery rejected too many initial-pair correspondences.")
    pose_points1 = np.asarray([keypoints[left_index][match.queryIdx].pt for match in pose_inlier_matches], dtype=float)
    pose_points2 = np.asarray([keypoints[right_index][match.trainIdx].pt for match in pose_inlier_matches], dtype=float)
    projection1 = camera_matrix @ np.hstack([np.eye(3), np.zeros((3, 1), dtype=float)])
    projection2 = camera_matrix @ np.hstack([rotation, translation.reshape(3, 1)])
    points4d = cv2.triangulatePoints(projection1, projection2, pose_points1.T, pose_points2.T)
    points3d = (points4d[:3] / points4d[3]).T
    return pose_inlier_matches, np.asarray(rotation, dtype=float), np.asarray(translation.reshape(3), dtype=float), points3d


def _select_next_view(
    tracks: list[list[tuple[int, int]]],
    point_by_track: dict[int, int],
    keypoints: list[list[cv2.KeyPoint]],
    registered_views: set[int],
    num_views: int,
    points3d: np.ndarray,
) -> tuple[int | None, np.ndarray | None, np.ndarray | None, list[int]]:
    best_view: int | None = None
    best_object_points: np.ndarray | None = None
    best_image_points: np.ndarray | None = None
    best_tracks: list[int] = []
    for candidate_view in range(num_views):
        if candidate_view in registered_views:
            continue
        object_points: list[np.ndarray] = []
        image_points: list[tuple[float, float]] = []
        observed_tracks: list[int] = []
        for track_id, point_index in sorted(point_by_track.items()):
            keypoint_index = _track_observation_for_view(tracks[track_id], candidate_view)
            if keypoint_index is None:
                continue
            if not any(view_index in registered_views for view_index, _ in tracks[track_id]):
                continue
            object_points.append(points3d[point_index])
            image_points.append(keypoints[candidate_view][keypoint_index].pt)
            observed_tracks.append(track_id)
        if len(object_points) < 8:
            continue
        if best_view is None or len(object_points) > len(best_object_points):
            best_view = candidate_view
            best_object_points = np.asarray(object_points, dtype=np.float64)
            best_image_points = np.asarray(image_points, dtype=np.float64)
            best_tracks = observed_tracks
    return best_view, best_object_points, best_image_points, best_tracks


def _update_tracks_and_grow_map(
    points3d: np.ndarray,
    view_track_maps: list[dict[int, int]],
    keypoints: list[list[cv2.KeyPoint]],
    tracks: list[list[tuple[int, int]]],
    point_by_track: dict[int, int],
    rotations: list[np.ndarray | None],
    translations: list[np.ndarray | None],
    camera_matrix: np.ndarray,
    registered_views: set[int],
) -> tuple[np.ndarray, int]:
    added_count = 0
    for track_id, observations in enumerate(tracks):
        if track_id in point_by_track:
            point_index = point_by_track[track_id]
            for view_index, keypoint_index in observations:
                if view_index in registered_views and rotations[view_index] is not None:
                    if keypoint_index not in view_track_maps[view_index]:
                        point = np.asarray(keypoints[view_index][keypoint_index].pt, dtype=float)
                        if _observation_error(
                            camera_matrix,
                            rotations[view_index],
                            translations[view_index],
                            points3d[point_index],
                            point,
                        ) <= 2.5:
                            view_track_maps[view_index][keypoint_index] = point_index
            continue

        registered_observations = [
            (view_index, keypoint_index)
            for view_index, keypoint_index in observations
            if view_index in registered_views and rotations[view_index] is not None
        ]
        if len(registered_observations) < 2:
            continue

        first_view, first_keypoint = registered_observations[0]
        last_view, last_keypoint = registered_observations[-1]
        point3d = _triangulate_candidate(
            camera_matrix,
            rotations[first_view],
            translations[first_view],
            rotations[last_view],
            translations[last_view],
            np.asarray(keypoints[first_view][first_keypoint].pt, dtype=float),
            np.asarray(keypoints[last_view][last_keypoint].pt, dtype=float),
        )
        if point3d is None:
            continue

        point_index = int(points3d.shape[0])
        points3d = np.vstack([points3d, point3d])
        point_by_track[track_id] = point_index
        for view_index, keypoint_index in registered_observations:
            view_track_maps[view_index][keypoint_index] = point_index
        added_count += 1
    return points3d, added_count


def _triangulate_candidate(
    camera_matrix: np.ndarray,
    rotation1: np.ndarray,
    translation1: np.ndarray,
    rotation2: np.ndarray,
    translation2: np.ndarray,
    point1: np.ndarray,
    point2: np.ndarray,
) -> np.ndarray | None:
    projection1 = camera_matrix @ np.hstack([rotation1, translation1.reshape(3, 1)])
    projection2 = camera_matrix @ np.hstack([rotation2, translation2.reshape(3, 1)])
    points4d = cv2.triangulatePoints(projection1, projection2, point1.reshape(2, 1), point2.reshape(2, 1))
    point3d = (points4d[:3] / points4d[3]).reshape(3)

    depth1 = float((rotation1 @ point3d.reshape(3, 1) + translation1.reshape(3, 1))[2, 0])
    depth2 = float((rotation2 @ point3d.reshape(3, 1) + translation2.reshape(3, 1))[2, 0])
    if depth1 <= 0.0 or depth2 <= 0.0:
        return None

    error1 = float(
        reprojection_error(
            camera_matrix,
            rotation1,
            translation1,
            point3d.reshape(1, 3),
            point1.reshape(1, 2),
            reference_index=1,
        )[0]
    )
    error2 = float(
        reprojection_error(
            camera_matrix,
            rotation2,
            translation2,
            point3d.reshape(1, 3),
            point2.reshape(1, 2),
            reference_index=1,
        )[0]
    )
    if max(error1, error2) > 3.0:
        return None
    return point3d


def _observation_error(
    camera_matrix: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    point3d: np.ndarray,
    image_point: np.ndarray,
) -> float:
    return float(
        reprojection_error(
            camera_matrix,
            rotation,
            translation,
            point3d.reshape(1, 3),
            image_point.reshape(1, 2),
            reference_index=1,
        )[0]
    )


def _collect_reprojection_errors(
    camera_matrix: np.ndarray,
    rotations: list[np.ndarray | None],
    translations: list[np.ndarray | None],
    points3d: np.ndarray,
    keypoints: list[list[cv2.KeyPoint]],
    view_track_maps: list[dict[int, int]],
    registered_views: set[int],
) -> list[np.ndarray]:
    observations = _collect_observations(keypoints, view_track_maps, registered_views)
    if not observations:
        return [np.asarray([0.0], dtype=float)]
    grouped: dict[int, list[tuple[int, np.ndarray]]] = {}
    for view_index, point_index, observation in observations:
        grouped.setdefault(view_index, []).append((point_index, observation))

    errors: list[np.ndarray] = []
    for view_index, point_observations in grouped.items():
        if not point_observations:
            continue
        point_indices = np.asarray([point_index for point_index, _ in point_observations], dtype=int)
        image_points = np.asarray([observation for _, observation in point_observations], dtype=float)
        rotation = rotations[view_index]
        translation = translations[view_index]
        if rotation is None or translation is None:
            continue
        reference_index = 1
        errors.append(
            reprojection_error(
                camera_matrix,
                rotation,
                translation,
                points3d[point_indices],
                image_points,
                reference_index=reference_index,
            )
        )
    return errors


def _collect_observations(
    keypoints: list[list[cv2.KeyPoint]],
    view_track_maps: list[dict[int, int]],
    registered_views: set[int],
) -> list[tuple[int, int, np.ndarray]]:
    observations: list[tuple[int, int, np.ndarray]] = []
    for view_index, track_map in enumerate(view_track_maps):
        if view_index not in registered_views:
            continue
        for keypoint_index, point_index in track_map.items():
            observations.append(
                (
                    view_index,
                    point_index,
                    np.asarray(keypoints[view_index][keypoint_index].pt, dtype=float),
                )
            )
    return observations


def _build_feature_tracks(
    keypoints: list[list[cv2.KeyPoint]],
    pairwise_matches: dict[tuple[int, int], list[cv2.DMatch]],
) -> tuple[list[list[tuple[int, int]]], dict[tuple[int, int], int]]:
    offsets: list[int] = []
    total_nodes = 0
    for image_keypoints in keypoints:
        offsets.append(total_nodes)
        total_nodes += len(image_keypoints)

    parent = list(range(total_nodes))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for (left_index, right_index), matches in pairwise_matches.items():
        for match in matches:
            union(
                offsets[left_index] + match.queryIdx,
                offsets[right_index] + match.trainIdx,
            )

    components: dict[int, list[tuple[int, int]]] = {}
    for view_index, image_keypoints in enumerate(keypoints):
        for keypoint_index in range(len(image_keypoints)):
            root = find(offsets[view_index] + keypoint_index)
            components.setdefault(root, []).append((view_index, keypoint_index))

    tracks: list[list[tuple[int, int]]] = []
    observation_to_track: dict[tuple[int, int], int] = {}
    for observations in components.values():
        seen_views: set[int] = set()
        valid = True
        for view_index, _ in observations:
            if view_index in seen_views:
                valid = False
                break
            seen_views.add(view_index)
        if not valid or len(observations) < 2:
            continue
        track_id = len(tracks)
        ordered_observations = sorted(observations)
        tracks.append(ordered_observations)
        for observation in ordered_observations:
            observation_to_track[observation] = track_id
    return tracks, observation_to_track


def _find_isolated_images(
    pairwise_matches: dict[tuple[int, int], list[cv2.DMatch]],
    num_views: int,
) -> list[int]:
    connected = {view: False for view in range(num_views)}
    for left, right in pairwise_matches:
        connected[left] = True
        connected[right] = True
    return [view for view, is_connected in connected.items() if not is_connected]


def _track_observation_for_view(
    observations: list[tuple[int, int]],
    view_index: int,
) -> int | None:
    for obs_view_index, keypoint_index in observations:
        if obs_view_index == view_index:
            return keypoint_index
    return None


def _select_bundle_adjustment_subset(
    points3d: np.ndarray,
    observations: list[tuple[int, int, np.ndarray]],
    *,
    max_points: int = 80,
) -> tuple[np.ndarray, list[tuple[int, int, np.ndarray]], dict[int, int]]:
    observation_counts: dict[int, int] = {}
    for _, point_index, _ in observations:
        observation_counts[point_index] = observation_counts.get(point_index, 0) + 1
    selected_point_indices = [
        point_index
        for point_index, _ in sorted(
            observation_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )[:max_points]
    ]
    point_index_map = {point_index: local_index for local_index, point_index in enumerate(selected_point_indices)}
    selected_observations = [
        (view_index, point_index_map[point_index], observation)
        for view_index, point_index, observation in observations
        if point_index in point_index_map
    ]
    selected_points = points3d[selected_point_indices]
    return selected_points, selected_observations, point_index_map


def _prune_high_error_points(
    camera_matrix: np.ndarray,
    rotations: list[np.ndarray | None],
    translations: list[np.ndarray | None],
    points3d: np.ndarray,
    keypoints: list[list[cv2.KeyPoint]],
    view_track_maps: list[dict[int, int]],
    registered_views: set[int],
    *,
    mean_error_threshold: float = 2.5,
    max_error_threshold: float = 4.0,
) -> tuple[np.ndarray, list[dict[int, int]]]:
    observations = _collect_observations(keypoints, view_track_maps, registered_views)
    if not observations:
        return points3d, view_track_maps

    point_errors: dict[int, list[float]] = {}
    for view_index, point_index, observation in observations:
        rotation = rotations[view_index]
        translation = translations[view_index]
        if rotation is None or translation is None:
            continue
        error = _observation_error(
            camera_matrix,
            rotation,
            translation,
            points3d[point_index],
            observation,
        )
        point_errors.setdefault(point_index, []).append(error)

    keep_indices = {
        point_index
        for point_index, errors in point_errors.items()
        if np.mean(errors) <= mean_error_threshold and max(errors) <= max_error_threshold
    }
    if not keep_indices:
        return points3d, view_track_maps

    index_map = {old_index: new_index for new_index, old_index in enumerate(sorted(keep_indices))}
    pruned_points = points3d[sorted(keep_indices)]
    pruned_track_maps: list[dict[int, int]] = []
    for track_map in view_track_maps:
        pruned_track_maps.append(
            {
                keypoint_index: index_map[point_index]
                for keypoint_index, point_index in track_map.items()
                if point_index in index_map
            }
        )
    return pruned_points, pruned_track_maps
