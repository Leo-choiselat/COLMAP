from __future__ import annotations

import argparse
from pathlib import Path

from .demo_images import generate_demo_image_pair, generate_demo_image_sequence
from .geometry import reconstruct_two_view
from .image_pipeline import (
    analyze_image_graph,
    ImageReconstructionConfig,
    reconstruct_from_images,
    reconstruct_sequence_from_images,
)
from .io import (
    load_multi_view_data,
    load_two_view_data,
    save_multi_view_data,
    save_image_graph_diagnostics,
    save_multi_view_reconstruction,
    save_reconstruction,
    save_two_view_data,
    write_ply,
)
from .multi_view import reconstruct_multi_view
from .synthetic import generate_synthetic_scene, generate_synthetic_sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="colmap-rust",
        description="A minimal, dependency-light two-view SfM prototype built for correctness-first iteration.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    synthetic = subparsers.add_parser(
        "synthetic",
        help="Generate a small synthetic correspondence dataset for fast experiments.",
    )
    synthetic.add_argument("--output", required=True, help="Path to the output JSON dataset.")
    synthetic.add_argument("--points", type=int, default=32, help="Number of 3D points.")
    synthetic.add_argument("--seed", type=int, default=7, help="Random seed.")

    sequence = subparsers.add_parser(
        "synthetic-sequence",
        help="Generate a small calibrated multi-view sequence with consistent point tracks.",
    )
    sequence.add_argument("--output", required=True, help="Path to the output JSON dataset.")
    sequence.add_argument("--views", type=int, default=4, help="Number of camera views.")
    sequence.add_argument("--points", type=int, default=48, help="Number of 3D points.")
    sequence.add_argument("--seed", type=int, default=7, help="Random seed.")

    demo_images = subparsers.add_parser(
        "demo-images",
        help="Generate a small synthetic image pair for subset-first testing on real image files.",
    )
    demo_images.add_argument("--output-dir", required=True, help="Directory for the generated PNGs.")
    demo_images.add_argument("--points", type=int, default=48, help="Number of textured synthetic points.")
    demo_images.add_argument("--seed", type=int, default=7, help="Random seed.")

    demo_sequence = subparsers.add_parser(
        "demo-image-sequence",
        help="Generate a small synthetic multi-image sequence for subset-first testing on image files.",
    )
    demo_sequence.add_argument("--output-dir", required=True, help="Directory for the generated PNGs.")
    demo_sequence.add_argument("--views", type=int, default=4, help="Number of images to generate.")
    demo_sequence.add_argument("--points", type=int, default=64, help="Number of textured synthetic points.")
    demo_sequence.add_argument("--seed", type=int, default=7, help="Random seed.")

    reconstruct = subparsers.add_parser(
        "reconstruct",
        help="Recover relative pose and sparse 3D points from two calibrated views.",
    )
    reconstruct.add_argument("--input", required=True, help="Path to the input JSON dataset.")
    reconstruct.add_argument("--output", required=True, help="Path to the output JSON reconstruction.")
    reconstruct.add_argument("--ply", help="Optional path for an ASCII PLY sparse point cloud.")

    reconstruct_sequence = subparsers.add_parser(
        "reconstruct-sequence",
        help="Incrementally register multiple calibrated views from tracked correspondences.",
    )
    reconstruct_sequence.add_argument("--input", required=True, help="Path to the input multi-view JSON dataset.")
    reconstruct_sequence.add_argument("--output", required=True, help="Path to the output JSON reconstruction.")
    reconstruct_sequence.add_argument("--ply", help="Optional path for an ASCII PLY sparse point cloud.")

    reconstruct_images = subparsers.add_parser(
        "reconstruct-images",
        help="Recover sparse 3D structure directly from two image files.",
    )
    reconstruct_images.add_argument("--image1", required=True, help="Path to the first image.")
    reconstruct_images.add_argument("--image2", required=True, help="Path to the second image.")
    reconstruct_images.add_argument(
        "--focal-length",
        type=float,
        help="Camera focal length in pixels. Defaults to max(image width, image height).",
    )
    reconstruct_images.add_argument("--output", required=True, help="Path to the output JSON reconstruction.")
    reconstruct_images.add_argument("--ply", help="Optional path for an ASCII PLY sparse point cloud.")
    reconstruct_images.add_argument("--cx", type=float, help="Principal point x-coordinate in pixels.")
    reconstruct_images.add_argument("--cy", type=float, help="Principal point y-coordinate in pixels.")
    reconstruct_images.add_argument("--max-features", type=int, default=4000, help="Maximum ORB features.")
    reconstruct_images.add_argument("--ratio-test", type=float, default=0.75, help="Lowe ratio threshold.")
    reconstruct_images.add_argument("--ransac-threshold", type=float, default=1.0, help="RANSAC threshold in pixels.")
    reconstruct_images.add_argument("--min-pair-matches", type=int, default=20, help="Minimum pairwise matches for graph edges.")

    reconstruct_image_sequence = subparsers.add_parser(
        "reconstruct-image-sequence",
        help="Register a sequence of image files by tracking features through the first image.",
    )
    reconstruct_image_sequence.add_argument("--image-dir", required=True, help="Directory containing ordered PNG/JPG images.")
    reconstruct_image_sequence.add_argument(
        "--focal-length",
        type=float,
        help="Camera focal length in pixels. Defaults to max(image width, image height).",
    )
    reconstruct_image_sequence.add_argument("--output", required=True, help="Path to the output JSON reconstruction.")
    reconstruct_image_sequence.add_argument("--ply", help="Optional path for an ASCII PLY sparse point cloud.")
    reconstruct_image_sequence.add_argument("--cx", type=float, help="Principal point x-coordinate in pixels.")
    reconstruct_image_sequence.add_argument("--cy", type=float, help="Principal point y-coordinate in pixels.")
    reconstruct_image_sequence.add_argument("--max-features", type=int, default=4000, help="Maximum ORB features.")
    reconstruct_image_sequence.add_argument("--ratio-test", type=float, default=0.75, help="Lowe ratio threshold.")
    reconstruct_image_sequence.add_argument("--ransac-threshold", type=float, default=1.0, help="RANSAC/PnP threshold in pixels.")
    reconstruct_image_sequence.add_argument("--min-pair-matches", type=int, default=20, help="Minimum pairwise matches for graph edges.")

    analyze_graph = subparsers.add_parser(
        "analyze-image-graph",
        help="Analyze pairwise matches and connectivity for an image directory without reconstructing.",
    )
    analyze_graph.add_argument("--image-dir", required=True, help="Directory containing ordered PNG/JPG images.")
    analyze_graph.add_argument("--output", required=True, help="Path to the output JSON diagnostics.")
    analyze_graph.add_argument("--max-features", type=int, default=4000, help="Maximum ORB features.")
    analyze_graph.add_argument("--ratio-test", type=float, default=0.75, help="Lowe ratio threshold.")
    analyze_graph.add_argument("--min-pair-matches", type=int, default=20, help="Minimum pairwise matches for retained graph edges.")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "synthetic":
        dataset = generate_synthetic_scene(seed=args.seed, num_points=args.points)
        save_two_view_data(args.output, dataset)
        return

    if args.command == "synthetic-sequence":
        dataset = generate_synthetic_sequence(seed=args.seed, num_views=args.views, num_points=args.points)
        save_multi_view_data(args.output, dataset)
        return

    if args.command == "demo-images":
        generate_demo_image_pair(args.output_dir, seed=args.seed, num_points=args.points)
        return

    if args.command == "demo-image-sequence":
        generate_demo_image_sequence(
            args.output_dir,
            seed=args.seed,
            num_views=args.views,
            num_points=args.points,
        )
        return

    if args.command == "reconstruct":
        dataset = load_two_view_data(args.input)
        result = reconstruct_two_view(dataset)
        save_reconstruction(args.output, result)
        if args.ply:
            write_ply(args.ply, result.points3d)
        return

    if args.command == "reconstruct-sequence":
        dataset = load_multi_view_data(args.input)
        result = reconstruct_multi_view(dataset)
        save_multi_view_reconstruction(args.output, result)
        if args.ply:
            write_ply(args.ply, result.points3d)
        return

    if args.command == "reconstruct-images":
        config = ImageReconstructionConfig(
            focal_length=args.focal_length,
            cx=args.cx,
            cy=args.cy,
            max_features=args.max_features,
            ratio_test=args.ratio_test,
            ransac_threshold=args.ransac_threshold,
            min_pair_matches=args.min_pair_matches,
        )
        result, _, _ = reconstruct_from_images(args.image1, args.image2, config)
        save_reconstruction(args.output, result)
        if args.ply:
            write_ply(args.ply, result.points3d)
        return

    if args.command == "reconstruct-image-sequence":
        config = ImageReconstructionConfig(
            focal_length=args.focal_length,
            cx=args.cx,
            cy=args.cy,
            max_features=args.max_features,
            ratio_test=args.ratio_test,
            ransac_threshold=args.ransac_threshold,
            min_pair_matches=args.min_pair_matches,
        )
        image_dir = Path(args.image_dir)
        image_paths = sorted(
            str(path)
            for pattern in ("*.png", "*.jpg", "*.jpeg")
            for path in image_dir.glob(pattern)
        )
        result = reconstruct_sequence_from_images(image_paths, config)
        save_multi_view_reconstruction(args.output, result)
        if args.ply:
            write_ply(args.ply, result.points3d)
        return

    if args.command == "analyze-image-graph":
        config = ImageReconstructionConfig(
            max_features=args.max_features,
            ratio_test=args.ratio_test,
            min_pair_matches=args.min_pair_matches,
        )
        image_dir = Path(args.image_dir)
        image_paths = sorted(
            str(path)
            for pattern in ("*.png", "*.jpg", "*.jpeg")
            for path in image_dir.glob(pattern)
        )
        diagnostics = analyze_image_graph(image_paths, config)
        save_image_graph_diagnostics(args.output, diagnostics)
        return

    raise ValueError(f"Unsupported command: {args.command}")
