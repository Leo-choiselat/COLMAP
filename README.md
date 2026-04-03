# colmap-rust

`colmap-rust` is a correctness-first sparse reconstruction prototype focused on a small, testable path to COLMAP-like structure-from-motion. It is not a full reimplementation of upstream COLMAP. The design goal is narrower: keep the dependency surface small, validate each stage on tiny subsets first, and make the current behavior easy to inspect.

## Why this exists

The official COLMAP repository is `https://github.com/colmap/colmap`. Its install surface is powerful but heavy: the official documentation lists dependencies such as Boost, Eigen, FLANN, FreeImage, SQLite, Glog, GFlags, Qt, CGAL, and Ceres, with optional CUDA support.

This repo takes the opposite path:

- start from tiny synthetic or generated image subsets
- keep dependencies minimal
- prove the geometry with unit tests
- expose diagnostics instead of hiding pipeline state
- expand scope only after the smaller stage works

## Current Status

What works now:

- two-view reconstruction from calibrated correspondences
- two-image sparse reconstruction from actual image files
- graph-based multi-image registration from a small unordered image set
- map growth from newly triangulated tracks
- bundle adjustment
- graph diagnostics for match quality and connectivity

What is still missing for anything close to full COLMAP parity:

- persistent feature / match database
- larger-scale image graph management
- dense stereo
- meshing
- production-grade robustness on real photo collections

## Milestones

1. Verified geometry core on synthetic correspondences.
2. Real image-pair reconstruction with one extra vision dependency.
3. Small multi-view incremental registration on tracked correspondences.
4. Real multi-image registration by tracking points through registered views.
5. Incremental map growth from newly triangulated tracks after registration.
6. Bundle adjustment for joint refinement of poses and sparse points.
7. Robustify on small real datasets before any larger expansion.
8. Add richer track management after the mapping core is stable.

## Main Commands

The current implementation supports:

- two-view geometry from JSON correspondences
- real-image pair reconstruction
- graph analysis for an image directory
- graph-based multi-image reconstruction
- synthetic sequence generation for controlled tests

## Quick Start

Create a tiny dataset:

```bash
uv run colmap-rust synthetic --output data/tiny_scene.json --points 32 --seed 7
```

Run reconstruction:

```bash
uv run colmap-rust reconstruct --input data/tiny_scene.json --output out/reconstruction.json --ply out/points.ply
```

Generate a tiny image pair and reconstruct from actual PNG files:

```bash
uv run colmap-rust demo-images --output-dir data/demo_images --points 64 --seed 7
uv run colmap-rust reconstruct-images \
  --image1 data/demo_images/image_1.png \
  --image2 data/demo_images/image_2.png \
  --output out/image_reconstruction.json \
  --ply out/image_points.ply
```

If you know the focal length in pixels, pass `--focal-length`; otherwise the CLI defaults to `max(image width, image height)` as a practical starting heuristic.

Analyze an image folder before reconstructing:

```bash
uv run colmap-rust analyze-image-graph \
  --image-dir data/demo_sequence \
  --output out/graph_diagnostics.json
```

Generate and reconstruct a tiny image sequence from actual PNG files:

```bash
uv run colmap-rust demo-image-sequence --output-dir data/demo_sequence --views 5 --points 80 --seed 7
uv run colmap-rust reconstruct-image-sequence \
  --image-dir data/demo_sequence \
  --output out/image_sequence_reconstruction.json \
  --ply out/image_sequence_points.ply
```

Use `--min-pair-matches` to prune weak graph edges when a real image set is noisy or only loosely connected.

The reconstruction JSON also reports graph diagnostics such as total candidate edges, retained edges, largest connected component size, and tracks built.

Generate and reconstruct a tiny calibrated sequence:

```bash
uv run colmap-rust synthetic-sequence --output data/sequence.json --views 4 --points 48 --seed 7
uv run colmap-rust reconstruct-sequence --input data/sequence.json --output out/sequence_reconstruction.json --ply out/sequence_points.ply
```

Run tests:

```bash
uv run pytest
```

## Outputs

`reconstruct-image-sequence` writes JSON fields that are useful for debugging:

- `mean_reprojection_error`
- `registered_views`
- `new_points_added`
- `graph_edges_used`
- `total_candidate_edges`
- `largest_component_size`
- `tracks_built`

If a real dataset fails, start with `analyze-image-graph` and inspect those fields before changing the mapper.

## Architecture

- [`src/colmap_rust/geometry.py`](src/colmap_rust/geometry.py): geometry core for calibrated correspondences
- [`src/colmap_rust/bundle_adjustment.py`](src/colmap_rust/bundle_adjustment.py): nonlinear sparse reconstruction refinement
- [`src/colmap_rust/image_pipeline.py`](src/colmap_rust/image_pipeline.py): image graph analysis, real-image reconstruction, and graph-based mapping
- [`src/colmap_rust/multi_view.py`](src/colmap_rust/multi_view.py): incremental calibrated multi-view registration
- [`src/colmap_rust/synthetic.py`](src/colmap_rust/synthetic.py): tiny synthetic scenes for subset-first experiments
- [`src/colmap_rust/demo_images.py`](src/colmap_rust/demo_images.py): deterministic synthetic PNG pairs and sequences
- [`src/colmap_rust/io.py`](src/colmap_rust/io.py): JSON and PLY serialization
- [`src/colmap_rust/cli.py`](src/colmap_rust/cli.py): small user-facing command line

## Development

Run the test suite:

```bash
uv run pytest -q
```

The test suite is intentionally built around small subsets and generated image sequences so changes stay fast to validate.

## Why Python Here

Rust would be a good long-term target for performance, but Rust is not installed in this environment. Python plus `numpy`, `opencv-python-headless`, and now `scipy` is the smallest route here that still produces code that is mathematically clear, testable, and able to perform real nonlinear refinement. If this grows beyond the current scope, the geometry kernels are straightforward candidates for a later Rust or C++ backend.
