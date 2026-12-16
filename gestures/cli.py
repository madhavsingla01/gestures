"""Command-line interface for the Gestures library."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import time

import numpy as np


def _positive_int(value: str) -> int:
    """Parse an integer CLI option that must be greater than zero."""
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def cmd_info(args) -> None:
    """Print system and package diagnostic info."""
    import gestures
    from gestures.models import FACE_LANDMARKER, HAND_LANDMARKER, POSE_LANDMARKER

    print(f"Gestures Library v{gestures.__version__}")
    print("\nBundled Models:")
    print(f"  Hand Model: {'[OK] Present' if HAND_LANDMARKER.is_file() else '[MISSING]'} ({HAND_LANDMARKER})")
    print(f"  Face Model: {'[OK] Present' if FACE_LANDMARKER.is_file() else '[MISSING]'} ({FACE_LANDMARKER})")
    print(f"  Pose Model: {'[OK] Present' if POSE_LANDMARKER.is_file() else '[MISSING]'} ({POSE_LANDMARKER})")

    print("\nAvailable Gesture Packs:")
    from gestures.packs import asl, face, mudras, numbers, pose, static
    print(f"  Hand Static:    {len(static.pack)} gestures")
    print(f"  Hand Numbers:   {len(numbers.pack)} gestures")
    print(f"  Hand ASL:       {len(asl.pack)} gestures")
    print(f"  Hand Mudras:    {len(mudras.pack)} gestures")
    print(f"  Face Expr:      {len(face.pack)} expressions")
    print(f"  Pose Actions:   {len(pose.pack)} postures")


def cmd_test_cam(args) -> None:
    """Run webcam scanner and interactive tester."""
    from gestures.camera_diagnostics import main as cam_main
    cam_main()


def cmd_demo(args) -> None:
    """Run an interactive demo for hand, face, or pose."""
    from gestures.vision import Vision
    from gestures.packs import static, numbers, asl, mudras

    model_type = args.model.lower()
    print(f"Starting {model_type.upper()} gesture recognition demo...")

    if model_type == "hand":
        pack_map = {
            "static": static.pack,
            "numbers": numbers.pack,
            "asl": asl.pack,
            "mudras": mudras.pack,
            "all": static.pack + numbers.pack + asl.pack + mudras.pack,
        }
        selected_pack = pack_map.get(args.pack, static.pack)
        vision = Vision.hand(
            packs=selected_pack,
            tracking=True,
            annotations=True,
            lighting_correction=args.enhance,
            noise_reduction=args.enhance,
        )
    elif model_type == "face":
        vision = Vision.face(
            expressions=True,
            annotations=True,
            tracking=True,
            lighting_correction=args.enhance,
            noise_reduction=args.enhance,
        )
    elif model_type == "pose":
        vision = Vision.pose(
            actions=True,
            annotations=True,
            tracking=True,
            lighting_correction=args.enhance,
            noise_reduction=args.enhance,
        )
    else:
        print(f"Unknown model type '{model_type}'. Choose 'hand', 'face', or 'pose'.")
        return

    with vision:
        vision.camera(camera_id=args.camera, width=args.width, height=args.height).run()


def cmd_benchmark(args) -> None:
    """Measure inference latency and throughput (FPS)."""
    from gestures.core.config import VisionConfig
    from gestures.hand.hand_model import HandModel
    from gestures.face.face_model import FaceModel
    from gestures.pose.pose_model import PoseModel

    print(f"Benchmarking inference over {args.frames} synthetic frames.")
    print("Warm-up: 5 frames per model; preprocessing: disabled.")
    print("Configuration: landmarks and gesture processing enabled.")
    synthetic = np.full((480, 640, 3), 128, dtype=np.uint8)

    with ExitStack() as stack:
        models = {
            "HandModel": stack.enter_context(HandModel(config=VisionConfig(landmark=True, gesture=True))),
            "FaceModel": stack.enter_context(FaceModel(config=VisionConfig(landmark=True, gesture=True))),
            "PoseModel": stack.enter_context(PoseModel(config=VisionConfig(landmark=True, gesture=True))),
        }

        for name, model in models.items():
            # Warmup
            for _ in range(5):
                model.process(synthetic)

            start = time.perf_counter()
            for _ in range(args.frames):
                model.process(synthetic)
            elapsed = time.perf_counter() - start

            fps = args.frames / elapsed
            latency_ms = (elapsed / args.frames) * 1000
            print(f"  {name:12}: {fps:6.1f} FPS | {latency_ms:5.1f} ms/frame")


def cmd_plugins(args) -> None:
    """List or validate registered/entry-point plugins (opt-in)."""
    from gestures.plugins import PluginRegistry, discover_entry_point_plugins, run_plugin_conformance

    registry = PluginRegistry()
    if getattr(args, "discover", False):
        discover_entry_point_plugins(registry, allow_untrusted=getattr(args, "allow_untrusted", False))

    action = getattr(args, "plugins_command", "list")
    manifests = registry.list_manifests()
    if action == "list":
        if not manifests:
            print("No plugins registered.")
            return
        for manifest in manifests:
            print(f"{manifest.name} {manifest.version} [{manifest.extension_point}]")
        return

    if action == "check":
        if not manifests:
            print("No plugins to check.")
            return
        failures = 0
        for manifest in manifests:
            try:
                instance = registry.activate(manifest.name, allow_untrusted=getattr(args, "allow_untrusted", False))
                result = run_plugin_conformance(manifest, instance)
                status = "PASS" if result.passed else "FAIL"
                print(f"{status}: {manifest.name} [{manifest.extension_point}]")
                for err in result.errors:
                    print(f"  - {err}")
                if not result.passed:
                    failures += 1
            finally:
                registry.deactivate(manifest.name)
        if failures:
            raise SystemExit(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="gestures",
        description="Gestures — Universal Computer Vision Gesture Recognition CLI",
    )
    subparsers = parser.add_subparsers(dest="command")

    # Info
    subparsers.add_parser("info", help="Display version and model asset diagnostics")

    # Test-cam
    subparsers.add_parser("test-cam", help="Scan and preview available webcams")

    # Demo
    demo_parser = subparsers.add_parser("demo", help="Run interactive camera gesture demo")
    demo_parser.add_argument("--model", choices=["hand", "face", "pose"], default="hand", help="Vision model to run")
    demo_parser.add_argument("--pack", choices=["static", "numbers", "asl", "mudras", "all"], default="static", help="Gesture pack for hand model")
    demo_parser.add_argument("--camera", default="auto", help="Camera index or 'auto'")
    demo_parser.add_argument("--width", type=_positive_int, default=640, help="Feed width")
    demo_parser.add_argument("--height", type=_positive_int, default=480, help="Feed height")
    demo_parser.add_argument("--enhance", action="store_true", help="Enable CLAHE and noise reduction")

    # Benchmark
    bench_parser = subparsers.add_parser("benchmark", help="Benchmark model inference speed")
    bench_parser.add_argument("--frames", type=_positive_int, default=60, help="Number of benchmark iterations")

    # Plugins
    plugins_parser = subparsers.add_parser("plugins", help="Inspect or validate explicit gesture plugins")
    plugins_sub = plugins_parser.add_subparsers(dest="plugins_command")
    p_list = plugins_sub.add_parser("list", help="List plugins")
    p_list.add_argument("--discover", action="store_true", help="Opt in to scanning entry points")
    p_list.add_argument("--allow-untrusted", action="store_true", help="Allow trusted_in_process=False plugins")
    p_check = plugins_sub.add_parser("check", help="Run conformance checks on plugins")
    p_check.add_argument("--discover", action="store_true", help="Opt in to scanning entry points")
    p_check.add_argument("--allow-untrusted", action="store_true", help="Allow trusted_in_process=False plugins")

    args = parser.parse_args(argv)
    if args.command == "info":
        cmd_info(args)
    elif args.command == "test-cam":
        cmd_test_cam(args)
    elif args.command == "demo":
        cmd_demo(args)
    elif args.command == "benchmark":
        cmd_benchmark(args)
    elif args.command == "plugins":
        cmd_plugins(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()


__all__ = ["cmd_benchmark", "cmd_demo", "cmd_info", "cmd_plugins", "cmd_test_cam", "main"]
