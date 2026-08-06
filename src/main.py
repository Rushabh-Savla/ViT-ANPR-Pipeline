"""Command-line video entry point for ViT-ANPR-Pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2

from benchmark import Benchmark
from config import AppConfig
from pipeline import ANPRPipeline
import onnxruntime as ort

ort.preload_dlls()

def parse_arguments() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="GPU ONNX Automatic Number Plate Recognition video pipeline")
    parser.add_argument("--input", required=True, type=Path, help="Path to an input video.")
    parser.add_argument("--output", type=Path, default=None, help="Output video path. Defaults to output/videos/<input>_anpr.mp4.")
    parser.add_argument("--save-crops", action="store_true", help="Save detected vehicle and plate crops.")
    parser.add_argument("--no-gpu-overlay", action="store_true", help="Hide GPU telemetry from output frames.")
    parser.add_argument(
    "--max-frames",
    type=int,
    default=0,
    help="Process only the first N frames (0 = entire video).",
)
    return parser.parse_args()


def main() -> int:
    """Process one video and write its annotated result."""
    args = parse_arguments()
    if not args.input.is_file():
        print(f"Input video does not exist: {args.input}", file=sys.stderr)
        return 2
    config = AppConfig()
    if args.save_crops or args.no_gpu_overlay:
        config = replace(
            config,
            output=replace(
                config.output,
                save_vehicle_crops=args.save_crops,
                save_plate_crops=args.save_crops,
                show_gpu_metrics=not args.no_gpu_overlay,
            ),
        )
    config.paths.create_output_directories()
    if args.output is None:
        output_path = config.paths.output_videos / f"{args.input.stem}_anpr.mp4"
    else:
        output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        print(f"Unable to open input video: {args.input}", file=sys.stderr)
        return 2
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        capture.release()
        print("Input video has invalid frame dimensions.", file=sys.stderr)
        return 2
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*config.output.codec), source_fps, (width, height))
    if not writer.isOpened():
        capture.release()
        print(f"Unable to create output video: {output_path}", file=sys.stderr)
        return 2
    benchmark = Benchmark()
    try:
        pipeline = ANPRPipeline(config, benchmark)
        processed = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame is None or frame.size == 0:
                print(f"Skipping invalid frame {processed}.", file=sys.stderr)
                processed += 1
                continue
            annotated, records, latency_ms = pipeline.process(frame)
            writer.write(annotated)
            processed += 1

            print(
                f"Frame {processed}/{frame_count if frame_count > 0 else '?'} | "
                f"plates={len(records)} | latency={latency_ms:.1f} ms"
            )

            if args.max_frames > 0 and processed >= args.max_frames:
                print(f"Stopping after {processed} frame(s).")
                break
        report = benchmark.report()
        report_path = config.paths.logs / f"{output_path.stem}_benchmark.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved video: {output_path}")
        print(f"Saved benchmark: {report_path}")
        return 0
    except (FileNotFoundError, RuntimeError, ValueError, cv2.error) as error:
        print(f"ANPR processing failed: {error}", file=sys.stderr)
        return 1
    finally:
        capture.release()
        writer.release()
        benchmark.close()


if __name__ == "__main__":
    raise SystemExit(main())
