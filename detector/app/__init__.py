"""yolo-cam detector: ONNX inference + WebSocket/HTTP API + Detect UI. Standalone (no runtime link to the trainer)."""

# The detector software version (semver x.y.z). Reported to the update server on every check, shown in the "System
# updates" tab, and the version of a software package built from this tree (tools/build_detector_package.py reads it
# from here; the package's manifest must say the same). Bump it for every package you publish.
DETECTOR_VERSION = "1.2.0"
