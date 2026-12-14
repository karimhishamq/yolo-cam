"""yolo-cam detector: ONNX inference + WebSocket/HTTP API + Detect UI. Standalone (no runtime link to the trainer)."""

# The detector software version = the name of the git branch this code is released from: "V" + a number (V1, V2, V3 ...;
# 1..9999, no leading zeros, ordered by the number). Reported to the update server on every check, shown in the "System
# updates" tab, and the version of a software package built from this tree (tools/build_package.py --module detector reads it
# from here, refuses to build on a V<n> branch with another name, and the package's manifest must say the same).
# The next release is made on a new branch V<n+1> with DETECTOR_VERSION set to that name.
DETECTOR_VERSION = "V1"
