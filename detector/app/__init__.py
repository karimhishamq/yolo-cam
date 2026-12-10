"""yolo-cam detector: ONNX inference + WebSocket/HTTP API + Detect UI. Standalone (no runtime link to the trainer)."""

# Reported to the update server on every check. TODO(software-updates): a separate updater component will compare this
# with the software release offered in the check reply ("software", null for now) and replace the detector image.
DETECTOR_VERSION = "1.0.0"
