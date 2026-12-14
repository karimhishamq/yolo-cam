"""yolo-cam detector launcher: the container's entry point (`python -m launcher`). Baked into the image and NEVER replaced
by a software package (packages only carry the detector's app/ and web/ trees).

It runs the detector (uvicorn app.server:app) as a child process, either the built-in code in /app or an installed
detector version from /data/software/versions/<version>, re-verifies installed code (ed25519 signature + SHA-256 of every
file) before running it, switches versions on request, and falls back to the previous working version (or the built-in
one) by itself when a version does not become healthy or keeps crashing. See docs/architecture.md, "Detector software
updates".

Modules: base (DETECTOR_BASE id of the image's libraries), swpkg (package format, verification, data layout shared with
the detector app), supervisor (state machine + child process supervision).
"""

# Contract version between the launcher and the detector app code it runs (state.json / request.json layout, swpkg
# API). Part of the base id: a package built against another launcher contract is never installed on this image.
LAUNCHER_API = 1
