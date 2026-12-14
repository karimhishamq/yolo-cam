"""yolo-cam launcher: the container entry point (`python -m launcher [--module detector|trainer]`) of BOTH the detector and
the trainer image. ONE shared package at the repository root (launcher/), copied into each image as /app/launcher through a
Compose `additional_contexts` entry (`COPY --from=launcher`). Baked into the image and NEVER replaced by a software
package (packages only carry a module's app/ and web/ trees).

It runs the module's web app (uvicorn app.server:app for the detector, uvicorn app.main:app for the trainer) as a child
process, either the built-in code in /app or an installed version from /data/software/versions/<version>, re-verifies
installed code (ed25519 signature + SHA-256 of every file) before running it, switches versions on request, and falls
back to the previous working version (or the built-in one) by itself when a version does not become healthy or keeps
crashing. See docs/architecture.md, "Software updates (detector + trainer)".

Modules: modules (what differs between detector and trainer: kind, version constant, required files, uvicorn target,
port, health path, env prefix, base-id inputs), base (<PREFIX>_BASE id of the image's libraries), swpkg (package format,
verification, data layout shared with the apps), supervisor (state machine + child process supervision).
"""

# Contract version between the launcher and the app code it runs (state.json / request.json layout, swpkg API). Part of
# the base id: a package built against another launcher contract is never installed on this image.
# 2: module-aware launcher (detector + trainer), packages carry kind "detector" | "trainer".
LAUNCHER_API = 2
