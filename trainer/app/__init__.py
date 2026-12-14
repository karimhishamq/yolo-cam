"""yolo-cam trainer: imports objects taught by customers, trains / benchmarks models, publishes model packages."""

# The trainer software version = the name of the git branch this code is released from: "V" + a number (V1, V2, V3 ...;
# 1..9999, no leading zeros, ordered by the number). Same rule as DETECTOR_VERSION: a release of branch V<n> is detector
# V<n> and trainer V<n>, built and published separately (tools/build_package.py --module trainer reads it from here,
# refuses to build on a V<n> branch with another name, and the package's manifest must say the same). Shown in the
# trainer's "System updates" tab. The next release is made on a new branch V<n+1> with TRAINER_VERSION set to that name.
TRAINER_VERSION = "V1"
