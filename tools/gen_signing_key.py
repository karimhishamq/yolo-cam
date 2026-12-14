"""Generate the company's ed25519 key pair for signing detector and trainer software packages (run ONCE, by a person).

    python tools/gen_signing_key.py [--out ~/.yolo-cam/detector-signing.key]

Writes the PRIVATE key (PEM, PKCS#8; encrypted when env SIGNING_KEY_PASSPHRASE is set) with mode 0600 and prints the
PUBLIC key (base64 of the raw 32 bytes). The private key never goes into the repo, the update server or the trainer:
keep it (and a backup) with the person who releases versions. The public key goes to every detector as
DETECTOR_SOFTWARE_PUBKEY, to the trainer as TRAINER_SOFTWARE_PUBKEY (and optionally to the update server as
UPDATE_SOFTWARE_PUBKEY). Losing the private key means new packages need a new key pair, and every detector / the trainer a
new public key.

Needs `cryptography` (pip install cryptography==44.0.0).
"""
import argparse
import base64
import os
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(Path.home() / ".yolo-cam" / "detector-signing.key"), help="private key file to create")
    a = ap.parse_args(argv)
    from cryptography.hazmat.primitives import serialization as ser
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    out = Path(a.out).expanduser()
    if out.exists():
        sys.exit(f"{out} already exists - refusing to overwrite a signing key")
    out.parent.mkdir(parents=True, exist_ok=True)
    key = Ed25519PrivateKey.generate()
    pw = os.environ.get("SIGNING_KEY_PASSPHRASE")
    enc = ser.BestAvailableEncryption(pw.encode()) if pw else ser.NoEncryption()
    pem = key.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, enc)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(pem)
    pub = base64.b64encode(key.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw)).decode()
    print(f"private key written to {out} ({'encrypted' if pw else 'NOT encrypted - set SIGNING_KEY_PASSPHRASE to encrypt'})")
    print("keep it secret and backed up; never commit it, never copy it to the update server or the trainer")
    print()
    print(f"public key (base64): {pub}")
    print(f"  detector .env:       DETECTOR_SOFTWARE_PUBKEY={pub}")
    print(f"  trainer (company):   TRAINER_SOFTWARE_PUBKEY={pub}")
    print(f"  update server .env:  UPDATE_SOFTWARE_PUBKEY={pub}   (optional: reject unsigned uploads)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
