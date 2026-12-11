"""HMAC-based anonymization of user/account identifiers.

The salt lives OUTSIDE the repository (never committed, never published);
hashes are deterministic so cross-snapshot joins keep working.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets

DEFAULT_SALT_PATH = os.path.expanduser("~/.config/slurm-queue-time-pred/cluster.salt")


def load_salt(path: str | None = None) -> bytes:
    path = path or os.environ.get("SLURMQP_SALT_PATH", DEFAULT_SALT_PATH)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        with open(path, "rb") as fh:
            salt = fh.read().strip()
        if salt:
            return salt
    salt = secrets.token_bytes(32)
    with open(path, "wb") as fh:
        fh.write(salt)
    os.chmod(path, 0o600)
    return salt


class Anonymizer:
    """Deterministic pseudonymization: 'acct-example' -> 'a_1a2b3c4d5e6f'."""

    def __init__(self, salt: bytes | None = None):
        self.salt = salt if salt is not None else load_salt()

    def _hash(self, domain: str, value: str) -> str:
        if not value or value in ("Unknown", "None", ""):
            return f"{domain}_unknown"
        digest = hmac.new(self.salt, value.encode(), hashlib.sha256).hexdigest()[:12]
        return f"{domain}_{digest}"

    def user(self, value: str) -> str:
        return self._hash("u", value)

    def account(self, value: str) -> str:
        return self._hash("a", value)

    def account_id_int(self, value: str) -> int:
        """Integer id (original CSVs encoded accounts as ints)."""
        return int(hmac.new(self.salt, f"a:{value}".encode(), hashlib.sha256).hexdigest()[:8], 16)

    def user_id_int(self, value: str) -> int:
        """Integer id for a user (hashed; same scheme as accounts)."""
        return int(hmac.new(self.salt, f"u:{value}".encode(), hashlib.sha256).hexdigest()[:8], 16)
