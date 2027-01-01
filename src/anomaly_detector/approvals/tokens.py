"""Signed, single-use approval tokens (HMAC-SHA256).

A token names one proposal, one action (approve or reject), the person it was issued to and an
expiry. Format: "v1.<payload>.<signature>", both base64url without padding, where the signature
is HMAC-SHA256 over "v1.<payload>". The secret comes from the APPROVAL_TOKEN_SECRET environment
variable and is never stored. Single use is enforced by the queue: a token id can appear on only
one decision.
"""

import base64
import binascii
import hashlib
import hmac
import json
import os
import secrets
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta

SECRET_ENV = "APPROVAL_TOKEN_SECRET"
MIN_SECRET_BYTES = 32
VERSION = "v1"
ACTIONS = {"approve": "approved", "reject": "rejected"}
DEFAULT_TTL = timedelta(hours=24)


class InvalidToken(Exception):
    pass


@dataclass(frozen=True)
class Claims:
    tid: str  # token id
    pid: str  # proposal id
    act: str  # approve | reject
    sub: str  # the person the token was issued to; recorded as the decision's actor
    iat: int  # issued at, Unix seconds
    exp: int  # expires at, Unix seconds


def load_secret(environ=os.environ) -> bytes:
    value = environ.get(SECRET_ENV, "")
    secret = value.encode()
    if len(secret) < MIN_SECRET_BYTES:
        raise RuntimeError(
            f"set {SECRET_ENV} to a random secret of at least {MIN_SECRET_BYTES} bytes, e.g. "
            'python -c "import secrets; print(secrets.token_urlsafe(48))"'
        )
    return secret


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(secret: bytes, signed: str) -> bytes:
    return hmac.new(secret, signed.encode(), hashlib.sha256).digest()


def issue(
    secret: bytes,
    proposal_id: str,
    action: str,
    actor: str,
    now: datetime,
    ttl: timedelta = DEFAULT_TTL,
) -> str:
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {sorted(ACTIONS)}")
    if not actor.strip():
        raise ValueError("a token must be issued to a named person")
    if ttl <= timedelta(0):
        raise ValueError("ttl must be positive")
    iat = int(now.timestamp())
    exp = iat + int(ttl.total_seconds())
    claims = Claims(secrets.token_hex(16), proposal_id, action, actor.strip(), iat, exp)
    payload = _b64(json.dumps(asdict(claims), sort_keys=True, separators=(",", ":")).encode())
    signed = f"{VERSION}.{payload}"
    return f"{signed}.{_b64(_sign(secret, signed))}"


def verify(secret: bytes, token: str, now: datetime) -> Claims:
    """The token's claims if its signature is valid and it has not expired."""
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != VERSION:
        raise InvalidToken("malformed token")
    signed = f"{parts[0]}.{parts[1]}"
    try:
        signature = _unb64(parts[2])
    except (binascii.Error, ValueError):
        raise InvalidToken("malformed signature") from None
    if not hmac.compare_digest(signature, _sign(secret, signed)):
        raise InvalidToken("bad signature")
    try:
        claims = Claims(**json.loads(_unb64(parts[1])))
    except (binascii.Error, ValueError, TypeError):
        raise InvalidToken("malformed payload") from None
    if claims.act not in ACTIONS:
        raise InvalidToken("unknown action")
    if now.timestamp() >= claims.exp:
        raise InvalidToken("expired")
    return claims
