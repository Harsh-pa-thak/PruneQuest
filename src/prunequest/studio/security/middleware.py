"""
Security middleware and controls for PruneQuest Studio.
Enforces loopback origin protection, host header validation,
path traversal checks, and token sanitization.
"""

from ipaddress import ip_address
import re
from pathlib import Path
from typing import Set, Optional
from urllib.parse import urlsplit
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response


_AUTHORITY = re.compile(r"(\[[0-9A-Fa-f:.]+\]|[^\s:/?#@\\\[\]]+)(?::[0-9]+)?")


def _normalized_host(host: str) -> str:
    try:
        return str(ip_address(host))
    except ValueError:
        return host.lower()


def _authority_host(authority: str) -> Optional[str]:
    if not _AUTHORITY.fullmatch(authority):
        return None
    try:
        parsed = urlsplit(f"//{authority}")
        # Accessing port validates the permitted numeric range.
        _ = parsed.port
        return _normalized_host(parsed.hostname) if parsed.hostname is not None else None
    except ValueError:
        return None


def _origin_host(origin: str) -> Optional[str]:
    if any(char.isspace() for char in origin):
        return None
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or parsed.path or parsed.query or parsed.fragment:
        return None
    return _authority_host(parsed.netloc)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """
    Validates Host and Origin headers to guard against DNS rebinding
    and Cross-Site Request Forgery (CSRF).
    """

    def __init__(self, app, allowed_hosts: Optional[Set[str]] = None):
        super().__init__(app)
        configured_hosts = allowed_hosts or {"127.0.0.1", "localhost", "::1", "0.0.0.0", "testserver"}
        self.allowed_hosts = {
            _normalized_host(host.removeprefix("[").removesuffix("]")) for host in configured_hosts
        }

    async def dispatch(self, request: Request, call_next) -> Response:
        # 1. Host Header Validation
        host = request.headers.get("host")
        if host is not None and _authority_host(host) not in self.allowed_hosts:
            return JSONResponse(
                status_code=403,
                content={"error": f"Forbidden: Untrusted Host header '{host}'"},
            )

        # 2. Origin/Referer Protection on Mutating Requests
        if request.method in ("POST", "PUT", "DELETE", "PATCH"):
            origin = request.headers.get("origin")
            if origin is not None and _origin_host(origin) not in self.allowed_hosts:
                return JSONResponse(
                    status_code=403,
                    content={"error": f"Forbidden: Cross-origin mutating request from '{origin}' blocked"},
                )

        response = await call_next(request)

        # 3. Add standard secure local headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        return response


_NON_SECRET_KEY_TOKENS = (
    "max_new_tokens",
    "max_tokens",
    "total_tokens",
    "valid_tokens",
    "tokens_per_sec",
    "num_tokens",
    "cache_key",
    "key_value_heads",
    "tokenizer",
    "token_count",
)
_SECRET_STRING_RE = re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")


def sanitize_sensitive_data(obj: any) -> any:
    """
    Recursively strips or masks sensitive environment secrets like HF_TOKEN
    without clobbering benign telemetry keys (e.g., tokens_per_sec, max_new_tokens).
    """
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            kl = k.lower()
            is_benign = any(b in kl for b in _NON_SECRET_KEY_TOKENS)
            is_secret = (
                not is_benign
                and any(secret in kl for secret in ("token", "secret", "password", "api_key", "auth", "key"))
            )
            if is_secret:
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = sanitize_sensitive_data(v)
        return cleaned
    elif isinstance(obj, list):
        return [sanitize_sensitive_data(x) for x in obj]
    elif isinstance(obj, str):
        return _SECRET_STRING_RE.sub("[REDACTED]", obj)
    return obj


def validate_safe_path(path: str, base_dir: Optional[str] = None) -> str:
    """
    Validates that a path does not perform unsafe directory traversal.
    Returns normalized absolute path.
    """
    normalized = Path(path).expanduser().resolve()
    if base_dir and not normalized.is_relative_to(Path(base_dir).expanduser().resolve()):
        raise ValueError(f"Path '{path}' escapes authorized base directory '{base_dir}'")
    return str(normalized)
