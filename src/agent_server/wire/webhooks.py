"""Run webhooks: the URL policy (an SSRF guard) and the call, as in langgraph-api 0.16.

``langgraph.json`` ``webhooks``:

- ``url``: ``allowed_domains`` (exact, or ``*.example.com``), ``allowed_ports``, ``max_url_length``
  (4096), ``require_https`` (false), ``disable_loopback`` (true: no localhost or relative URLs),
  ``disable_private_ips`` (false: internal targets are fine when self-hosting).
- ``headers``: sent with every call. ``allowed_fields``: trims the payload to these keys.

Always blocked: link-local, reserved and documentation ranges, cloud metadata endpoints and
Kubernetes-internal names. The URL is checked when the run is created and again, with its
host resolved, right before the call.
"""

import asyncio
import ipaddress
import logging
import socket
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlparse

import httpx

logger = logging.getLogger("agent_server.webhooks")

_ALWAYS_BLOCKED = tuple(
    ipaddress.ip_network(n)
    for n in (
        "169.254.0.0/16", "0.0.0.0/8", "192.0.0.0/24", "192.0.2.0/24", "198.18.0.0/15", "198.51.100.0/24",
        "203.0.113.0/24", "224.0.0.0/4", "240.0.0.0/4", "255.255.255.255/32",
        "fe80::/10", "ff00::/8", "::ffff:0:0/96", "::0.0.0.0/96", "64:ff9b::/96", "64:ff9b:1::/48",
    )
)
_LOOPBACK = tuple(ipaddress.ip_network(n) for n in ("127.0.0.0/8", "::1/128"))
_PRIVATE = tuple(ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "fc00::/7"))
_METADATA_IPS = frozenset({"169.254.169.254", "169.254.170.2", "100.100.100.200", "fd00:ec2::254"})
_METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata.amazonaws.com", "metadata", "instance-data"})
_LOCALHOST_NAMES = frozenset({"localhost", "localhost.localdomain", "host.docker.internal"})
_K8S_SUFFIX = ".svc.cluster.local"

TIMEOUT_SECONDS = 30


class WebhookBlocked(ValueError):
    pass


def _check_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address, policy: Mapping[str, Any]) -> None:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        _check_ip(ip.ipv4_mapped, policy)
    if str(ip) in _METADATA_IPS:
        raise WebhookBlocked("cloud metadata endpoint")
    if any(ip in net for net in _ALWAYS_BLOCKED if net.version == ip.version):
        raise WebhookBlocked("blocked IP range")
    if policy.get("disable_loopback", True) and any(ip in net for net in _LOOPBACK if net.version == ip.version):
        raise WebhookBlocked("loopback address")
    if policy.get("disable_private_ips", False) and any(ip in net for net in _PRIVATE if net.version == ip.version):
        raise WebhookBlocked("private IP range")


def _allowed_by_domain(host: str, domains: list[str]) -> bool:
    for pattern in domains:
        pattern = pattern.strip().lower()
        if host == pattern or (pattern.startswith("*.") and host.endswith(pattern[1:])):
            return True
    return False


async def validate_webhook_url(url: str, policy: Mapping[str, Any] | None) -> None:
    """Raise ``WebhookBlocked`` unless the URL passes ``policy`` (``webhooks.url``) and the SSRF checks."""
    policy = policy or {}
    if len(url) > int(policy.get("max_url_length", 4096)):
        raise WebhookBlocked("webhook URL too long")
    if url.startswith("/"):
        if policy.get("disable_loopback", True):
            raise WebhookBlocked("relative (loopback) webhook URLs are disabled")
        return
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise WebhookBlocked("webhook must be an http(s) URL")
    if policy.get("require_https") and scheme != "https":
        raise WebhookBlocked("webhook must use https")
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError:
        raise WebhookBlocked("invalid webhook port") from None
    if policy.get("allowed_ports") and port not in policy["allowed_ports"]:
        raise WebhookBlocked(f"webhook port {port} not allowed")
    host = (parsed.hostname or "").lower()
    if not host:
        raise WebhookBlocked("invalid webhook hostname")
    domains = list(policy.get("allowed_domains") or [])
    if domains and not _allowed_by_domain(host, domains):
        raise WebhookBlocked("webhook domain not allowed")
    if host in _METADATA_HOSTS:
        raise WebhookBlocked("cloud metadata endpoint")
    if host.endswith(_K8S_SUFFIX):
        raise WebhookBlocked("Kubernetes internal DNS")
    if policy.get("disable_loopback", True) and host in _LOCALHOST_NAMES:
        raise WebhookBlocked("localhost address")
    if domains:  # the operator allowlisted this host: trust where it points
        return
    try:
        _check_ip(ipaddress.ip_address(host), policy)
        return
    except ValueError as exc:
        if isinstance(exc, WebhookBlocked):
            raise
    try:  # a name: check every address it resolves to
        infos = await asyncio.to_thread(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
    except OSError:
        raise WebhookBlocked(f"cannot resolve webhook host {host!r}") from None
    for info in infos:
        _check_ip(ipaddress.ip_address(info[4][0].split("%")[0]), policy)


def _absolute(url: str) -> str:
    """Relative webhook URLs (allowed only with disable_loopback: false) go to this server."""
    if not url.startswith("/"):
        return url
    import os

    base = os.getenv("LANGGRAPH_API_URL") or f"http://127.0.0.1:{os.getenv('PORT', '8000')}"
    return base.rstrip("/") + url


async def call_webhook(url: str, payload: dict, config: Mapping[str, Any] | None) -> None:
    """POST the run's outcome to its webhook. Failures are logged, never raised."""
    config = config or {}
    if fields := config.get("allowed_fields"):
        payload = {k: v for k, v in payload.items() if k in fields}
    try:
        await validate_webhook_url(url, config.get("url"))
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS, follow_redirects=False) as client:
            response = await client.post(_absolute(url), json=payload, headers=dict(config.get("headers") or {}))
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001 - a broken webhook must not affect the run
        logger.warning("Webhook %s for run %s failed: %s", url, payload.get("run_id"), exc)
