"""Webhook URL policy (SSRF guard), as in langgraph-api's webhooks.url settings."""

import pytest

from agent_server.wire.webhooks import WebhookBlocked, validate_webhook_url


@pytest.mark.parametrize(
    ("url", "policy"),
    [
        ("http://169.254.169.254/latest/meta-data", {}),  # cloud metadata
        ("http://metadata.google.internal/x", {}),
        ("http://api.default.svc.cluster.local/x", {}),  # Kubernetes internal DNS
        ("http://localhost:8000/x", {}),  # loopback is off by default
        ("http://127.0.0.1:9/x", {}),
        ("/runs", {}),  # relative URLs are loopback too
        ("http://10.0.0.5/x", {"disable_private_ips": True}),
        ("http://example.com/x", {"require_https": True}),
        ("https://evil.com/x", {"allowed_domains": ["*.example.com", "hooks.acme.io"]}),
        ("https://example.com:8443/x", {"allowed_ports": [443]}),
        ("https://" + "a" * 5000 + ".com", {}),
        ("ftp://example.com/x", {}),
    ],
)
async def test_blocked_webhook_urls(url, policy):
    with pytest.raises(WebhookBlocked):
        await validate_webhook_url(url, policy)


@pytest.mark.parametrize(
    ("url", "policy"),
    [
        ("http://10.0.0.5/x", {}),  # private targets are fine when self-hosting
        ("http://127.0.0.1:9/x", {"disable_loopback": False}),
        ("https://a.b.example.com/x", {"allowed_domains": ["*.example.com"]}),
        ("https://hooks.acme.io/x", {"allowed_domains": ["*.example.com", "hooks.acme.io"], "allowed_ports": [443]}),
    ],
)
async def test_allowed_webhook_urls(url, policy):
    await validate_webhook_url(url, policy)
