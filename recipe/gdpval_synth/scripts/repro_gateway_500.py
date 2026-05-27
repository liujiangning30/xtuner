"""Minimal repro script for gateway POST /envs failures (429 / 500).

Sends raw POST /envs requests directly via httpx — bypasses
``GatewayProvider`` so the gateway response body is preserved (the production
client calls ``raise_for_status`` and discards the body).

Usage
-----
Single create, default image:

    python -m recipe.gdpval_synth.scripts.repro_gateway_500

Burst (5 sequential creates, image=ubuntu2404-v2, key from env):

    python -m recipe.gdpval_synth.scripts.repro_gateway_500 \
        --image ubuntu2404-v2 \
        --repeat 5

Concurrent burst (10 in flight at once — easiest way to provoke 429):

    python -m recipe.gdpval_synth.scripts.repro_gateway_500 \
        --image ubuntu2404-v2 \
        --repeat 20 --concurrency 10

List currently-alive envs under your key (no creates):

    python -m recipe.gdpval_synth.scripts.repro_gateway_500 --list-only

Delete one env_id:

    python -m recipe.gdpval_synth.scripts.repro_gateway_500 --delete <env_id>

Notes
-----
* Reads ``SANDBOX_PROVIDER_KEY`` from environment unless ``--key`` is given.
* Always prints HTTP status + response body for every request.
* Created envs are NOT auto-deleted — leave them for inspection / cleanup.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from typing import Any

import httpx


DEFAULT_GATEWAY = "http://env-gateway.ailab.ailab.ai"
DEFAULT_IMAGE = "ubuntu2404-v2"
DEFAULT_TTL = 1800


def _print_response(label: str, resp: httpx.Response, elapsed_ms: float) -> None:
    """Pretty-print full response: status, headers, body."""
    print(f"\n=== {label}  ({elapsed_ms:.0f} ms) ===")
    print(f"HTTP {resp.status_code} {resp.reason_phrase}")
    print(f"URL : {resp.request.method} {resp.request.url}")
    for h in ("content-type", "x-request-id", "x-ratelimit-remaining",
              "x-ratelimit-reset", "retry-after"):
        v = resp.headers.get(h)
        if v is not None:
            print(f"{h:>24}: {v}")
    body = resp.text
    print("--- begin body ---")
    if not body:
        print("<empty>")
    else:
        try:
            parsed = resp.json()
            print(json.dumps(parsed, indent=2, ensure_ascii=False))
        except Exception:
            print(body[:4000] + ("\n...[truncated]" if len(body) > 4000 else ""))
    print("--- end body ---")


async def _create_one(
    client: httpx.AsyncClient,
    *,
    gateway: str,
    image: str,
    ttl: int,
    key: str | None,
    extra: dict[str, Any] | None,
    label: str,
) -> tuple[int, str | None]:
    """POST /envs once, print full response. Returns (status_code, env_id)."""
    payload: dict[str, Any] = {"image_tag": image, "ttl_seconds": ttl}
    if key:
        payload["key"] = key
    if extra:
        payload.update(extra)

    t0 = time.perf_counter()
    try:
        resp = await client.post(f"{gateway}/envs", json=payload, timeout=60.0)
    except httpx.HTTPError as exc:
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"\n=== {label}  ({elapsed:.0f} ms) ===")
        print(f"!!! transport error: {type(exc).__name__}: {exc}")
        return -1, None

    elapsed = (time.perf_counter() - t0) * 1000
    _print_response(label, resp, elapsed)

    env_id: str | None = None
    if 200 <= resp.status_code < 300:
        try:
            env_id = resp.json().get("env_id") or resp.json().get("id")
        except Exception:
            pass
    return resp.status_code, env_id


async def _list_envs(client: httpx.AsyncClient, gateway: str, key: str | None) -> None:
    """List envs via GET /envs (filtered by key when supported)."""
    url = f"{gateway}/envs"
    params = {"key": key} if key else None
    t0 = time.perf_counter()
    resp = await client.get(url, params=params, timeout=30.0)
    _print_response("LIST /envs", resp, (time.perf_counter() - t0) * 1000)


async def _delete_env(client: httpx.AsyncClient, gateway: str, env_id: str) -> None:
    t0 = time.perf_counter()
    resp = await client.delete(f"{gateway}/envs/{env_id}", timeout=30.0)
    _print_response(f"DELETE /envs/{env_id}", resp, (time.perf_counter() - t0) * 1000)


async def _run_creates(args: argparse.Namespace) -> int:
    """Execute ``--repeat`` creates with ``--concurrency`` parallelism."""
    extra: dict[str, Any] = {}
    if args.workspace_path:
        extra["workspace_path"] = args.workspace_path
    if args.extra_json:
        extra.update(json.loads(args.extra_json))

    sem = asyncio.Semaphore(args.concurrency)
    statuses: list[int] = []

    async with httpx.AsyncClient(http2=False) as client:
        async def _one(idx: int) -> None:
            async with sem:
                code, env_id = await _create_one(
                    client,
                    gateway=args.gateway,
                    image=args.image,
                    ttl=args.ttl,
                    key=args.key,
                    extra=extra or None,
                    label=f"CREATE #{idx + 1}/{args.repeat}",
                )
                statuses.append(code)
                if env_id and args.print_env_ids:
                    print(f"  -> env_id={env_id}")

        await asyncio.gather(*[_one(i) for i in range(args.repeat)])

    # Summary
    print("\n================ summary ================")
    print(f"image      : {args.image}")
    print(f"key        : {args.key or '<unset>'}")
    print(f"requests   : {args.repeat} (concurrency={args.concurrency})")
    by_code: dict[int, int] = {}
    for c in statuses:
        by_code[c] = by_code.get(c, 0) + 1
    for code, n in sorted(by_code.items()):
        tag = "OK " if 200 <= code < 300 else "ERR"
        print(f"  {tag} HTTP {code:>4}: {n}")
    return 0 if all(200 <= c < 300 for c in statuses) else 1


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Repro POST /envs 429/500 from lagent gateway.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--gateway", default=os.environ.get("LAGENT_GATEWAY_URL", DEFAULT_GATEWAY),
                   help=f"Gateway base URL (default: {DEFAULT_GATEWAY})")
    p.add_argument("--image", default=DEFAULT_IMAGE,
                   help=f"image_tag to send (default: {DEFAULT_IMAGE})")
    p.add_argument("--ttl", type=int, default=DEFAULT_TTL,
                   help=f"ttl_seconds (default: {DEFAULT_TTL})")
    p.add_argument("--key", default=os.environ.get("SANDBOX_PROVIDER_KEY"),
                   help="Provider key (default: $SANDBOX_PROVIDER_KEY)")
    p.add_argument("--workspace-path", default=None,
                   help="Optional workspace_path forwarded in body")
    p.add_argument("--extra-json", default=None,
                   help='Optional extra fields as JSON, e.g. \'{"foo":"bar"}\'')
    p.add_argument("--repeat", type=int, default=1, help="Number of creates")
    p.add_argument("--concurrency", type=int, default=1,
                   help="Max in-flight creates")
    p.add_argument("--print-env-ids", action="store_true",
                   help="Print env_id of each successful create")
    p.add_argument("--list-only", action="store_true",
                   help="Only GET /envs (filtered by --key) and exit")
    p.add_argument("--delete", default=None, metavar="ENV_ID",
                   help="Only DELETE /envs/<id> and exit")
    return p


async def _amain(args: argparse.Namespace) -> int:
    if args.list_only and args.delete:
        print("error: --list-only and --delete are mutually exclusive", file=sys.stderr)
        return 2

    print(f"gateway = {args.gateway}")
    print(f"key     = {args.key or '<unset — gateway will reject if required>'}")

    if args.list_only:
        async with httpx.AsyncClient() as client:
            await _list_envs(client, args.gateway, args.key)
        return 0
    if args.delete:
        async with httpx.AsyncClient() as client:
            await _delete_env(client, args.gateway, args.delete)
        return 0
    return await _run_creates(args)


def main() -> None:
    args = _build_parser().parse_args()
    sys.exit(asyncio.run(_amain(args)))


if __name__ == "__main__":
    main()
