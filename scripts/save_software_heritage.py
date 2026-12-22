#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Request a Software Heritage visit or list save requests for a Git origin."""

import argparse
import json
from contextlib import suppress
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

DEFAULT_ORIGIN = "https://github.com/tpn/perfecthash"
SAVE_API = "https://archive.softwareheritage.org/api/1/origin/save/git/url"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", default=DEFAULT_ORIGIN, help="Public HTTPS Git URL")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--save", action="store_true", help="Request a new visit")
    action.add_argument("--status", action="store_true", help="List save requests")
    args = parser.parse_args()

    origin = args.origin.rstrip("/")
    try:
        parts = urlsplit(origin)
    except ValueError:
        parser.error("Invalid Git URL")
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or "?" in origin
        or "#" in origin
        or not origin.isascii()
        or any(char.isspace() for char in origin)
    ):
        parser.error("Use a public HTTPS URL without credentials, query or fragment")

    request = Request(
        f"{SAVE_API}/{origin}/",
        headers={
            "Accept": "application/json",
            "User-Agent": f"PerfectHash-archiver/1.0 (+{DEFAULT_ORIGIN})",
        },
        method="POST" if args.save else "GET",
    )
    try:
        with urlopen(request, timeout=30) as response:
            result = json.load(response)
    except HTTPError as error:
        details = {"error": str(error), "http_status": error.code}
        if retry_after := error.headers.get("Retry-After"):
            details["retry_after"] = retry_after
        with suppress(ValueError, OSError, HTTPException):
            details["response"] = json.load(error)
        print(json.dumps(details))
        return 1
    except (OSError, HTTPException, ValueError) as error:
        print(json.dumps({"error": f"Software Heritage request failed: {error}"}))
        return 1

    print(json.dumps(result, indent=2))
    if args.save:
        return int(
            not isinstance(result, dict)
            or result.get("save_request_status") not in ("accepted", "pending")
            or result.get("save_task_status") == "failed"
        )
    return int(not isinstance(result, list))


if __name__ == "__main__":
    raise SystemExit(main())
