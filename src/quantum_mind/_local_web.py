"""Request checks shared by the pages served on this computer (the study console and the chat page).

Listening on 127.0.0.1 is not enough: a web site open in the same browser can still send requests to a local port. A page from
another site is recognised by its ``Origin``, a rebound DNS name by its ``Host``, and requiring ``application/json`` stops plain
HTML forms.
"""
from __future__ import annotations

from urllib.parse import urlsplit

LOCAL_NAMES = {'localhost', '127.0.0.1', '::1'}


def _local(netloc):
    try:
        return urlsplit('//' + netloc).hostname in LOCAL_NAMES
    except ValueError:
        return False


def refusal(headers, post=False):
    """Why a request must be refused (a short text), or None if it comes from a page on this computer."""
    host = headers.get('Host', '')
    if not _local(host):
        return 'this page only answers requests addressed to localhost'
    origin = headers.get('Origin')
    if origin is not None and origin != 'http://' + host:
        return 'request from another site refused'
    if post and headers.get('Content-Type', '').split(';')[0].strip().lower() != 'application/json':
        return 'the request body must be application/json'
    return None
