"""Fail unless a release tag equals ``v`` + the package version, and every place that states the version agrees.

Usage: ``python tools/check_release.py v3.2.0`` (in CI: the release tag). Without a tag it only checks that
pyproject.toml, ``quantum_mind.__version__`` and CITATION.cff agree.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def versions(root: Path = ROOT) -> dict[str, str]:
    """The version stated by each source."""
    text = (root / 'pyproject.toml').read_text()
    project = text.split('[project]', 1)[1].split('\n[', 1)[0] if '[project]' in text else ''     # no tomllib on 3.10
    m = re.search(r'^version\s*=\s*["\']([^"\']+)["\']', project, re.M)
    out = {'pyproject.toml': m.group(1) if m else ''}
    m = re.search(r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", (root / 'src' / 'quantum_mind' / '__init__.py').read_text(), re.M)
    out['quantum_mind.__version__'] = m.group(1) if m else ''
    m = re.search(r'^version:\s*"?([^"\s]+)"?', (root / 'CITATION.cff').read_text(), re.M)
    out['CITATION.cff'] = m.group(1) if m else ''
    return out


def check(tag: str | None = None, root: Path = ROOT) -> list[str]:
    """Problems found (empty if the release is consistent)."""
    v = versions(root)
    problems = ['%s says %r but pyproject.toml says %r' % (k, x, v['pyproject.toml']) for k, x in v.items() if x != v['pyproject.toml']]
    if tag is not None and tag != 'v' + v['pyproject.toml']:
        problems.append('tag %r does not match v%s from pyproject.toml' % (tag, v['pyproject.toml']))
    return problems


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    problems = check(args[0] if args else None)
    for p in problems:
        print('release check:', p)
    if not problems:
        print('release check: OK', versions()['pyproject.toml'])
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
