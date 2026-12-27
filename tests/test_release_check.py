"""The release check: tag must equal v + pyproject version, and all version strings must agree."""
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location('check_release', Path(__file__).parents[1] / 'tools' / 'check_release.py')
cr = importlib.util.module_from_spec(spec)
sys.modules['check_release'] = cr
spec.loader.exec_module(cr)


def test_repository_versions_agree_and_tag_must_match():
    v = cr.versions()['pyproject.toml']
    assert cr.check() == [] and cr.check('v' + v) == []
    assert cr.check(v) and cr.check('v0.0.0')                  # missing "v" or wrong number fails
    assert cr.main(['v' + v]) == 0 and cr.main(['v0.0.1']) == 1


def test_mismatched_files_are_reported(tmp_path):
    (tmp_path / 'src' / 'quantum_mind').mkdir(parents=True)
    (tmp_path / 'pyproject.toml').write_text('[project]\nname = "x"\nversion = "1.2.3"\n')
    (tmp_path / 'src' / 'quantum_mind' / '__init__.py').write_text("__version__ = '1.2.4'\n")
    (tmp_path / 'CITATION.cff').write_text('version: 1.2.3\n')
    problems = cr.check('v1.2.3', root=tmp_path)
    assert len(problems) == 1 and '__version__' in problems[0]
