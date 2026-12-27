"""The documentation keeps up with the package: every public model has an atlas diagram, every atlas
API path exists, and every tutorial is listed and has its claims checked."""
import importlib
import inspect
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'docs' / '_ext'))
import atlas  # noqa: E402

MODEL_MODULES = (['quantum_mind.families.%s' % f for f in ('order_effects', 'qlbn', 'dynamics', 'perception')]
                 + ['quantum_mind.applications.%s' % a for a in ('robotics', 'intent', 'calibration', 'orchestration',
                                                                 'questioning', 'personalisation', 'handover', 'fusion', 'allocation',
                                                                 'ccqdf', 'perception_dexterity', 'hierarchical')]
                 + ['quantum_mind.belief', 'quantum_mind.computing', 'quantum_mind.sensing', 'quantum_mind.envs',
                    'quantum_mind.quantum', 'quantum_mind.problems'])

#: Public classes that are results, settings or helpers rather than models.
NOT_MODELS = {'Module', 'RoutingTask', 'X', 'W', 'XX', 'BeliefTrace', 'DeadReckoningData', 'SolverResult', 'BayesNet',
              'ProjectiveQuestionModel',
              'DecisionResult', 'HandoverProfile', 'Prediction'}


def test_every_public_model_has_an_atlas_entry():
    text = json.dumps(atlas.PAGES)
    missing = []
    for m in MODEL_MODULES:
        mod = importlib.import_module(m)
        for name in getattr(mod, '__all__', []):
            if inspect.isclass(getattr(mod, name, None)) and name not in NOT_MODELS and not re.search(r'\b%s\b' % name, text):
                missing.append('%s.%s' % (m, name))
    assert not missing, 'add these models to docs/_ext/atlas.py: %s' % missing


def test_atlas_api_paths_exist_and_pages_have_mathematics():
    for key, (_, _, models) in atlas.PAGES.items():
        assert (ROOT / 'docs' / 'math' / (atlas.MATH[key] + '.md')).exists()
        for m in models:
            for path in m['api']:
                mod, _, name = path.rpartition('.')
                assert hasattr(importlib.import_module(mod), name), path
            if m['tutorial']:
                assert (ROOT / 'tutorials' / (m['tutorial'] + '.md')).exists(), m['tutorial']


def test_every_tutorial_is_listed_and_checks_its_claims():
    index = (ROOT / 'docs' / 'tutorials' / 'index.md').read_text()
    for src in sorted((ROOT / 'tutorials').glob('[0-9][0-9]_*.md')):
        assert src.stem in index, '%s is not in docs/tutorials/index.md' % src.stem
        body = src.read_text()
        if re.search(r'\*\*(Result|Summary)\.\*\*', body):
            assert 'assert ' in body, '%s states a result but has no assertion checking it' % src.name


def test_family_and_example_counts_in_the_docs():
    families = [p for p in (ROOT / 'src' / 'quantum_mind' / 'families').iterdir()
                if p.is_dir() and (p / 'models.py').exists()]
    words = {3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six'}
    home = (ROOT / 'docs' / 'index.md').read_text()
    assert '%s families' % words[len(families)] in home
    n_examples = len(list((ROOT / 'examples').glob('[0-9][0-9]_*.py')))
    assert '%d runnable scripts' % n_examples in home


def test_foundations_examples_run():
    """Every code example on the Foundations pages runs (and its asserts hold)."""
    import contextlib
    import io
    for page in sorted((ROOT / 'docs' / 'learn').glob('*.md')):
        ns = {}
        for block in re.findall(r"```python\n(.*?)```", page.read_text(), re.S):
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(block, str(page), 'exec'), ns)


def test_every_atlas_entry_has_an_origin_label():
    titles = [m['title'] for _, _, models in atlas.PAGES.values() for m in models]
    assert sorted(titles) == sorted(atlas.ORIGIN), 'ORIGIN in docs/_ext/atlas.py must list every atlas entry once'
    for title in titles:
        kind, adds = atlas.ORIGIN[title]
        assert kind in atlas.LABELS
        assert (kind == 'extended') == bool(adds), title      # only extended entries list additions


def test_every_atlas_entry_has_a_category():
    titles = [m['title'] for _, _, models in atlas.PAGES.values() for m in models]
    assert sorted(titles) == sorted(atlas.CATEGORY), 'CATEGORY in docs/_ext/atlas.py must list every atlas entry once'
    assert set(atlas.CATEGORY.values()) <= set(atlas.CATEGORIES)
    pages = {key: [m['title'] for m in models] for key, (_, _, models) in atlas.PAGES.items()}
    assert all(atlas.CATEGORY[t] == 'quantum-like' for t in pages['belief'][:2])      # COBRA and its online mode


def test_reference_collection_resolves_every_short_citation():
    import check_refs
    refs, unresolved = check_refs.collect()
    assert not unresolved, 'short citations without a full reference: %s' % unresolved
    assert all(e['key'] for e in refs)
    assert len({e['key'] for e in refs}) == len(refs)                  # duplicates merged
    cited = {s for e in refs for s in e['sources'] if s.startswith('atlas: ')}
    with_ref = {'atlas: ' + m['title'] for _, _, models in atlas.PAGES.values() for m in models if m['ref']}
    assert cited == with_ref                                            # every atlas reference is covered


def test_readme_api_table_names_exist():
    """Every name in the README's API table can be imported, and docs/API.md lists the embodied package."""
    text = (ROOT / 'README.md').read_text()
    section = text[text.index('## API reference'):text.index('<a id="quick-start">')]
    for line in section.splitlines():
        if not line.startswith('| `quantum_mind.'):
            continue
        cells = [c.strip() for c in line.strip('|').split('|')]
        mods = re.findall(r'`(quantum_mind\.\w+)`', cells[0])
        if len(mods) != 1:
            continue
        mod = importlib.import_module(mods[0])
        for name in re.findall(r'`([\w.]+)`', cells[2]):
            obj = mod
            for part in name.split('.'):
                obj = getattr(obj, part, None) or importlib.import_module('%s.%s' % (obj.__name__, part))
            assert obj is not None, '%s.%s' % (mods[0], name)
    api = (ROOT / 'docs' / 'API.md').read_text()
    for needle in ('## `quantum_mind.embodied`', 'MotorAgent', 'Supervisor', 'ControlRuntime', 'TinyVLA'):
        assert needle in api
