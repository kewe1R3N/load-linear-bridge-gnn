"""Shared sealing guard for the EAAI v1 final test / calibration sets (spec v1.1, sec. 4.3).

Any evaluation / prediction script MUST call one of these before reading anything under
eaai_v1/data/sealed/ :

    from eaai_seal_L import require_freeze, guard_path, SealedAccessError
    require_freeze()                 # raises SealedAccessError unless eaai_v1/protocol/FREEZE.json exists
    p = guard_path(some_path)        # raises if some_path is inside the sealed dir and FREEZE.json is absent;
                                     # returns the path unchanged otherwise

Only the dataset builder (code/eaai_build_final_L.py) may write/read the sealed directory without
FREEZE.json; it does so via `builder_access()` which is deliberately named so it is greppable.

The project root defaults to the parent of code/, can be overridden with env EAAI_ROOT or an explicit
`root=` argument (tests use a temp root).
"""
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SealedAccessError(PermissionError):
    pass


def _root(root=None):
    if root is not None:
        return Path(root).resolve()
    if os.environ.get('EAAI_ROOT'):
        return Path(os.environ['EAAI_ROOT']).resolve()
    return PROJECT_ROOT


def sealed_dir(root=None):
    return _root(root) / 'eaai_v1' / 'data' / 'sealed'


def freeze_path(root=None):
    return _root(root) / 'eaai_v1' / 'protocol' / 'FREEZE.json'


def is_frozen(root=None):
    return freeze_path(root).is_file()


def require_freeze(root=None, what='the sealed final datasets'):
    """Raise SealedAccessError unless eaai_v1/protocol/FREEZE.json exists. Returns the parsed FREEZE.json."""
    fp = freeze_path(root)
    if not fp.is_file():
        raise SealedAccessError(
            f'Refusing to read {what}: {fp} does not exist. The final test/calibration data in '
            f'{sealed_dir(root)} may only be read after the author creates FREEZE.json (spec v1.1 sec. 4.3, 6).')
    with open(fp) as f:
        return json.load(f)


def is_sealed_path(path, root=None):
    p = Path(path).resolve()
    s = sealed_dir(root).resolve()
    return p == s or s in p.parents


def guard_path(path, root=None):
    """Return `path` unchanged; raise SealedAccessError if it lies under the sealed dir and FREEZE.json is absent."""
    if is_sealed_path(path, root):
        require_freeze(root, what=str(path))
    return path


def builder_access(root=None):
    """For code/eaai_build_final_L.py only: returns the sealed dir (created if needed) without a FREEZE check."""
    d = sealed_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / 'eaai_v1' / 'protocol').mkdir(parents=True)
        sp = Path(td) / 'eaai_v1' / 'data' / 'sealed' / 'x.pkl'
        other = Path(td) / 'eaai_v1' / 'data' / 'smoke' / 'x.pkl'
        assert guard_path(other, root=td) == other
        try:
            guard_path(sp, root=td)
            raise AssertionError('guard did not refuse')
        except SealedAccessError:
            pass
        (Path(td) / 'eaai_v1' / 'protocol' / 'FREEZE.json').write_text('{"ok": 1}')
        assert guard_path(sp, root=td) == sp
        assert require_freeze(root=td) == {'ok': 1}
    print('eaai_seal_L selftest OK; real FREEZE.json present:', is_frozen())


if __name__ == '__main__':
    _selftest()
