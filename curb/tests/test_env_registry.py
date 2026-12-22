"""Environment names resolve without the caller remembering to register SMAC.

`register_smac` used to be called by hand at each entry point -- three did,
and the fourth did not, which is a `KeyError: 'smac_MMM2'` at the top of
a forty-minute run. The resolution lives in `_ensure` now; these pin that a
non-SMAC name never triggers a StarCraft II import, and that a SMAC name tries
exactly once.
"""
from __future__ import annotations

import pytest

from curb import config


def test_a_normal_environment_never_touches_smac(monkeypatch):
    called = []
    monkeypatch.setattr(config, 'register_smac', lambda *a, **k: called.append(a))
    cfg = config._ensure('hallway')
    assert cfg is config.ENVS['hallway']
    assert called == [], 'a numpy environment must not import StarCraft II'


def test_a_smac_name_registers_exactly_that_map(monkeypatch):
    calls = []

    def fake(maps=()):
        calls.append(tuple(maps))
        config.ENVS['smac_TESTMAP'] = config.ENVS['hallway']
        return ['smac_TESTMAP']

    monkeypatch.setattr(config, 'register_smac', fake)
    monkeypatch.delitem(config.ENVS, 'smac_TESTMAP', raising=False)
    config._ensure('smac_TESTMAP')
    assert calls == [('TESTMAP',)], calls
    config.ENVS.pop('smac_TESTMAP', None)


def test_an_already_registered_name_is_not_re_registered(monkeypatch):
    called = []
    monkeypatch.setattr(config, 'register_smac', lambda *a, **k: called.append(a))
    config.ENVS['smac_TESTMAP2'] = config.ENVS['hallway']
    try:
        config._ensure('smac_TESTMAP2')
        assert called == []
    finally:
        config.ENVS.pop('smac_TESTMAP2', None)


def test_an_unknown_name_still_raises():
    with pytest.raises(KeyError):
        config._ensure('not_an_environment')
