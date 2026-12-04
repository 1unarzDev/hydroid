"""The one registry of hydroid's exporters. ``hydroid export NAME CARD`` and its help.yaml entry are generated from it
(through hydroid/commands.py), so adding an exporter is adding a module here.

An exporter is a module with

    NAME, SUMMARY, PARAMS (its CLI params, the card first), EXAMPLES; optional DETAILS, NOTES, NEXT ('... {path}')
    write(card, spec, out_dir, **opts) -> [paths]

``card`` is a loaded hydroid card, ``spec`` the vehicle description it names, ``opts`` the command's own params plus
``card_path`` (the card file) and ``say`` (a print for notes). Every exporter keeps the export gate's decision: a
correction the gate withheld is never written (see export/gate.py).
"""
from __future__ import annotations

from . import astro, crane, ros

EXPORTERS = (astro, ros, crane)


def get(name):
    for m in EXPORTERS:
        if m.NAME == name:
            return m
    raise KeyError(name)


def commands():
    """hydroid/commands.py entries, one per exporter."""
    out = []
    for m in EXPORTERS:
        c = dict(name=f'export {m.NAME}', handler='hydroid.cli:cmd_export', level='core', words=['export', m.NAME],
                 summary=m.SUMMARY)
        for k in ('notes', 'details'):
            if getattr(m, k.upper(), None):
                c[k] = getattr(m, k.upper())
        c['params'] = list(m.PARAMS)
        c['examples'] = list(m.EXAMPLES)
        out.append(c)
    return out
