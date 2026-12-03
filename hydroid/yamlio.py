"""Strict YAML: duplicate keys, anchors/aliases and merge keys are refused, and every mapping remembers the line it
started on so errors can name file:line. Unknown keys are checked by ``check_keys``."""
from __future__ import annotations

from pathlib import Path

import yaml


class ConfigError(ValueError):
    pass


class Map(dict):
    line = 0
    path = ''


class _Loader(yaml.SafeLoader):
    pass


def _construct_map(loader, node):
    out = Map()
    out.line = node.start_mark.line + 1
    out.path = getattr(loader, '_path', '')
    for knode, vnode in node.value:
        if knode.tag == 'tag:yaml.org,2002:merge':
            raise ConfigError(f'{out.path}:{knode.start_mark.line + 1}: merge keys (<<) are not allowed')
        key = loader.construct_object(knode, deep=True)
        if key in out:
            raise ConfigError(f'{out.path}:{knode.start_mark.line + 1}: duplicate key {key!r}')
        out[key] = loader.construct_object(vnode, deep=True)
    return out


def _no_alias(loader, node):
    raise ConfigError(f'{getattr(loader, "_path", "")}:{node.start_mark.line + 1}: anchors and aliases are not allowed')


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_map)


def _compose_node(self, parent, index):
    if self.check_event(yaml.events.AliasEvent):
        ev = self.peek_event()
        raise ConfigError(f'{getattr(self, "_path", "")}:{ev.start_mark.line + 1}: anchors and aliases are not allowed')
    ev = self.peek_event()
    if getattr(ev, 'anchor', None):
        raise ConfigError(f'{getattr(self, "_path", "")}:{ev.start_mark.line + 1}: anchors and aliases are not allowed')
    return yaml.composer.Composer.compose_node(self, parent, index)


_Loader.compose_node = _compose_node


def loads(text, path=''):
    loader = _Loader(text)
    loader._path = str(path)
    try:
        return loader.get_single_data()
    except yaml.YAMLError as e:
        mark = getattr(e, 'problem_mark', None)
        where = f'{path}:{mark.line + 1}' if mark else str(path)
        raise ConfigError(f'{where}: {getattr(e, "problem", None) or e}') from None
    finally:
        loader.dispose()


def load(path):
    return loads(Path(path).read_text(), path)


def where(m):
    return f'{getattr(m, "path", "")}:{getattr(m, "line", 0)}'


def check_keys(m, allowed, what):
    if not isinstance(m, dict):
        raise ConfigError(f'{where(m)}: {what} must be a mapping')
    extra = [k for k in m if k not in allowed]
    if extra:
        raise ConfigError(f'{where(m)}: unknown key {extra[0]!r} in {what}; allowed: {", ".join(allowed)}')


def dump(data):
    return yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=120)
