"""How hydroid's terminal screen looks: the same conventions as astro's, crane's and tether's, mirrored here so
hydroid needs none of them. Selected rows are a marker plus bold, never a reversed line; descriptions are dim; one
accent colour (the terminal's cyan); without colours (NO_COLOR, a plain terminal) the marker and bold carry the
meaning; ASCII glyphs when the terminal is not UTF-8."""

import curses
import os

MARK, MARK_ASCII = '›', '>'
BAR = {True: ('█', '░'), False: ('#', '.')}


def mark(selected, utf=True):
    return f'{MARK if utf else MARK_ASCII} ' if selected else '  '


def utf8():
    lang = next((os.environ[v] for v in ('LC_ALL', 'LC_CTYPE', 'LANG') if os.environ.get(v)), '')
    return 'utf' in lang.lower().replace('-', '') and os.environ.get('TERM') != 'linux'


def accent():
    if not curses.has_colors():
        return 0
    try:
        curses.start_color()
        curses.use_default_colors()
        if 'NO_COLOR' in os.environ:
            return 0
        curses.init_pair(1, curses.COLOR_CYAN, -1)
    except curses.error:
        return 0
    return curses.color_pair(1)


def bar(frac, width, utf=True):
    full, empty = BAR[utf]
    n = int(round(max(0.0, min(1.0, frac)) * width))
    return full * n + empty * (width - n)


def put(screen, y, x, text, attr=0):
    try:
        screen.addstr(y, x, text, attr)
    except curses.error:
        pass
