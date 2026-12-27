"""Yield Point, a small game of structural survival."""


def main() -> None:
    import os
    os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
    import pygame as pg
    from .app import App

    pg.display.init()
    pg.font.init()
    try:
        App().run()
    finally:
        pg.quit()
