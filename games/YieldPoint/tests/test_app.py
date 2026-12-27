"""Drive real Pygame events and render the main transitions without a window."""
import os
import unittest
from unittest.mock import patch

import pygame as pg

from yieldpoint.app import App
from yieldpoint.arena import Hostile
from yieldpoint.art import SIZE
from yieldpoint.builder import BUTTONS, point
from yieldpoint.design import CORE, MANTA


class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, SDL_VIDEODRIVER='dummy', SDL_AUDIODRIVER='dummy'):
            pg.display.init()
            pg.font.init()
            cls.app = App()
        cls.addClassCleanup(pg.quit)
        cls.addClassCleanup(cls.app.audio.close)

    def mouse(self, pos, down=True):
        rect = self.app.viewport()
        screen = (rect.left + round(pos[0]*rect.w/SIZE[0]),
                  rect.top + round(pos[1]*rect.h/SIZE[1]))
        kind = pg.MOUSEBUTTONDOWN if down else pg.MOUSEBUTTONUP
        self.app.handle(pg.event.Event(kind, pos=screen, button=1))

    def key(self, k):
        self.app.handle(pg.event.Event(pg.KEYDOWN, key=k))

    def test_practice_keeps_the_yard_music_and_sky(self):
        app = self.app
        audio = app.audio
        app.advance(.016, pg.key.get_pressed())
        yard = audio.score
        self.assertTrue(yard.yard)
        self.assertTrue(audio.music.get_busy())
        self.key(pg.K_t)
        self.assertIs(app.fx.bg, app.background)
        self.key(pg.K_r)
        self.assertIs(app.fx.bg, app.background)
        self.key(pg.K_ESCAPE)
        self.assertIs(audio.score, yard)
        self.key(pg.K_RETURN)
        self.assertIsNot(app.fx.bg, app.background)
        self.assertFalse(audio.score.yard)
        sky, score = app.sky, audio.score
        app.launch(False)
        self.assertNotEqual(app.sky, sky)
        self.assertIsNot(audio.score, score)
        app.return_home()
        self.assertTrue(audio.score.yard)

    def test_independent_audio_controls_in_yard_flight_and_pause(self):
        app = self.app
        audio = app.audio
        self.mouse(BUTTONS['music'].center)
        self.assertFalse(audio.music_enabled)
        self.assertTrue(audio.enabled)
        self.key(pg.K_t)
        self.key(pg.K_m)
        self.key(pg.K_k)
        app.advance(.05, pg.key.get_pressed())
        self.assertTrue(audio.music_enabled)
        self.assertFalse(audio.enabled)
        self.assertGreater(audio.music.get_volume(), 0)
        self.key(pg.K_p)
        self.mouse(BUTTONS['sound'].center)
        self.assertTrue(audio.enabled)
        self.mouse(BUTTONS['music'].center)
        self.assertEqual(audio.music.get_volume(), 0.)
        self.key(pg.K_k)
        self.key(pg.K_b)

    def test_seventh_core_beam_reports_the_limit_and_preserves_undo(self):
        yard = self.app.builder
        self.mouse(BUTTONS['Manta'].center)
        self.mouse(point(CORE))
        self.mouse(point((3, 0)), down=False)
        self.assertIn('6 beams', yard.notice)
        self.assertEqual(yard.design, MANTA)
        self.assertEqual(len(yard.drafts['Manta']), 1)

    def test_yard_to_game_and_back(self):
        app = self.app
        self.key(pg.K_h)
        app.render()
        self.key(pg.K_ESCAPE)
        self.mouse(BUTTONS['Custom'].center)
        self.key(pg.K_x)
        self.mouse(point((0, 0)))
        self.mouse(point((3, 1)), down=False)
        self.assertEqual(len(app.builder.design.bars), 2)
        app.render()
        self.key(pg.K_z)
        self.key(pg.K_RETURN)
        self.assertEqual(app.mode, 'yard')
        self.mouse(BUTTONS['Manta'].center)
        saved = app.builder.design.copy()
        self.key(pg.K_t)
        self.key(pg.K_n)
        self.assertEqual(len(app.game.incoming), 1)
        self.key(pg.K_r)
        self.assertFalse(app.game.incoming)
        self.key(pg.K_ESCAPE)
        self.mouse(BUTTONS['launch'].center)
        self.key(pg.K_SPACE)
        app.advance(.02, pg.key.get_pressed())
        self.assertEqual(len(app.fx.beams), 2)
        app.render()
        self.key(pg.K_ESCAPE)
        self.assertEqual(app.mode, 'pause')
        app.render()
        self.key(pg.K_ESCAPE)
        app.game.enemies.append(Hostile.rock(app.game.ship.position, pg.Vector2(), app.game.rng))
        for _ in range(65):
            app.advance(1/60, pg.key.get_pressed())
        self.assertEqual(app.mode, 'over')
        app.render()
        self.key(pg.K_r)
        self.assertFalse(app.game.dead)
        self.key(pg.K_ESCAPE)
        self.key(pg.K_b)
        self.assertEqual(app.mode, 'yard')
        self.assertEqual(app.builder.design, saved)
