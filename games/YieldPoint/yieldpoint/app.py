"""Window, input, and state transitions for Yield Point."""
from random import choice

import pygame as pg
from pygame import Rect, draw

from .arena import Arena
from .art import (BORDER, GOLD, INK, MUTED, PANEL, RED, SIZE, SKIES, TEAL, WHITE,
                  corners, emblem, label, space, text)
from .audio import Audio
from .builder import Builder, MUSIC, SOUND, action_button, audio_buttons
from .design import CORE_STRENGTH, MAX_CORE_BEAMS
from .flight import Flight, PAUSE
from .physics import STEP

DIALOG = Rect(360, 146, 560, 508)
PRIMARY = Rect(407, 473, 466, 62)
SECONDARY = Rect(407, 552, 466, 56)
DISMISS = Rect(440, 626, 400, 56)


def _shade(dst, rect):
    glass = pg.Surface(SIZE, pg.SRCALPHA)
    glass.fill((1, 5, 16, 171))
    dst.blit(glass, (0, 0))
    draw.rect(dst, PANEL, rect)
    draw.rect(dst, BORDER, rect, 1)
    corners(dst, rect, TEAL, 22)


def _guide(dst, mouse):
    _shade(dst, Rect(276, 73, 728, 654))
    emblem(dst, 340, 132)
    text(dst, 'Flight manual', (385, 131), 33, WHITE, 'black')
    rows = [
        ('Drag  /  Right-click', 'Join grid points or remove a beam.'),
        ('1   2   3   /   X   /   Z', 'Beam, laser, erase. Mirror edits with X. Undo with Z.'),
        ('Up  /  Down', 'Thrust or reverse. Release to coast.'),
        ('Left  /  Right', 'Apply torque. Holding a turn can tear the hull apart.'),
        ('Space', 'Hold to fire. Gold brackets mark targets in range.'),
        ('T   /   N   /   R', 'Test flight. Spawn a target with N. Rebuild with R.'),
        ('Esc  /  K  /  M  /  F11', 'Pause or exit test. Toggle music, effects, or fullscreen.'),
    ]
    for i, (key, value) in enumerate(rows):
        y = 199+40*i
        text(dst, key, (322, y), 16, TEAL, 'bold')
        text(dst, value, (507, y), 16, WHITE, 'body')
    draw.line(dst, BORDER, (322, 477), (958, 477))
    text(dst, 'One hit to the core ends your run.', (322, 501), 21, GOLD, 'black')
    text(dst, f'Up to {MAX_CORE_BEAMS} beams can join the core directly. These violet beams take {CORE_STRENGTH}× the load.',
         (322, 529), 17, MUTED, 'body')
    text(dst, 'Connect the rest of the hull to those beams. Larger frames support up to three lasers.',
         (322, 553), 17, MUTED, 'body')
    text(dst, 'Clear the red rocks and your own wreckage. A backup laser is always available.',
         (322, 577), 17, MUTED, 'body')
    text(dst, 'Damage carries over until a full rebuild after every third wave.',
         (322, 601), 17, MUTED, 'body')
    action_button(dst, DISMISS, 'Back to shipyard', 'ESC', DISMISS.collidepoint(mouse))


def _dialog(dst, mouse, game, best, audio):
    _shade(dst, DIALOG)
    draw.rect(dst, INK, (820, 10, 440, 60))
    audio_buttons(dst, mouse, audio)
    dead = game.dead
    if dead:
        label(dst, game.cause.upper(), 640, 207, RED, 'center', 15)
        text(dst, 'Core destroyed', (640, 257), 44, WHITE, 'black', 'center')
        title = 'Fly again'
        stats = [('SCORE', f'{game.score:06d}'), ('WAVE', str(game.wave)),
                 ('KILLS', str(game.kills)), ('BEAMS LOST', str(game.broken)),
                 ('PEAK SPIN', f'{game.peak_spin:.1f} rad/s'), ('BEST', f'{best:06d}')]
        for i, (name, value) in enumerate(stats):
            x, y = 487 + i%3*153, 321 + i//3*72
            label(dst, name, x, y, MUTED, 'center', 12)
            text(dst, value, (x, y+27), 20, TEAL if i == 0 else WHITE, 'bold', 'center')
    else:
        title = 'Resume'
        emblem(dst, 640, 219)
        text(dst, 'Flight paused', (640, 280), 43, WHITE, 'black', 'center')
        for y, msg in [(341, 'Up / Down    Thrust and reverse'),
                       (375, 'Left / Right    Rotate'), (409, 'Space    Fire lasers')]:
            text(dst, msg, (640, y), 19, MUTED, 'body', 'center')
    action_button(dst, PRIMARY, title, 'R' if dead else 'ESC', PRIMARY.collidepoint(mouse), True)
    action_button(dst, SECONDARY, 'Shipyard', 'ESC' if dead else 'B',
                  SECONDARY.collidepoint(mouse))


class App:
    def __init__(self):
        self.running = True
        self.fullscreen = False
        desktop = pg.display.get_desktop_sizes()[0]
        scale = min(1., (desktop[0]-40)/SIZE[0], (desktop[1]-105)/SIZE[1])
        self.windowed = tuple(round(s*max(.5, scale)) for s in SIZE)
        pg.display.set_caption('Yield Point')
        self.display = pg.display.set_mode(self.windowed, pg.RESIZABLE)
        self.canvas = pg.Surface(SIZE)
        icon = pg.Surface((48, 48))
        icon.fill(INK)
        emblem(icon, 24, 24)
        pg.display.set_icon(icon)
        self.audio = Audio()
        self.background = space()
        self.sky = None
        self.builder = Builder(self.background)
        self.mode = 'yard'
        self.game = self.fx = None
        self.time = self.pending = self.death_time = 0.
        self.best = 0
        self.fire_tap = False

    def viewport(self):
        return Rect(0, 0, *SIZE).fit(self.display.get_rect())

    def logical(self, pixel):
        vp = self.viewport()
        return ((pixel[0]-vp.x)*SIZE[0]//max(1, vp.width),
                (pixel[1]-vp.y)*SIZE[1]//max(1, vp.height))

    def launch(self, practice):
        self.mode = 'flight'
        self.game = Arena(self.builder.design, practice)
        self.pending = self.death_time = 0.
        self.fire_tap = False
        if practice:
            self.fx = Flight(self.background)
            self.audio.play('build')
        else:
            self.sky = choice([palette for palette in SKIES if palette != self.sky])
            self.audio.start_music(yard=False)
            self.fx = Flight(space(self.sky))

    def return_home(self):
        if not self.game.practice:
            self.audio.start_music(yard=True)
        self.game = self.fx = None
        self.mode = 'yard'
        self.audio.play('tick')

    def handle(self, event):
        if event.type == pg.QUIT:
            self.running = False
        elif event.type == pg.WINDOWFOCUSLOST:
            self.builder.drag = None
            if self.mode == 'flight' and not self.game.dead:
                self.mode = 'pause'
        elif event.type == pg.KEYDOWN:
            if event.key == pg.K_m:
                self.audio.toggle()
            elif event.key == pg.K_k:
                self.audio.toggle_music()
            elif event.key == pg.K_F11:
                self.fullscreen = not self.fullscreen
                if self.fullscreen:
                    self.windowed = self.display.get_size()
                    self.display = pg.display.set_mode((0, 0), pg.FULLSCREEN)
                else:
                    self.display = pg.display.set_mode(self.windowed, pg.RESIZABLE)
            else:
                self.action(event.key)
        elif event.type == pg.MOUSEBUTTONDOWN:
            self.action(None, self.logical(event.pos), event.button)
        elif event.type == pg.MOUSEBUTTONUP and self.mode == 'yard':
            self.audio.play(self.builder.up(self.logical(event.pos), event.button))

    def action(self, key, pos=None, button=None):
        def click(rect):
            return button == 1 and rect.collidepoint(pos)

        if self.mode == 'yard':
            command = self.builder.key(key) if key is not None else self.builder.down(pos, button)
            if command in ('launch', 'test'):
                self.launch(command == 'test')
            elif command == 'sound':
                self.audio.toggle()
            elif command == 'music':
                self.audio.toggle_music()
            elif command == 'help':
                self.mode = 'help'
                self.audio.play('tick')
            else:
                self.audio.play(command)
        elif self.mode == 'help':
            if key in (pg.K_ESCAPE, pg.K_h, pg.K_RETURN) or click(DISMISS):
                self.mode = 'yard'
        elif self.mode == 'flight':
            if self.game.practice and (key == pg.K_r or key == pg.K_ESCAPE):
                if key == pg.K_r:
                    self.launch(True)
                else:
                    self.return_home()
            elif self.game.dead:
                return
            elif key in (pg.K_ESCAPE, pg.K_p) or click(PAUSE):
                self.mode = 'pause'
                self.fire_tap = False
            elif self.game.practice and key == pg.K_n:
                self.game.spawn(1)
            elif key == pg.K_SPACE:
                self.fire_tap = True
        elif click(SOUND):
            self.audio.toggle()
        elif click(MUSIC):
            self.audio.toggle_music()
        elif self.mode == 'pause':
            if key in (pg.K_ESCAPE, pg.K_p, pg.K_RETURN) or click(PRIMARY):
                self.mode = 'flight'
            elif key == pg.K_b or click(SECONDARY):
                self.return_home()
        elif self.mode == 'over':
            if key in (pg.K_r, pg.K_RETURN) or click(PRIMARY):
                self.launch(self.game.practice)
            elif key in (pg.K_ESCAPE, pg.K_b) or click(SECONDARY):
                self.return_home()

    def advance(self, dt, keys):
        if self.mode != 'pause':
            self.time += dt
        self.builder.ttl -= dt
        self.audio.update(dt, self.game, self.mode == 'pause')
        if self.mode != 'flight':
            return
        g = self.game
        self.fx.update(dt, g)
        if g.dead:
            self.death_time += dt
            if self.death_time >= .90:
                if not g.practice:
                    self.best = max(self.best, g.score)
                self.mode = 'over'
            return
        if self.fx.freeze:
            return
        thrust = int(keys[pg.K_UP] or keys[pg.K_w]) - int(keys[pg.K_DOWN] or keys[pg.K_s])
        turn = int(keys[pg.K_RIGHT] or keys[pg.K_d]) - int(keys[pg.K_LEFT] or keys[pg.K_a])
        self.pending += dt
        while self.pending >= STEP:
            self.pending -= STEP
            g.step(thrust, turn, self.fire_tap or keys[pg.K_SPACE])
            self.fire_tap = False
            if g.events:
                self.fx.events(g.events)
                for sound, power in {e.name: e.power for e in g.events}.items():
                    self.audio.play(sound, power)
                g.events.clear()
            if self.fx.freeze or g.dead:
                self.pending = 0.
                break

    def render(self):
        mouse = self.logical(pg.mouse.get_pos())
        if self.mode in ('yard', 'help'):
            self.builder.render(self.canvas, mouse, self.time, self.audio)
            if self.mode == 'help':
                _guide(self.canvas, mouse)
        else:
            self.fx.render(self.canvas, self.game, mouse, self.time)
            if self.mode in ('pause', 'over'):
                _dialog(self.canvas, mouse, self.game, self.best, self.audio)
        if self.display.get_size() == SIZE:
            self.display.blit(self.canvas, (0, 0))
        else:
            self.display.fill('black')
            vp = self.viewport()
            if vp.width and vp.height:
                pg.transform.smoothscale(self.canvas, vp.size, self.display.subsurface(vp))
        pg.display.flip()

    def run(self):
        clock = pg.time.Clock()
        try:
            while self.running:
                dt = min(.066, clock.tick(60)/1000)
                for event in pg.event.get():
                    self.handle(event)
                self.advance(dt, pg.key.get_pressed())
                self.render()
        finally:
            self.audio.close()
