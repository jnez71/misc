"""The shipyard. Keep one editable draft and undo stack per blueprint."""
from math import tau

import pygame as pg
from pygame import Rect, Vector2 as V, draw

from .art import (BLUE, BORDER, CYAN, FAINT, GOLD, INK, MUTED, PANEL, RED, TEAL,
                  WHITE, arc, core, corners, dim, emitter, glow, keycap, label,
                  line, logo, mix, poly, text)
from .design import BUDGET, CELL, CORE, CORE_STRENGTH, LIMITS, MAX_CORE_BEAMS, PRESETS
from .physics import Ship, closest

BOARD = Rect(32, 104, 852, 662)
CENTER = V(458, 411)
GRID = 42
VIOLET = (196, 153, 255)
TOOLS = ('Beam', 'Laser', 'Erase')
GUIDE = Rect(742, 22, 155, 39)
MUSIC = Rect(917, 22, 153, 39)
SOUND = Rect(1087, 22, 161, 39)
BUTTONS = {
    'help': GUIDE, 'music': MUSIC, 'sound': SOUND,
    'Undo': Rect(646, 122, 99, 36),
    'Reset': Rect(754, 122, 107, 36),
    'Mirror': Rect(604, 690, 146, 51),
    'test': Rect(908, 625, 340, 56),
    'launch': Rect(908, 696, 340, 70),
    **{tool: Rect(166+139*i, 690, 130, 51) for i, tool in enumerate(TOOLS)},
    **{name: Rect(928+155*(i % 2), 161+106*(i//2), 145, 96)
       for i, name in enumerate(PRESETS)}
}


def point(p):
    return CENTER + GRID*V(p)


def snap(mouse):
    x, y = (V(mouse)-CENTER)/GRID
    if abs(x) < LIMITS[0]+.5 and abs(y) < LIMITS[1]+.5:
        return round(x), round(y)


def audio_buttons(dst, mouse, audio):
    for r, title, key, on in ((MUSIC, 'Music', 'K', audio.music_enabled),
                              (SOUND, 'Effects', 'M', audio.enabled)):
        if r.collidepoint(mouse):
            draw.rect(dst, PANEL, r, border_radius=6)
        state = 'on' if on else 'off'
        text(dst, f'{title} {state}', (r.x+42, r.centery), 17, WHITE if on else MUTED)
        keycap(dst, key, r.right-18, r.centery)

    x, y = MUSIC.x+13, MUSIC.centery
    color = TEAL if audio.music_enabled else MUTED
    line(dst, color, (x+3, y-6), (x+15, y-9), 4)
    for dx, dy in ((0, 0), (12, -3)):
        line(dst, color, (x+dx+3, y+dy-6), (x+dx+3, y+dy+6), 2)
        draw.ellipse(dst, color, (x+dx-4, y+dy+3, 9, 7))

    x, y = SOUND.x+9, SOUND.centery
    color = TEAL if audio.enabled else MUTED
    poly(dst, color, [(x, y-3), (x+5, y-3), (x+10, y-8), (x+10, y+8),
                      (x+5, y+3), (x, y+3)])
    if audio.enabled:
        for radius in (6, 10):
            arc(dst, color, (x+11, y), radius, -.9, .9)
    else:
        for sign in (-1, 1):
            line(dst, color, (x+15, y+3*sign), (x+21, y-3*sign))


def action_button(dst, r, title, key, hover, primary=False):
    x, y = r.left+25, r.centery
    if primary:
        bg = mix(TEAL, WHITE, .38 if hover else 0)
        fg = INK
        draw.rect(dst, bg, r, border_radius=8)
        for i in range(4):
            a = r.right-115-i*14
            poly(dst, dim(bg, .9+.022*i), [(a, r.y), (a+8, r.y), (a-21, r.bottom-1),
                                            (a-29, r.bottom-1)])
        keycap(dst, key, r.right-46, y, INK, dim(bg, .9))
    else:
        fg = TEAL if hover else WHITE
        draw.rect(dst, (16, 43, 58) if hover else PANEL, r, border_radius=8)
        draw.rect(dst, TEAL if hover else FAINT, r, 1, 8)
        keycap(dst, key, r.right-(45 if len(key) > 2 else 30), y)
    for shift in (0, 9):
        line(dst, fg, (x+shift, y-7), (x+shift+6, y), 3)
        line(dst, fg, (x+shift+6, y), (x+shift, y+7), 3)
    text(dst, title, (x+34, y), 23 if primary else 20, fg, 'black')


def _toolbar(dst, name, selected, hover):
    r = BUTTONS[name]
    color = TEAL if selected else WHITE if hover else MUTED
    bg = (12, 51, 59) if selected else (22, 40, 61) if hover else PANEL
    draw.rect(dst, bg, r, border_radius=6)
    draw.rect(dst, color if selected or hover else BORDER, r, 1, 6)
    x, y = r.left+23, r.centery
    if name == 'Beam':
        line(dst, color, (x-7, y+7), (x+7, y-7), 2)
        for sign in (1, -1):
            draw.circle(dst, color, (x+7*sign, y-7*sign), 4, 2)
    elif name == 'Laser':
        for i in range(8):
            angle = i*tau/8
            d = V(0, 1).rotate_rad(angle)
            line(dst, color, (x, y)+d*3, (x, y)+d*(7 if i%2 else 11), 2)
    elif name == 'Erase':
        draw.aalines(dst, color, True, [(x-10, y+3), (x+2, y-9), (x+9, y-2),
                                       (x-2, y+9), (x-4, y+9)])
        line(dst, color, (x-5, y-2), (x+2, y+5))
        line(dst, color, (x-4, y+9), (x+10, y+9))
    else:
        for sign in (-1, 1):
            draw.aalines(dst, color, True, [(x+3*sign, y-8), (x+10*sign, y+6),
                                           (x+3*sign, y+6)])
        line(dst, color, (x, y-10), (x, y+10))
    text(dst, name, (x+18, y), 17, color)
    keycap(dst, 'X' if name == 'Mirror' else str(TOOLS.index(name)+1), r.right-21, y, color, bg)


def _grid(background):
    dst = background.copy()
    dst.set_clip(BOARD)
    # A dim minor grid and brighter indexed major divisions.
    for n in range(-20, 21):
        x = CENTER.x + n*GRID/2
        y = CENTER.y + n*GRID/2
        c = (16, 35, 56) if n % 2 else (25, 53, 77)
        line(dst, c, (x, 104), (x, 766))
        line(dst, c, (32, y), (884, y))
    for x in range(-9, 10):
        for y in range(-5, 6):
            p = point((x, y))
            col = (57, 100, 135)
            line(dst, col, p-(2, 0), p+(2, 0))
            line(dst, col, p-(0, 2), p+(0, 2))
    for y in range(177, 640, 12):
        line(dst, (48, 113, 139), (CENTER.x, y), (CENTER.x, y+5))
    for x in range(63, 850, 12):
        line(dst, (48, 113, 139), (x, CENTER.y), (x+5, CENTER.y))
    for i in range(4):
        arc(dst, (40, 82, 110), CENTER, 210, i*tau/4+.09, (i+1)*tau/4-.09)
    for deg in range(0, 360, 5):
        d = V(0, -1).rotate(deg)
        line(dst, (46, 96, 124), CENTER+210*d, CENTER+(218 if deg % 30 == 0 else 213)*d)
    dst.set_clip(None)
    return dst.subsurface(BOARD).copy()


def _blueprint(dst, design, r, selected, hover, name):
    c = TEAL if selected else MUTED if hover else BORDER
    bg = (10, 44, 55) if selected else (22, 40, 61) if hover else (12, 27, 47)
    draw.rect(dst, bg, r, border_radius=7)
    draw.rect(dst, c, r, 2 if selected else 1, 7)
    origin = V(r.centerx, r.centery-11)
    if design.bars:
        def mini(p):
            return origin + V(p)*6
        base = TEAL if selected else (116, 184, 214)
        for a, b in design.bars:
            reinforced = CORE in (a, b)
            line(dst, VIOLET if reinforced else base, mini(a), mini(b), 2.5 if reinforced else 1.5)
        for p in design.emitters:
            draw.circle(dst, GOLD, mini(p), 3)
        draw.circle(dst, WHITE, origin, 3)
        glow(dst, origin, 32, TEAL if selected else BLUE, .25)
    else:
        draw.circle(dst, FAINT, origin, 18, 1)
        line(dst, MUTED, origin-(8, 0), origin+(8, 0), 2)
        line(dst, MUTED, origin-(0, 8), origin+(0, 8), 2)
    text(dst, name, (r.centerx, r.bottom-19), 17, TEAL if selected else WHITE,
         anchor='center')


def _frame(design):
    """Pre-render the glass triangles, struts and rivets only when edited."""
    surface = pg.Surface(BOARD.size, pg.SRCALPHA)
    pts = {p: point(p)-BOARD.topleft for p in design.nodes}
    loose = design.loose
    for a, b in design.bars:
        for c in pts:
            if c > b and (a, c) in design.bars and (b, c) in design.bars:
                hue = 16*((sum(a)+sum(b)+sum(c)) % 3)
                draw.polygon(surface, (5, 76+hue, 136+hue, 104),
                             [pts[a], pts[b], pts[c]])
    # Draw each layer across the frame so a crossing never hides a beam.
    regular = [(13, (17, 160, 255, 45)), (7, (11, 154, 211, 135)),
               (4, (49, 208, 240)), (2, (169, 255, 255))]
    reinforced = [(19, (145, 61, 255, 60)), (12, (153, 76, 255, 150)),
                  (8, (164, 105, 255)), (3, (242, 222, 255))]
    for normal, strong in zip(regular, reinforced):
        for a, b in design.bars:
            p, q = pts[a], pts[b]
            width, color = strong if CORE in (a, b) else normal
            shade = GOLD if a in loose and width <= 4 else color
            line(surface, shade, p, q, width)
    for a, b in design.bars:
        d = pts[b]-pts[a]
        d.scale_to_length(1)
        width, color = (10, VIOLET) if CORE in (a, b) else (5, CYAN)
        for q in (pts[a]+d*13, pts[b]-d*13):
            line(surface, INK, q-2*d, q+2*d, width)
            line(surface, color, q-d, q+d, width)
    for node, p in pts.items():
        if node in design.emitters or node == CORE:
            continue
        draw.circle(surface, INK, p, 9)
        draw.circle(surface, GOLD if node in loose else TEAL, p, 8, 2)
        draw.circle(surface, WHITE, p, 3)
    return surface


class Builder:
    def __init__(self, background):
        self.grid = _grid(background)
        self.drafts = {name: [d.copy()] for name, d in PRESETS.items()}
        self.name = 'Manta'
        self.tool = 'Beam'
        self.mirror = False
        self.drag = None
        self.notice = ''
        self.ttl = 0.
        self.refresh()

    @property
    def design(self):
        return self.drafts[self.name][-1]

    def refresh(self):
        self.drag = None
        self.ttl = 0
        self.frame = _frame(self.design)
        self.stats = Ship(self.design)

    def warn(self, message):
        self.notice = message
        self.ttl = 2.4
        return 'error'

    def change(self, edited):
        if self.design == edited:
            return
        self.drafts[self.name].append(edited)
        self.refresh()
        return 'build'

    def command(self, name):
        self.drag = None
        self.ttl = 0
        if name in TOOLS:
            self.tool = name
        elif name == 'Mirror':
            self.mirror = not self.mirror
        elif name == 'Undo':
            if len(self.drafts[self.name]) > 1:
                self.drafts[self.name].pop()
                self.refresh()
        elif name == 'Reset':
            return self.change(PRESETS[self.name].copy())
        elif name in PRESETS:
            self.name = name
            self.refresh()
        elif name in ('launch', 'test'):
            error = self.design.error()
            return self.warn(error) if error else name
        elif name in ('help', 'music', 'sound'):
            return name
        return 'tick'

    def key(self, key):
        name = {pg.K_1: 'Beam', pg.K_2: 'Laser', pg.K_3: 'Erase', pg.K_x: 'Mirror',
                pg.K_z: 'Undo', pg.K_t: 'test', pg.K_RETURN: 'launch',
                pg.K_KP_ENTER: 'launch', pg.K_h: 'help', pg.K_ESCAPE: 'Beam'}.get(key)
        if name:
            return self.command(name)

    def near_bar(self, pos):
        best, result = 12, None
        for a, b in sorted(self.design.bars):
            q, _ = closest(V(pos), point(a), point(b))
            d = q.distance_to(pos)
            if d < best:
                best, result = d, (a, b)
        return result

    def down(self, pos, button):
        if button not in (1, 3):
            return
        self.ttl = 0
        self.drag = None
        for name, r in BUTTONS.items():
            if r.collidepoint(pos):
                if button == 1:
                    return self.command(name)
                return
        p = snap(pos)
        if p is None:
            return
        edited = self.design.copy()
        if button == 3 or self.tool == 'Erase':
            if p in edited.emitters and point(p).distance_to(pos) < 18:
                edited.toggle(p, self.mirror)
            elif bar := self.near_bar(pos):
                edited.remove(bar, self.mirror)
            return self.change(edited)
        if self.tool == 'Laser':
            if p not in edited.nodes or p == CORE:
                return self.warn('Place a laser on a joint outside the core')
            if not edited.toggle(p, self.mirror):
                return self.warn('Not enough mounts for this placement')
            return self.change(edited)
        self.drag = p

    def up(self, pos, button):
        if button != 1 or self.drag is None:
            return
        a, b = self.drag, snap(pos)
        self.drag = None
        if b is None or a == b:
            return
        edited = self.design.with_beam(a, b, self.mirror)
        if message := edited.limit_error():
            return self.warn(message)
        return self.change(edited)

    def render(self, dst, mouse, t, audio):
        dst.fill((5, 13, 26))
        logo(dst, 32, 42)
        draw.line(dst, BORDER, (361, 27), (361, 57))
        label(dst, 'SHIPYARD', 389, 42, MUTED, size=15)
        if GUIDE.collidepoint(mouse):
            draw.rect(dst, PANEL, GUIDE, border_radius=6)
        draw.circle(dst, MUTED, (GUIDE.x+22, 42), 10, 1)
        text(dst, '?', (GUIDE.x+22, 41), 16, WHITE, anchor='center')
        text(dst, 'Controls', (GUIDE.x+45, 41), 17)
        keycap(dst, 'H', GUIDE.right-25, 42)
        audio_buttons(dst, mouse, audio)
        draw.line(dst, BORDER, (32, 82), (1248, 82))
        dst.blit(self.grid, BOARD)
        dst.set_clip(BOARD)
        self._draft(dst, mouse, t)
        dst.set_clip(None)
        draw.rect(dst, BORDER, BOARD, 1)
        corners(dst, BOARD, (71, 137, 168), 16)
        self._panel(dst, mouse)

    def _draft(self, dst, mouse, t):
        d = self.design
        dst.blit(self.frame, BOARD)
        warning = ''
        p = snap(mouse)
        if p is not None and self.drag is not None:
            preview = d.with_beam(self.drag, p, self.mirror)
            warning = preview.limit_error()
            for a, b in preview.bars - d.bars:
                color, width = (VIOLET, 8) if CORE in (a, b) else (TEAL, 4)
                line(dst, RED if warning else color, point(a), point(b), width)
        for a in d.emitters:
            pos = point(a)
            for i in range(8):
                h = i*18+23
                line(dst, dim(GOLD, .95-i*.1), pos-(0, h), pos-(0, h+9), 2)
            emitter(dst, pos, V(0, -1), 2.4)
        # Leave room to see even a one-cell strut between the core and its joint.
        radius = 23 if any(abs(x)+abs(y) == 1 for x, y in d.nodes) else 34
        core(dst, CENTER, V(0, -1), radius, t)
        com = self.stats.com * (GRID/CELL) + CENTER
        if com.distance_to(CENTER) > 35:
            draw.circle(dst, WHITE, com, 7, 1)
            for shift in ((10, 0), (0, 10)):
                line(dst, WHITE, com+shift, com-shift)

        if p is not None:
            q = point(p)
            if self.tool == 'Erase' and (bar := self.near_bar(mouse)):
                line(dst, RED, point(bar[0]), point(bar[1]), 5)
            c = RED if warning else {'Beam': TEAL, 'Laser': GOLD, 'Erase': RED}[self.tool]
            glow(dst, q, 30, c, .45)
            draw.circle(dst, c, q, 13, 2)
        title = self.name + (' *' if d != PRESETS[self.name] else '')
        r = text(dst, title, (57, 139), 25, WHITE, 'black')
        label(dst, f'/  {len(d.bars)} BEAMS', r.right+15, 142)
        for name in ('Undo', 'Reset'):
            r = BUTTONS[name]
            c = WHITE if r.collidepoint(mouse) else MUTED
            draw.rect(dst, PANEL, r, border_radius=5)
            draw.rect(dst, c if r.collidepoint(mouse) else BORDER, r, 1, 5)
            text(dst, name, (r.x+38, r.centery), 16, c)
            q = V(r.left+22, r.centery)
            arc(dst, c, q, 7, -2.7, 1.8, 2)
            poly(dst, c, [q+(-8, -9), q+(-8, 0), q+(0, -3)])
            if name == 'Reset':
                arc(dst, c, q, 7, 1.8, 3.0, 2)
        hints = {'Beam': 'Drag between grid points to build     /     Right-click to remove',
                 'Laser': 'Click a joint to toggle a laser     /     All lasers fire forward',
                 'Erase': 'Click a beam or laser to remove it     /     Z to undo'}
        message = self.notice if self.ttl > 0 else warning or d.error()
        text(dst, message or hints[self.tool], (458, 660), 17, GOLD if message else WHITE,
             'bold' if message else 'body', 'center')
        draw.rect(dst, INK, (155, 680, 606, 71), border_radius=10)
        for name in (*TOOLS, 'Mirror'):
            selected = self.tool == name or (name == 'Mirror' and self.mirror)
            _toolbar(dst, name, selected, BUTTONS[name].collidepoint(mouse))

    def _panel(self, dst, mouse):
        frame = Rect(908, 104, 340, 499)
        draw.rect(dst, PANEL, frame, border_radius=9)
        draw.rect(dst, BORDER, frame, 1, 9)
        text(dst, 'Blueprints', (928, 133), 22, WHITE, 'black')
        for name, versions in self.drafts.items():
            r = BUTTONS[name]
            _blueprint(dst, versions[-1], r, name == self.name, r.collidepoint(mouse), name)
        draw.line(dst, BORDER, (928, 378), (1228, 378))
        d = self.design
        text(dst, 'Material', (928, 398), 17)
        text(dst, f'{d.cost:.1f} / {BUDGET}', (1228, 398), 16, TEAL, 'mono', 'midright')
        for i in range(40):
            x = 928 + round(7.5*i)
            c = TEAL if i < round(40*d.cost/BUDGET) else BORDER
            draw.rect(dst, c, (x, 416, 6, 10))
        text(dst, 'Core beams', (928, 450), 17)
        text(dst, f'{CORE_STRENGTH}× strength', (1030, 450), 15, VIOLET)
        text(dst, f'{d.core_count} / {MAX_CORE_BEAMS}', (1228, 450), 16, VIOLET, 'mono', 'midright')
        text(dst, 'Laser mounts', (928, 484), 17)
        text(dst, f'{len(d.emitters)} / {d.slots}', (1228, 484), 16, GOLD, 'mono', 'midright')
        hint = ('All mounts unlocked' if d.slots == 3 else
                f'Next mount at {40 if d.slots == 1 else 75} material')
        text(dst, hint, (928, 506), 15, MUTED, 'body')
        draw.line(dst, BORDER, (928, 529), (1228, 529))
        label(dst, 'MASS', 928, 549, size=12)
        label(dst, 'INERTIA', 1081, 549, size=12)
        text(dst, f'{self.stats.total:.1f}', (928, 578), 21)
        text(dst, f'{self.stats.inertia:,.0f}', (1081, 578), 21)
        action_button(dst, BUTTONS['test'], 'Test flight', 'T', BUTTONS['test'].collidepoint(mouse))
        action_button(dst, BUTTONS['launch'], 'Launch', 'ENTER',
                      BUTTONS['launch'].collidepoint(mouse), True)
