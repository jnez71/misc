"""Arena presentation. Particles and beams run on real time during hit stops."""
from dataclasses import dataclass
from math import sin, tau
from random import Random

import pygame as pg
from pygame import draw, Rect, Vector2 as V

from .arena import CORE_RADIUS, FIELD, HULL_SCALE, WARNING, WAVE_BONUS, hull_points
from .art import (BORDER, CYAN, FAINT, GOLD, INK, MUTED, RED, SIZE, TEAL, WHITE,
                  arc, core, corners, dim, emitter, emblem, glow, keycap, label,
                  line, mix, poly, text)

ORANGE = (255, 104, 39)
PAUSE = Rect(1122, 18, 133, 45)


@dataclass
class Spark:
    p: V
    v: V
    life: float
    initial: float
    color: tuple
    hot: bool


def _temperature(stress):
    if stress < .5:
        return mix(CYAN, TEAL, stress*2)
    if stress < .77:
        return mix(TEAL, GOLD, (stress-.5)/.27)
    return mix(GOLD, RED, (stress-.77)/.19)


def _rock(dst, obj, t, color=RED):
    pos = obj.pos
    radius = obj.radius
    edge = [pos+p.rotate_rad(obj.angle) for p in obj.outline]
    inner = [pos.lerp(p, .44+.08*sin(i*2.5)) for i, p in enumerate(edge)]
    c = mix(color, WHITE, obj.flash*10)
    poly(dst, (106, 14, 48), edge)
    for i, p in enumerate(edge):
        q = edge[i-1]
        col = mix((52, 11, 38), c, (.07, .27, .51, .14, .37)[i%5])
        poly(dst, col, [inner[i], q, p])
        line(dst, c, p, q, 2)
        if i%3 == 1:
            line(dst, c, p, inner[i])
    poly(dst, dim(c, .7), inner)
    poly(dst, (48, 6, 26), [pos.lerp(p, .77) for p in inner])
    glow(dst, pos, 25, RED, .85+.14*sin(t*6))
    poly(dst, (255, 222, 189), [pos+V(0, -radius*.2).rotate(i*90) for i in range(4)])
    glow(dst, pos, 10, ORANGE)


def _enemy(dst, obj, t):
    pos, r = obj.pos, obj.radius
    color = GOLD if obj.grace else RED
    glow(dst, pos, 65, color, .45+.13*sin(t*4))
    if obj.lines:
        for a, b in obj.lines:
            p, q = pos+a.rotate_rad(obj.angle), pos+b.rotate_rad(obj.angle)
            line(dst, dim(color, .7), p, q, 7)
            line(dst, mix(color, WHITE, .4), p, q, 3)
            draw.circle(dst, color, p, 4)
            draw.circle(dst, WHITE, p, 1)
        for i in range(3):
            a = tau*i/3 + t*1.7
            arc(dst, color, pos, r+5, a, a+.75)
    else:
        _rock(dst, obj, t, color)
    if obj.grace:
        arc(dst, GOLD, pos, r+10, -1.57, -1.57+tau*obj.grace/.75, 2)


def _portals(dst, game, t):
    fraction = max(0., game.warning / WARNING)
    for obj in game.incoming:
        p = obj.pos
        radius = 24+fraction*25
        c = mix(RED, WHITE, .3+.28*sin(14*t))
        glow(dst, p, 84, RED, .55+.28*sin(14*t))
        for i in range(3):
            angle = i*tau/3 + t*1.8
            arc(dst, c, p, radius, angle, angle+1.56, 2)
            d = V(1, 0).rotate_rad(angle)
            line(dst, c, p+d*(radius-6), p+d*(radius+4), 2)
        arc(dst, dim(RED, .55), p, 20, -1.57, -1.57+fraction*tau, 2)
        text(dst, '!', p-(0, 2), 27, WHITE, 'black', 'center')
        for i in range(3):
            d = obj.vel.normalize()
            q = p+d*(radius+10+i*10)
            line(dst, dim(RED, 1-i*.24), q, q+d*5, 2)


def _player(dst, ship, ready, t, throttle):
    ps = hull_points(ship)
    f = ship.forward
    p = ps[0]
    side = V(-f.y, f.x)
    if throttle:
        d = -f if throttle > 0 else f
        tip = p+d*(46+9*sin(81*t))*HULL_SCALE
        poly(dst, (35, 114, 231), [p+side*8, p-side*8, tip])
        poly(dst, TEAL, [p+side*6, p-side*6, p.lerp(tip, .68)])
        line(dst, WHITE, p, p.lerp(tip, .44), 4)
        glow(dst, p+27*d, 72, CYAN, .65)
    glow(dst, p, 111, CYAN, .3)
    for a, b in ship.edges:
        line(dst, (7, 64, 96), ps[a], ps[b], 6)
    for (a, b), heat in zip(ship.edges, ship.heat):
        c = _temperature(heat)
        line(dst, c, ps[a], ps[b], 3)
        if heat > .7:
            glow(dst, (ps[a]+ps[b])*.5, 28, ORANGE, min(1., (heat-.7)*3))
    for pt in ps:
        draw.circle(dst, INK, pt, 4)
        draw.circle(dst, WHITE, pt, 3, 2)
    for i in ship.emitters:
        emitter(dst, ps[i], f, HULL_SCALE, ready)
    # A forward marker remains visible even on an asymmetric or stripped hull.
    tip = p+f*19*HULL_SCALE
    poly(dst, INK, [tip+f*8, tip-f*4+side*7, tip-f*4-side*7])
    poly(dst, WHITE, [tip+f*6, tip-f+side*5, tip-f-side*5])
    core(dst, p, f, int(CORE_RADIUS)+1, t)


def _aim(dst, game):
    if game.cool > .12:
        return
    lit = set()
    for p, end, target in game.sights():
        d = end-p
        if d.length_squared() < 4:
            continue
        direction = d.normalize()
        for i in range(22, min(int(d.length()), 310), 18):
            c = mix((74, 149, 170), (16, 34, 53), i/310)
            if target:
                c = dim(GOLD, .9-i/550)
            line(dst, c, p+direction*i, p+direction*(i+5))
        if target and target not in lit:
            lit.add(target)
            r = target.radius+10
            corners(dst, Rect(target.pos.x-r, target.pos.y-r, r*2, r*2), GOLD, 7, 2)


def _meter(dst, x, y, fraction, color):
    for i in range(24):
        draw.rect(dst, color if i < round(fraction*24) else BORDER, (x+i*8, y, 6, 7))


def _hud(dst, game, mouse):
    draw.rect(dst, (5, 13, 26), (0, 0, 1280, 81))
    emblem(dst, 48, 40)
    remaining = len(game.enemies) + len(game.incoming)
    for x, name, value in [(98, 'MODE' if game.practice else 'WAVE',
                            'TEST' if game.practice else f'{game.wave:02d}'),
                           (215, 'THREATS', f'{remaining:02d}'),
                           (355, 'SCORE', f'{game.score:06d}')]:
        label(dst, name, x, 24, size=12)
        text(dst, value, (x, 52), 25, RED if name == 'THREATS' and remaining else WHITE, 'black')
    stress = game.ship.stress
    color = _temperature(stress)
    label(dst, 'LOAD', 560, 30)
    text(dst, f'{min(100, stress*100):.0f}%', (750, 30), 16, color, 'mono', 'midright')
    _meter(dst, 560, 50, stress, color)
    lasers = len(game.ship.emitters)
    label(dst, f'LASER ×{lasers}' if lasers else 'BACKUP', 845, 30)
    ready = game.cool == 0
    text(dst, 'READY' if ready else f'{game.cool:.1f}s', (1035, 30), 15,
         GOLD if ready else MUTED, 'mono', 'midright')
    _meter(dst, 845, 50, 1-game.cool/max(.01, game.reload), GOLD)
    draw.rect(dst, BORDER if PAUSE.collidepoint(mouse) else INK, PAUSE, border_radius=6)
    for i in (1135, 1143):
        draw.rect(dst, MUTED, (i, 33, 4, 15))
    text(dst, 'Pause', (1157, 40), 16)
    keycap(dst, 'ESC', 1229, 40)
    draw.rect(dst, (48, 94, 127), FIELD.inflate(2, 2), 1)
    corners(dst, FIELD.inflate(2, 2), CYAN, 22, 2)
    for x in range(80, 1240, 40):
        for y, sign in ((FIELD.top, -1), (FIELD.bottom, 1)):
            draw.line(dst, FAINT, (x, y), (x, y+sign*(7 if x%160 == 0 else 3)))


def _banner(dst, title, color, y, game):
    rect = Rect(0, 0, max(215, len(title)*10+52), 36)
    rect.center = FIELD.centerx, y
    # Never cover the pilot or an approaching threat with tutorial text.
    if rect.inflate(200, 142).collidepoint(game.ship.position):
        return
    if any(rect.inflate(80, 80).collidepoint(o.pos) for o in game.enemies + game.incoming):
        return
    draw.rect(dst, INK, rect)
    corners(dst, rect, color, 8)
    label(dst, title, FIELD.centerx, y, color, 'center', 15)


class Flight:
    def __init__(self, background):
        self.bg = background
        self.surface = pg.Surface(SIZE)
        self.light = pg.Surface(SIZE)
        self.sparks = []
        self.beams = []
        self.rings = []
        self.bounces = []
        self.burns = []
        self.points = []
        self.wakes = {}
        self.shake = self.freeze = self.flash = self.status_time = 0.
        self.status = ''
        self.rng = Random()

    def spray(self, p, v, count, speed, color, duration, hot=False):
        for _ in range(count):
            u = V(self.rng.uniform(.18, 1)*speed, 0).rotate(self.rng.random()*360)
            life = self.rng.uniform(.27, 1.)*duration
            self.sparks.append(Spark(V(p), u+v, life, life, color, hot))

    def events(self, events):
        for e in events:
            p, v = e.pos, e.vector
            if e.name == 'beam':
                self.beams.append((p, v, .21))
                self.spray(v, V(), 11, 130, TEAL, .33)
            elif e.name == 'kill':
                self.shake = max(self.shake, 4)
                self.freeze = max(self.freeze, .036)
                self.rings.append((p, 88, GOLD, .34))
                self.burns.append((e.target, .34))
                self.points.append((p, e.target.points, .78))
                self.spray(p, v*.46, 68, 285, RED, 1.05, True)
                self.spray(p, v*.55, 20, 128, GOLD, 1.4, True)
            elif e.name == 'snap':
                self.spray(p, V(), 11, 162, GOLD, .68, True)
                self.shake = max(self.shake, 3)
                self.freeze = max(self.freeze, .018)
            elif e.name == 'impact':
                self.shake = max(self.shake, 5+e.power*6)
                self.freeze = max(self.freeze, min(.094, .028+.05*e.power))
                self.flash = max(self.flash, .12)
                self.spray(p, v*50, 39, 260, GOLD, .82, True)
                self.rings.append((p, 64, RED, .34))
            elif e.name == 'bounce':
                self.bounces.append((p, v, e.power, .38))
            elif e.name == 'death':
                self.spray(p, v*.36, 195, 385, GOLD, 1.45, True)
                self.spray(p, V(), 73, 330, CYAN, 1.35)
                self.rings.append((p, 185, WHITE, .34))
                self.shake, self.freeze, self.flash = 19, .105, .23
            elif e.name in ('arrival', 'repair'):
                self.rings.append((p, 72, RED if e.name == 'arrival' else TEAL, .34))
                if e.name == 'repair':
                    self.status, self.status_time = 'HULL RESTORED', 1.3
            elif e.name == 'shed':
                self.status, self.status_time = 'HOSTILE DEBRIS', 1.15

    def update(self, dt, game):
        self.shake = max(0., self.shake-dt*40)
        self.freeze = max(0., self.freeze-dt)
        self.flash = max(0., self.flash-dt)
        self.status_time = max(0., self.status_time-dt)
        self.beams = [(a, b, life-dt) for a, b, life in self.beams if life > dt]
        self.rings = [(p, r, c, life-dt) for p, r, c, life in self.rings if life > dt]
        self.bounces = [(p, n, power, life-dt) for p, n, power, life in self.bounces if life > dt]
        self.burns = [(obj, life-dt) for obj, life in self.burns if life > dt]
        self.points = [(p, value, life-dt) for p, value, life in self.points if life > dt]
        for s in self.sparks:
            s.life -= dt
            s.p += s.v*dt
            s.v *= max(.1, 1-1.9*dt)
        self.sparks = [s for s in self.sparks if s.life > 0][-800:]
        if game.dead or self.freeze:
            return
        ship = game.ship
        f, p = ship.forward, ship.position
        drift = V(ship.vx[0], ship.vy[0])
        if game.throttle:
            d = -f*game.throttle
            self.spray(p+d*23, drift+d*245, 3, 60, CYAN, .36)
        if game.turn:
            side = V(-f.y, f.x)*game.turn
            self.spray(p+f*11, drift-side*143, 1, 20, TEAL, .18)
        moving = set(game.enemies) | {ship}
        self.wakes = {obj: path for obj, path in self.wakes.items() if obj in moving}
        for obj in moving:
            path = self.wakes.setdefault(obj, [])
            path.append(ship.position if obj is ship else obj.pos.copy())
            if len(path) > 17:
                path.pop(0)
        for obj in game.enemies:
            if self.rng.random() < dt*28:
                self.spray(obj.pos, obj.vel*.15, 1, 32, RED, .55)

    def _trails(self, dst, ship):
        # Old positions preserve the sharp change of direction at a wall.
        self.light.fill('black')
        for obj, path in self.wakes.items():
            color = CYAN if obj is ship else RED
            for i, p in enumerate(path[:-1]):
                k = (i+1)/17
                draw.line(self.light, dim(color, .39*k*k), p, path[i+1], max(1, int(k*9)))
                if i % 3 == 1:
                    glow(self.light, p, 32, color, k*.17)
        dst.blit(self.light, (0, 0), special_flags=pg.BLEND_RGB_ADD)

    def _effects(self, dst):
        if self.beams:
            # Add beams before the impact pass. Otherwise a dimming laser
            # paints a dark rectangle through the incandescent fragments.
            self.light.fill('black')
            for a, b, life in self.beams:
                k = life/.21
                for w, c in ((36, (1, 9, 19)), (25, (2, 21, 45)), (17, (4, 44, 80)),
                             (11, (9, 109, 160)), (6, CYAN), (3, WHITE)):
                    line(self.light, dim(c, k), a, b, w)
                for p in (a, b):
                    glow(self.light, p, 63, CYAN, k)
                    glow(self.light, p, 31, WHITE, k)
            dst.blit(self.light, (0, 0), special_flags=pg.BLEND_RGB_ADD)
        self.light.fill('black')
        for s in self.sparks:
            fraction = s.life/s.initial
            if s.hot:
                c = mix(RED, ORANGE, fraction*2)
                if fraction > .55:
                    c = mix(ORANGE, (255, 246, 186), (fraction-.55)*2.7)
            else:
                c = s.color
            c = dim(c, min(1., fraction*1.9))
            end = s.p - s.v*.023
            draw.line(self.light, c, s.p, end, 2 if fraction > .45 else 1)
            if s.hot and fraction > .55:
                glow(self.light, s.p, 14, ORANGE, .48)
        for p, r, c, life in self.rings:
            k = life/.34
            draw.circle(self.light, dim(c, k*k), p, max(2, int(r*(1-k*k))), 2)
            glow(self.light, p, 104, c, k)
        for p, normal, power, life in self.bounces:
            k = life/.38
            brightness = (.45+.55*power)*k
            center = p+normal*3
            glow(self.light, center, 88, CYAN, brightness*.8)
            tangent = V(-normal.y, normal.x)
            for sign in (1, -1):
                tip = center + tangent*sign*(12+125*(1-k))
                line(self.light, dim(TEAL, brightness), center, tip, 3)
                glow(self.light, tip, 33, CYAN, brightness)
                glow(self.light, tip, 11, WHITE, brightness)
        for obj, life in self.burns:
            k = life/.34
            c = mix(RED, (255, 246, 186), k**2)
            center = obj.pos+obj.vel*(.34-life)*.36
            scale = 1+(1-k)*.75
            if obj.lines:
                paths = obj.lines
            else:
                paths = list(zip(obj.outline, obj.outline[1:]+obj.outline[:1]))
            for a, b in paths:
                u, v = a.rotate_rad(obj.angle)*scale, b.rotate_rad(obj.angle)*scale
                line(self.light, dim(c, k), center+u.lerp(v, (1-k)*.7), center+v, 3)
            glow(self.light, center, 84, ORANGE, k)
            glow(self.light, center, 49, WHITE, k*k)
        dst.blit(self.light, (0, 0), special_flags=pg.BLEND_RGB_ADD)
        for pos, value, life in self.points:
            if life < .64:
                y = pos.y + (1 if pos.y < FIELD.top+80 else -1)*(61-life*42)
                x = max(FIELD.left+28, min(pos.x, FIELD.right-28))
                label(dst, f'+{value}', x, y, dim(GOLD, min(1., life*4)), 'center')
        if self.flash:
            dst.fill(dim((245, 112, 92), self.flash), special_flags=pg.BLEND_RGB_ADD)

    def render(self, dst, game, mouse, t):
        view = self.surface
        view.blit(self.bg, (0, 0))
        self._trails(view, game.ship)
        _portals(view, game, t)
        if not game.dead:
            _aim(view, game)
        for obj in game.enemies:
            _enemy(view, obj, t)
        if not game.dead:
            _player(view, game.ship, game.cool == 0, t, game.throttle)
        self._effects(view)
        dst.fill(INK)
        dst.set_clip(FIELD)
        offset = [self.rng.uniform(-self.shake, self.shake) for _ in range(2)]
        dst.blit(view, offset)
        if not game.dead:
            if game.ship.stress > .79:
                _banner(dst, 'STRUCTURE AT RISK', RED, 125, game)
            elif game.intermission and not game.enemies:
                _banner(dst, f'WAVE {game.wave:02d} CLEAR   +{game.wave*WAVE_BONUS}', TEAL, 125, game)
            elif self.status_time:
                _banner(dst, self.status, TEAL if self.status == 'HULL RESTORED' else RED, 125, game)
            elif game.incoming:
                _banner(dst, f'INBOUND   {game.warning:.1f} s', RED, 125, game)
            if game.practice:
                _banner(dst, 'N   Spawn target     R   Rebuild     ESC   Shipyard', WHITE, 741, game)
            elif game.time < 5:
                _banner(dst, 'ARROWS   Fly     SPACE   Fire     ESC   Pause', WHITE, 741, game)
        dst.set_clip(None)
        _hud(dst, game, mouse)
