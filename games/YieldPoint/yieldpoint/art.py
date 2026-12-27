"""Shared drawing primitives, type and procedural artwork."""
from functools import lru_cache
from math import cos, sin, tau
from pathlib import Path
from random import Random

import numpy as np
import pygame as pg
from pygame import Rect, Vector2 as V
from pygame import draw

SIZE = (1280, 800)
WHITE = (233, 250, 255)
MUTED = (149, 176, 204)
FAINT = (88, 118, 149)
TEAL = (80, 255, 223)
CYAN = (65, 205, 255)
BLUE = (21, 94, 151)
GOLD = (255, 192, 90)
RED = (255, 77, 100)
PINK = (255, 120, 165)
INK = (4, 16, 29)
PANEL = (10, 22, 40)
BORDER = (37, 60, 85)


def mix(a, b, f):
    f = min(1., max(0., f))
    return tuple(round(x + f*(y-x)) for x, y in zip(a, b))


def dim(color, f):
    return mix((0, 0, 0), color, f)


@lru_cache(None)
def font(size, style):
    files = {'mono': 'dejavu/DejaVuSansMono.ttf', 'bold': 'lato/Lato-Heavy.ttf',
             'black': 'lato/Lato-Black.ttf', 'body': 'lato/Lato-Regular.ttf'}
    path = Path('/usr/share/fonts/truetype') / files[style]
    if path.is_file():
        return pg.font.Font(path, size)
    return pg.font.Font(None, round(size*1.22))


def text(dst, value, at, size=16, color=WHITE, style='bold', anchor='midleft', spacing=0):
    face = font(size, style)
    if spacing and value:
        width = sum(face.size(c)[0] for c in value) + spacing*(len(value)-1)
        block = pg.Surface((width, face.get_height()), pg.SRCALPHA)
        x = 0
        for c in value:
            block.blit(face.render(c, True, color), (x, 0))
            x += face.size(c)[0]+spacing
    else:
        block = face.render(value, True, color)
    rect = block.get_rect(**{anchor: at})
    dst.blit(block, rect)
    return rect


def label(dst, value, x, y, color=MUTED, anchor='midleft', size=13):
    return text(dst, value, (x, y), size, color, 'mono', anchor, 1)


def poly(dst, color, points):
    draw.polygon(dst, color, points)
    draw.aalines(dst, color, True, points)


def line(dst, color, p, q, width=1):
    if width <= 1:
        draw.aaline(dst, color, p, q)
        return
    d = V(q)-p
    if d.length_squared() < .001:
        return
    offset = V(-d.y, d.x) * ((width-1)*.5/d.length())
    poly(dst, color, [p+offset, q+offset, q-offset, p-offset])


def arc(dst, color, pos, radius, start, end, width=1):
    n = max(3, int((end-start)*radius/4))
    pts = [V(pos) + V(cos(a), sin(a))*radius
           for a in (start + (end-start)*i/n for i in range(n+1))]
    if width > 1:
        draw.lines(dst, color, False, pts, width)
    else:
        draw.aalines(dst, color, False, pts)


def corners(dst, rect, color, length=13, width=2):
    for a, b in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        x = rect.left if a > 0 else rect.right-1
        y = rect.top if b > 0 else rect.bottom-1
        draw.lines(dst, color, False, [(x+length*a, y), (x, y), (x, y+length*b)], width)


def keycap(dst, key, x, y, color=MUTED, bg=(20, 37, 57)):
    w = max(23, 10+font(13, 'mono').size(key)[0])
    rect = Rect(x-w//2, y-11, w, 22)
    draw.rect(dst, bg, rect, border_radius=4)
    draw.rect(dst, mix(bg, color, .35), rect, 1, 4)
    text(dst, key, (x, y-1), 13, color, 'mono', 'center')


@lru_cache(maxsize=160)
def halo(radius, color):
    yy, xx = np.ogrid[-radius:radius, -radius:radius]
    d = np.sqrt(xx*xx + yy*yy) / radius
    intensity = np.maximum(0, 1-d)**3
    return pg.surfarray.make_surface((intensity[:, :, None]*color).astype('uint8'))


def glow(dst, p, radius, color, strength=1.):
    # RGB_ADD ignores blanket alpha, so quantize dim glows for cache reuse.
    if strength != 1:
        color = dim(color, round(strength*12)/12)
    img = halo(radius, color)
    dst.blit(img, (round(p[0])-radius, round(p[1])-radius), special_flags=pg.BLEND_RGB_ADD)


# RGB light in the two brightest parts of each cloud. The arena needs
# enough contrast for both the red rocks and a hot amber strut.
SKIES = (
    ((13, 45, 81), (84, 26, 96)),
    ((7, 87, 91), (41, 46, 110)),
    ((76, 39, 117), (124, 58, 36)),
    ((23, 68, 124), (111, 36, 78)),
    ((14, 84, 75), (113, 74, 37)),
)


def space(palette=None, seed=None):
    """The original fixed yard sky, or a seeded variation for one real run."""
    w, h = SIZE
    yard = palette is None
    rng = np.random.default_rng(274 if yard else seed)
    rand = Random(89 if yard else seed)
    x = np.linspace(0, 1, w, dtype='f')[:, None]
    y = np.linspace(0, 1, h, dtype='f')[None, :]
    f = np.zeros(SIZE, 'f')
    for i, mag in enumerate((.57, .26, .19, .14, .09, .06, .04)):
        small = rng.integers(0, 256, (8 << i, 5 << i), dtype='uint8')
        noise = pg.transform.smoothscale(pg.surfarray.make_surface(np.repeat(small[:, :, None], 3, axis=2)), SIZE)
        f += (pg.surfarray.array3d(noise)[:, :, 0]/255 - .43)*mag
    if yard:
        band = np.exp(-((y-.88+x*.72+f*.26)*4)**2)
        dust = np.clip(.52+f*1.85, 0, 1.35)**2 * band
        a = np.exp(-3*((x-.14)**2+(y-.52)**2))
        b = np.exp(-6*((x-.77)**2+(y-.45)**2))
        rgb = np.stack((5 + 2*a + dust*(6+41*b), 10 + 5*a + dust*(8+38*a),
                        23 + 11*a + dust*(34+38*b+15*a)), axis=2)
    else:
        slope = rand.choice((-1, 1))*rand.uniform(.36, .96)
        spine = rand.uniform(.38, .62) + slope*(x-.5) + .10*np.sin(7*x+rand.uniform(0, 6))
        band = np.exp(-((y-spine+f*.36)*rand.uniform(3.2, 4.7))**2)
        dust = np.clip(.56+f*1.75, 0, 1.14)**2 * band
        left, right = palette[::rand.choice((-1, 1))]
        blend = np.clip(1.6*x-.3+f*.55, 0, 1)
        rgb = np.stack([base+dust*(a+(b-a)*blend)
                        for base, a, b in zip((6, 12, 28), left, right)], axis=2)
    rgb += rng.normal(0, 1.35, (*SIZE, 1))
    dst = pg.surfarray.make_surface(np.clip(rgb, 0, 255).astype('uint8'))
    for _ in range(3150):
        p = (rand.randrange(w), rand.randrange(h))
        power = rand.random()**5
        col = mix((45, 63, 97), rand.choice([CYAN, (203, 189, 255), WHITE]), power*.72)
        dst.set_at(p, col)
        if power > .88:
            glow(dst, p, 9, col, .52)
        if power > .981:
            x, y = p
            line(dst, dim(col, .60), (x-2, y), (x+2, y))
            line(dst, dim(col, .60), (x, y-4), (x, y+4))
            glow(dst, p, 15, col, .7)
            dst.set_at(p, WHITE)
    return dst


# A cut-stencil, forward-slanting wordmark. Each polygon lives on an 8-unit grid.
GLYPHS = {
    'Y': [[(0,0),(2.3,0),(4,2.9),(5.7,0),(8,0),(5,4.8),(5,8),(3,8),(3,4.8)]],
    'I': [[(0,0),(2,0),(2,8),(0,8)]],
    'E': [[(0,0),(7,0),(7,1.7),(2,1.7),(2,3.2),(6,3.2),(6,4.8),
           (2,4.8),(2,6.3),(7,6.3),(7,8),(0,8)]],
    'L': [[(0,0),(2,0),(2,6.2),(7,6.2),(7,8),(0,8)]],
    'D': [[(0,0),(5.5,0),(7.6,2),(7.6,6),(5.5,8),(0,8)],
          [(2,1.7),(4.7,1.7),(5.6,2.6),(5.6,5.4),(4.7,6.3),(2,6.3)]],
    'P': [[(0,0),(6,0),(7.3,1.3),(7.3,4.3),(6,5.6),(2,5.6),(2,8),(0,8)],
          [(2,1.7),(5,1.7),(5.4,2.1),(5.4,3.5),(5,3.9),(2,3.9)]],
    'O': [[(1.5,0),(6.3,0),(7.8,1.5),(7.8,6.5),(6.3,8),(1.5,8),(0,6.5),(0,1.5)],
          [(2.5,1.7),(5.3,1.7),(5.8,2.2),(5.8,5.8),(5.3,6.3),(2.5,6.3),(2,5.8),(2,2.2)]],
    'N': [[(0,0),(2,0),(5.6,4.9),(5.6,0),(7.6,0),(7.6,8),(5.6,8),(2,3.1),(2,8),(0,8)]],
    'T': [[(0,0),(7,0),(7,1.8),(4.5,1.8),(4.5,8),(2.5,8),(2.5,1.8),(0,1.8)]],
}


def emblem(dst, x, y):
    glow(dst, (x, y), 47, TEAL, .27)
    for color, pts in [(TEAL, [(-23,15), (0,-21), (-1,-5), (-10,10)]),
                       (WHITE, [(0,-21), (6,-11), (11,9), (1,3)]),
                       (CYAN, [(9,-7), (23,15), (14,12)]),
                       (TEAL, [(-7,11), (0,6), (11,14), (0,19)])]:
        poly(dst, color, [(x+a, y+b) for a, b in pts])


@lru_cache(maxsize=1)
def _wordmark():
    # Oversample the slanted edges and cutouts.
    dst = pg.Surface((1000, 104))
    dst.fill((5, 13, 26))
    left, y, scale = 0, 52, 12
    for word, color in [('YIELD', WHITE), ('POINT', TEAL)]:
        for ch in word:
            for index, shape in enumerate(GLYPHS[ch]):
                pts = [(left+(u+.21*(8-v))*scale, y+(v-4)*scale) for u, v in shape]
                poly(dst, color if index == 0 else INK, pts)
            left += (max(u for u, v in GLYPHS[ch][0])+1.25)*scale
        left += 28
    return pg.transform.smoothscale(dst, (250, 26))


def logo(dst, x, y):
    emblem(dst, x+23, y)
    dst.blit(_wordmark(), (x+60, y-13))


def core(dst, center, forward, radius, t):
    """The central white chevron is both the pilot and direction indicator."""
    pos = V(center)
    right = V(-forward.y, forward.x)
    def at(x, y):
        return pos + (x*right + y*forward)*radius

    glow(dst, pos, radius*3, TEAL, .6)
    draw.circle(dst, INK, pos, radius)
    if radius > 15:
        for i in range(3):
            a = i*tau/3 + t*.42
            arc(dst, TEAL, pos, radius, a, a+1.68, 2)
        draw.circle(dst, (17, 82, 108), pos, radius-5, 1)
        glow(dst, pos, radius, CYAN, .5)
    else:
        draw.circle(dst, TEAL, pos, radius, 1)
    poly(dst, TEAL, [at(0, .85), at(.67, -.64), at(0, -.32), at(-.67, -.64)])
    poly(dst, WHITE, [at(0, .85), at(0, -.14), at(-.67, -.64)])
    poly(dst, (45, 149, 192), [at(0, -.14), at(.67, -.64), at(0, -.32)])
    if radius > 15:
        poly(dst, TEAL, [at(-.24, -.59), at(.24, -.59), at(0, -.80)])


def emitter(dst, p, f, scale, charged=True):
    right = V(-f.y, f.x)
    color = GOLD if charged else FAINT
    glow(dst, p, int(27*scale), color, .8)
    def at(x, y):
        return V(p)+(x*right+y*f)*scale
    if scale > 1:
        poly(dst, INK, [at(-5, -4), at(-5, 4), at(0, 9), at(5, 4), at(5, -4), at(0, -6)])
        for sign in (-1, 1):
            line(dst, color, at(4*sign, -3), at(4*sign, 4), 2.2)
            line(dst, color, at(4*sign, 4), at(sign, 7), 2.2)
    line(dst, color, at(0, -3), at(0, 8), 3*scale)
    line(dst, WHITE if charged else MUTED, at(0, -1), at(0, 8), scale)
