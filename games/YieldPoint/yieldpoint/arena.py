"""Fixed-step flight, combat and wave rules. No window or audio required."""
from dataclasses import dataclass, field
from itertools import combinations
from math import ceil
from random import Random

from pygame import Rect, Vector2 as V

from .physics import STEP, Ship, closest

FIELD = Rect(24, 82, 1232, 694)
# Only the hull is enlarged. Its local coordinates in the spring solver,
# translation through the arena, and the size and speed of rocks stay fixed.
HULL_SCALE = 1.5
CORE_RADIUS = 8 * HULL_SCALE
BEAM_RADIUS = 2 * HULL_SCALE
SCRAP_RADIUS = 4 * HULL_SCALE
WARNING = 2.0
RECHARGE = .46
BACKUP = .94
WAVE_BONUS = 100


def hull_points(ship):
    center = ship.position
    return [center + (p-center)*HULL_SCALE for p in ship.points()]


@dataclass(eq=False)
class Hostile:
    pos: V
    vel: V
    radius: float
    spin: float
    angle: float = 0.
    grace: float = 0.
    lines: list = field(default_factory=list)
    outline: list = field(default_factory=list)
    samples: list = field(default_factory=list)
    flash: float = 0.

    @property
    def points(self):
        return 60 if self.lines else 150

    @property
    def inv_mass(self):
        return .94 if self.lines else .66

    @property
    def inv_inertia(self):
        return 2*self.inv_mass/self.radius**2

    @classmethod
    def rock(cls, pos, velocity, rng):
        size = rng.uniform(16, 22)
        obj = cls(pos, velocity, size, rng.choice([-1, 1])*rng.uniform(.5, 1.8))
        obj.outline = [V(0, -size*rng.uniform(.78, 1.16)).rotate(36*i+rng.uniform(-8, 8))
                       for i in range(10)]
        return obj

    @classmethod
    def scrap(cls, part):
        # A short grace period lets a freshly severed wing clear the core.
        samples = set()
        for a, b in part.lines:
            n = ceil(a.distance_to(b) / 6) or 1
            samples.update(tuple(a.lerp(b, i/n)) for i in range(n+1))
        radius = max(V(p).length() for p in samples) + SCRAP_RADIUS
        spin = max(-12., min(12., part.spin))
        return cls(part.center, part.velocity, radius, spin, grace=.62,
                   lines=part.lines, samples=list(map(V, sorted(samples))))

    def circles(self):
        if self.samples:
            for p in self.samples:
                yield self.pos + p.rotate_rad(self.angle), SCRAP_RADIUS
        else:
            yield self.pos, self.radius

    def move(self):
        self.grace = max(0., self.grace-STEP)
        self.flash = max(0., self.flash-STEP)
        self.angle += STEP*self.spin
        self.pos += self.vel*STEP
        self.confine()

    def confine(self):
        r = self.radius
        if self.pos.x < FIELD.left+r:
            self.pos.x = FIELD.left+r
            self.vel.x = abs(self.vel.x)
        if self.pos.x > FIELD.right-r:
            self.pos.x = FIELD.right-r
            self.vel.x = -abs(self.vel.x)
        if self.pos.y < FIELD.top+r:
            self.pos.y = FIELD.top+r
            self.vel.y = abs(self.vel.y)
        if self.pos.y > FIELD.bottom-r:
            self.pos.y = FIELD.bottom-r
            self.vel.y = -abs(self.vel.y)


def ricochet(a, b):
    """Frictionless, elastic contact. Wreckage can also exchange spin."""
    if a.pos.distance_squared_to(b.pos) >= (a.radius+b.radius)**2:
        return
    # Only use the bounding circle for rejection. A rock can fly through
    # a hole in a broken frame just as it can through a live one.
    contact = None
    depth = 0.
    other = list(b.circles())
    for p, r in a.circles():
        for q, s in other:
            overlap = r+s-p.distance_to(q)
            if overlap > depth:
                depth, contact = overlap, (p, q)
    if not contact:
        return
    p, q = contact
    n = q-p
    if n.length_squared() < 1e-10:
        n = a.vel-b.vel
    n = n.normalize() if n.length_squared() > 1e-10 else V(1, 0)
    la, lb = (p-a.pos).cross(n), (q-b.pos).cross(n)
    closing = (a.vel-b.vel).dot(n) + la*a.spin - lb*b.spin
    inv_mass = a.inv_mass+b.inv_mass
    a.pos -= n*(depth*a.inv_mass/inv_mass)
    b.pos += n*(depth*b.inv_mass/inv_mass)
    if closing > 0:
        impulse = 2*closing/(inv_mass + la*la*a.inv_inertia + lb*lb*b.inv_inertia)
        a.vel -= n*(impulse*a.inv_mass)
        b.vel += n*(impulse*b.inv_mass)
        a.spin -= la*impulse*a.inv_inertia
        b.spin += lb*impulse*b.inv_inertia
        if closing > 40:
            a.flash = b.flash = .055
    a.confine()
    b.confine()


@dataclass
class Event:
    name: str
    pos: V = field(default_factory=V)
    vector: V = field(default_factory=V)
    power: float = 1.
    target: Hostile | None = None


class Arena:
    def __init__(self, design, practice=False, seed=None):
        self.rng = Random(seed)
        self.design = design.copy()
        self.practice = practice
        self.ship = Ship(design, FIELD.center)
        self.enemies = []
        self.incoming = []
        self.events = []
        self.wave = self.kills = self.broken = self.score = 0
        self.peak_spin = self.time = self.cool = self.reload = 0.
        self.warning = self.intermission = 0.
        self.dead = False
        self.throttle = self.turn = 0
        self.cause = ''
        if not practice:
            self.spawn(1)

    def spawn(self, count):
        if self.incoming:
            return
        self.wave += 1
        self.warning = WARNING
        self.events.append(Event('wave'))
        for i in range(count):
            for _ in range(80):
                pos = V(self.rng.randint(FIELD.left+60, FIELD.right-60),
                        self.rng.randint(FIELD.top+60, FIELD.bottom-60))
                if (pos.distance_to(self.ship.position) > 260
                        and all(pos.distance_to(e.pos) > 90 for e in self.incoming)):
                    break
            speed = self.rng.uniform(132, 167) + min(self.wave-1, 15)*8
            # One rock approaches the pilot's present location. After launch
            # all motion is ballistic, including specular wall reflections.
            heading = (self.ship.position - pos).normalize() if pos != self.ship.position else V(0, 1)
            heading.rotate_ip(self.rng.uniform(-4, 4) if i == 0 else self.rng.uniform(-85, 85))
            self.incoming.append(Hostile.rock(pos, heading*speed, self.rng))

    def _waves(self):
        if self.incoming:
            self.warning -= STEP
            if self.warning <= 0:
                for obj in self.incoming:
                    if obj.pos.distance_to(self.ship.position) < 115*HULL_SCALE:
                        obj.grace = .75
                    self.events.append(Event('arrival', obj.pos.copy()))
                self.enemies.extend(self.incoming)
                self.incoming.clear()
        # Extra wreckage created during a lull pauses the countdown without
        # paying out the same wave bonus twice.
        if self.practice or self.enemies or self.incoming:
            return
        if self.intermission == 0:
            self.intermission = 1.6
            self.score += self.wave*WAVE_BONUS
            self.events.append(Event('clear'))
        else:
            self.intermission -= STEP
            if self.intermission <= 0:
                self.intermission = 0.
                if self.wave % 3 == 0:
                    self.ship = Ship(self.design, FIELD.center)
                    self.events.append(Event('repair', self.ship.position))
                self.spawn(self.wave+1)

    def _walls(self):
        # Move the entire assembly over the boundary together. A wall bounce
        # should redirect the run, not silently destroy the player's ship.
        s = self.ship
        for axis, (x, v, start, end) in enumerate(((s.x, s.vx, FIELD.left, FIELD.right),
                                                  (s.y, s.vy, FIELD.top, FIELD.bottom))):
            extents = x[0] + (x-x[0])*HULL_SCALE
            lo, hi = extents.argmin(), extents.argmax()
            low = start - min(extents[lo]-BEAM_RADIUS, x[0]-CORE_RADIUS)
            high = max(extents[hi]+BEAM_RADIUS, x[0]+CORE_RADIUS) - end
            if low <= 0 and high <= 0:
                continue
            x += max(0., low) - max(0., high)
            speed = s.weights @ v
            if (speed < 0 and low > 0) or (speed > 0 and high > 0):
                v -= 1.82*speed
                if abs(speed) > 24:
                    normal = V()
                    normal[axis] = 1 if low > 0 else -1
                    tip = lo if low > 0 else hi
                    core_first = abs(extents[tip]-extents[0]) < CORE_RADIUS-BEAM_RADIUS
                    contact = hull_points(s)[0 if core_first else tip]
                    contact[axis] = start if low > 0 else end
                    self.events.append(Event('bounce', contact, normal, min(1., abs(speed)/280)))

    def _break(self):
        cracks, parts = self.ship.fracture()
        if not cracks:
            return
        core = self.ship.position
        for a, b in cracks:
            p = core + ((a+b)*.5-core)*HULL_SCALE
            self.events.append(Event('snap', p, (b-a)*HULL_SCALE))
        self.broken += len(cracks)
        for part in parts:
            part.center = core + (part.center-core)*HULL_SCALE
            part.lines = [(a*HULL_SCALE, b*HULL_SCALE) for a, b in part.lines]
            obj = Hostile.scrap(part)
            if obj.vel.length() < 80:
                outward = obj.pos-self.ship.position
                if outward.length() < 1:
                    outward = self.ship.forward
                obj.vel += outward.normalize()*105
            obj.vel.clamp_magnitude_ip(480)
            self.enemies.append(obj)
            self.events.append(Event('shed', obj.pos.copy()))

    def _collide(self, obj, points):
        s = self.ship
        # Check the core independently, including on a stripped-down craft.
        circles = list(obj.circles())
        for p, r in circles:
            if points[0].distance_squared_to(p) <= (r + CORE_RADIUS)**2:
                self.dead = True
                self.cause = 'Debris strike' if obj.lines else 'Direct hit'
                self.events.append(Event('death', points[0], obj.vel.copy()))
                return

        best = 0.
        contact = None
        for p, r in circles:
            for a, b in s.edges:
                q, t = closest(p, points[a], points[b])
                depth = r + BEAM_RADIUS - p.distance_to(q)
                if depth > best:
                    best = depth
                    contact = p, q, a, b, t
        if not contact:
            return
        p, q, a, b, t = contact
        normal = p-q
        normal = normal.normalize() if normal.length_squared() > 1e-6 else V(0, 1)
        obj.pos += normal * best
        va, vb = V(s.vx[a], s.vy[a]), V(s.vx[b], s.vy[b])
        arm = p-obj.pos
        # The zoom changes where the hit lands, but the impulse still acts
        # on the original beam, at the same fraction along its length.
        speed = (va.lerp(vb, t) - obj.vel - V(-arm.y, arm.x)*obj.spin).dot(normal)
        if speed <= 0:
            return
        weight = (1-t)**2/s.mass[a] + t*t/s.mass[b]
        inv_mass, inv_inertia = obj.inv_mass, obj.inv_inertia
        lever = arm.cross(normal)
        impulse = 1.74 * speed / (weight + inv_mass + lever**2 * inv_inertia)
        obj.vel += normal * (impulse * inv_mass)
        obj.vel.clamp_magnitude_ip(550)
        obj.spin += lever * impulse * inv_inertia
        for i, share in ((a, 1-t), (b, t)):
            dv = normal * (share * impulse/s.mass[i])
            s.vx[i] -= dv.x
            s.vy[i] -= dv.y
        if speed > 38:
            obj.flash = .10
            self.events.append(Event('impact', q, normal, min(speed/200, 2.)))

    def sights(self):
        """Visible aim corridors and firing share this exact target test."""
        ship = self.ship
        nodes = hull_points(ship)
        f = ship.forward
        for index in ship.emitters or [0]:
            origin = nodes[index]
            lateral = (origin-nodes[0]).cross(f)
            far = origin + f*1800
            target = None
            hit = None
            distance = 1800.
            for obj in self.enemies:
                offset = obj.pos - origin
                ahead = offset.dot(f)
                if ahead < -obj.radius or abs(offset.cross(f)) > obj.radius+52:
                    continue
                for p, r in obj.circles():
                    d = p-origin
                    along = d.dot(f)
                    # A little magnetism prevents a dead zone between parallel
                    # beams and makes tiny fragments possible to hit at speed.
                    width = 16 + min(along*.055, 32)
                    # Keep the original aiming margin inside a wide pair of
                    # emitters without widening the outside of the volley.
                    if lateral * d.cross(f) < 0:
                        width += abs(lateral)*(1-1/HULL_SCALE)
                    if 0 < along < distance and abs(d.cross(f)) <= r+width:
                        target, distance, hit = obj, along, p
            yield origin, hit if target else V(FIELD.clipline(origin, far)[1]), target

    def _fire(self):
        self.cool = self.reload = RECHARGE if self.ship.emitters else BACKUP
        destroyed = set()
        for origin, end, target in self.sights():
            self.events.append(Event('beam', origin, end))
            if target and target not in destroyed:
                self.events.append(Event('kill', target.pos.copy(), target.vel.copy(),
                                         target.radius, target))
                self.score += target.points
                self.kills += 1
                destroyed.add(target)
        self.enemies = [obj for obj in self.enemies if obj not in destroyed]

    def step(self, thrust=0, turn=0, firing=False):
        if self.dead:
            return
        self.turn, self.throttle = turn, thrust
        self.time += STEP
        self.cool = max(0., self.cool-STEP)
        self.ship.step(thrust, turn)
        self._break()
        self._walls()
        self.peak_spin = max(self.peak_spin, abs(self.ship.omega[0]))
        for obj in self.enemies:
            obj.move()
        for a, b in combinations(self.enemies, 2):
            ricochet(a, b)
        if firing and self.cool == 0:
            self._fire()

        points = hull_points(self.ship)
        bound = max(p.distance_to(points[0]) for p in points)+CORE_RADIUS
        for obj in self.enemies:
            if not obj.grace and obj.pos.distance_to(points[0]) <= obj.radius + bound:
                self._collide(obj, points)
                if self.dead:
                    return
        self._waves()
