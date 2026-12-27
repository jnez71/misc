"""Deformable ships. World units are pixels, seconds and arbitrary mass units."""
from dataclasses import dataclass
from math import cos, sin

import numpy as np
from pygame import Vector2 as V

from .design import CELL, CORE, CORE_STRENGTH, Design, components

STEP = 1 / 120
SUBSTEPS = 6
DT = STEP / SUBSTEPS
MAX_THRUST = 4100.
MAX_TORQUE = 92000.
LINEAR_DRAG = .25
SPIN_DRAG = .80
COAST_SPIN_DRAG = 3.10
YIELD_FORCE = 3220


@dataclass
class Debris:
    center: V
    velocity: V
    spin: float
    lines: list[tuple[V, V]]


def closest(p, a, b):
    delta = b - a
    fraction = (p - a).dot(delta) / max(delta.length_squared(), 1e-10)
    fraction = min(1., max(0., fraction))
    return a + fraction * delta, fraction


class Ship:
    """A lumped-mass truss. Index zero always denotes the core.

    Springs carry axial load. To transmit motor torque and keep under-braced
    builds steerable, each joint also has a small flywheel and elastic sockets.
    The sockets allow bending but resist changes from the as-built angles.
    """

    def __init__(self, design: Design, origin=(0, 0)):
        nodes = [CORE, *sorted(design.nodes - {CORE})]
        ids = {p: i for i, p in enumerate(nodes)}
        self.x, self.y = np.array(nodes, float).T * CELL
        self.x += origin[0]
        self.y += origin[1]
        self.vx, self.vy, self.theta, self.omega = np.zeros((4, len(nodes)))
        self.emitters = [ids[p] for p in sorted(design.emitters)]
        self.edges = [(ids[a], ids[b]) for a, b in sorted(design.bars)]
        self.a, self.b = np.array(self.edges, int).reshape(-1, 2).T
        dx = self.x[self.b] - self.x[self.a]
        dy = self.y[self.b] - self.y[self.a]
        self.rest = np.hypot(dx, dy)
        self.rx, self.ry = dx / self.rest, dy / self.rest
        self.mass = np.full(len(nodes), .40)
        self.mass[0] = 5
        self.mass[self.emitters] += .75
        # Split each member's mass between its ends.
        for end in (self.a, self.b):
            np.add.at(self.mass, end, .08 * self.rest / CELL)
        self.moment = self.mass * 19
        self.moment[0] = 190
        self.load = np.zeros(len(self.edges))
        self.heat = self.load.copy()
        self._prepare()

    def _prepare(self):
        self.total = self.mass.sum()
        self.weights = self.mass / self.total
        self.inv_mass = 1 / self.mass
        self.k = 245000 / self.rest
        # Reinforcement changes failure load only. Index 0 stays the core
        # when fracture compacts the surviving nodes and edges.
        root = (self.a == 0) | (self.b == 0)
        self.yield_force = np.where(root, CORE_STRENGTH * YIELD_FORCE, YIELD_FORCE)
        bend = np.full(len(self.x), 27000.)
        bend[0] = 405000
        self.ka = bend[self.a]
        self.kb = bend[self.b]

    @property
    def position(self):
        return V(self.x[0], self.y[0])

    @property
    def forward(self):
        return V(sin(self.theta[0]), -cos(self.theta[0]))

    @property
    def com(self):
        return V(self.weights @ self.x, self.weights @ self.y)

    @property
    def inertia(self):
        cx, cy = self.com
        return float(self.mass @ ((self.x-cx)**2 + (self.y-cy)**2) + self.moment.sum())

    @property
    def stress(self):
        return self.heat.max(initial=0.)

    def points(self):
        return list(map(V, self.x, self.y))

    def step(self, throttle, turn):
        # Limit motor authority for tiny surviving fragments. Larger ships
        # receive the same torque regardless of their mass distribution.
        torque = turn * min(MAX_TORQUE, self.inertia * 11)
        thrust = throttle * min(MAX_THRUST, self.total * 440)
        for _ in range(SUBSTEPS):
            self._integrate(thrust, torque)

    def _integrate(self, thrust, torque):
        a, b = self.a, self.b
        n = len(self.x)
        dx = self.x[b] - self.x[a]
        dy = self.y[b] - self.y[a]
        length = np.maximum(np.sqrt(dx*dx + dy*dy), .5)
        ux, uy = dx / length, dy / length
        vx = self.vx[b] - self.vx[a]
        vy = self.vy[b] - self.vy[a]
        axial = self.k * (length - self.rest + .0023 * (vx*ux + vy*uy))

        # Sine and cosine of each beam's rotation relative to its blueprint.
        s = uy*self.rx - ux*self.ry
        c = ux*self.rx + uy*self.ry
        sn, cs = np.sin(self.theta), np.cos(self.theta)
        spin = (ux*vy - uy*vx) / length
        ta = self.ka * (s*cs[a] - c*sn[a] + .008*(spin-self.omega[a]))
        tb = self.kb * (s*cs[b] - c*sn[b] + .008*(spin-self.omega[b]))
        # Balance the socket torques with an equal and opposite force couple.
        shear = (ta + tb) / length
        fx = axial*ux - shear*uy
        fy = axial*uy + shear*ux
        mx = np.bincount(a, fx, n) - np.bincount(b, fx, n)
        my = np.bincount(a, fy, n) - np.bincount(b, fy, n)
        mt = np.bincount(a, ta, n) + np.bincount(b, tb, n)
        mx[0] += thrust * sn[0]
        my[0] -= thrust * cs[0]
        mt[0] += torque

        # Drag on motion relative to the centroid damps spin independently
        # from translation. Symplectic Euler, fixed small steps.
        drag = SPIN_DRAG if torque else COAST_SPIN_DRAG
        diff = drag - LINEAR_DRAG
        self.vx += DT*(mx*self.inv_mass - drag*self.vx + diff*(self.weights @ self.vx))
        self.vy += DT*(my*self.inv_mass - drag*self.vy + diff*(self.weights @ self.vy))
        self.omega += DT*(mt/self.moment - drag*self.omega)
        self.x += DT*self.vx
        self.y += DT*self.vy
        self.theta += DT*self.omega

        # Filter brief spikes. Keep the warning visible as load falls.
        force = np.sqrt(axial*axial + shear*shear) / self.yield_force
        self.load += (force - self.load) * (DT / .009)
        self.heat = np.maximum(self.heat * (1 - DT*4), self.load)

    def fracture(self):
        """Cull failed links, returning cracks and free bodies in world space."""
        broken = self.load >= 1
        if not broken.any():
            return [], []
        points = self.points()
        cracks = [(points[i], points[j]) for (i, j), fail in zip(self.edges, broken) if fail]
        good = [e for e, fail in zip(self.edges, broken) if not fail]
        attached, *loose = components(range(len(points)), good)
        debris = []
        for group in loose:
            if len(group) == 1 and self.mass[next(iter(group))] < .65:
                continue
            idx = sorted(group)
            m = self.mass[idx]
            w = m / m.sum()
            center = V(w @ self.x[idx], w @ self.y[idx])
            vel = V(w @ self.vx[idx], w @ self.vy[idx])
            x, y = self.x[idx]-center.x, self.y[idx]-center.y
            angular = m @ (x*self.vy[idx] - y*self.vx[idx]) + self.moment[idx] @ self.omega[idx]
            inertia = m @ (x*x + y*y) + self.moment[idx].sum()
            lines = [(points[i]-center, points[j]-center) for i, j in good if i in group]
            if not lines:
                lines = [(V(-6, 4), V(0, -6)), (V(0, -6), V(6, 4)), (V(6, 4), V(-6, 4))]
            debris.append(Debris(center, vel, angular / inertia, lines))

        idx = sorted(attached)
        ids = {old: new for new, old in enumerate(idx)}
        self.emitters = [ids[i] for i in self.emitters if i in attached]
        keep = [i for i, (u, v) in enumerate(self.edges) if not broken[i] and u in attached]
        self.edges = [(ids[self.a[i]], ids[self.b[i]]) for i in keep]
        self.a, self.b = np.array(self.edges, int).reshape(-1, 2).T
        for key in ('x', 'y', 'vx', 'vy', 'theta', 'omega', 'mass', 'moment'):
            setattr(self, key, getattr(self, key)[idx])
        for key in ('rx', 'ry', 'rest', 'load', 'heat'):
            setattr(self, key, getattr(self, key)[keep])
        self._prepare()
        return cracks, debris
