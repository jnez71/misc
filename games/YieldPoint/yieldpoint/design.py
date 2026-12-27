"""Grid-space construction. Coordinates are in cells, with +y pointing down."""
from dataclasses import dataclass, field
from math import dist

Point = tuple[int, int]
Edge = tuple[Point, Point]
CORE = (0, 0)
MAX_CORE_BEAMS = 6
CORE_STRENGTH = 2
CELL = 8.0
BUDGET = 100
LIMITS = (9, 5)


def edge(a: Point, b: Point) -> Edge:
    return (a, b) if a < b else (b, a)


def between(p, a, b):
    return (p != a and p != b
            and (p[0]-a[0])*(b[1]-a[1]) == (p[1]-a[1])*(b[0]-a[0])
            and a < p < b)


def components(nodes, edges):
    links = {p: set() for p in nodes}
    for a, b in edges:
        links[a].add(b)
        links[b].add(a)
    while links:
        todo = [next(iter(links))]
        found = set()
        while todo:
            p = todo.pop()
            if p not in found:
                found.add(p)
                todo.extend(links.pop(p))
        yield found


@dataclass
class Design:
    bars: set[Edge] = field(default_factory=set)
    emitters: set[Point] = field(default_factory=set)

    def copy(self):
        return Design(self.bars.copy(), self.emitters.copy())

    @property
    def nodes(self):
        return {CORE} | {p for e in self.bars for p in e}

    @property
    def cost(self):
        return sum(dist(a, b) for a, b in self.bars)

    @property
    def core_count(self):
        return sum(CORE in bar for bar in self.bars)

    def limit_error(self):
        if self.core_count > MAX_CORE_BEAMS:
            return f'Only {MAX_CORE_BEAMS} beams can connect directly to the core'
        if self.cost > BUDGET + 1e-7:
            return 'Material limit reached'
        return ''

    @property
    def slots(self):
        return 1 + int(self.cost >= 40) + int(self.cost >= 75)

    @property
    def loose(self):
        return self.nodes - next(components([CORE, *sorted(self.nodes - {CORE})], self.bars))

    def with_beam(self, a, b, mirror=False):
        """Preview all splits and mirrored edges before checking either limit."""
        if a == b:
            return self.copy()
        bars = self.bars | {edge(a, b)}
        if mirror:
            bars.add(edge((-a[0], a[1]), (-b[0], b[1])))
        nodes = {p for e in bars for p in e} | {CORE}
        result = set()
        for u, v in bars:
            path = [u, *sorted(p for p in nodes if between(p, u, v)), v]
            result.update(zip(path, path[1:]))
        return Design(result, self.emitters.copy())

    def add(self, a, b, mirror=False):
        proposed = self.with_beam(a, b, mirror)
        if a == b or proposed.limit_error():
            return False
        self.bars = proposed.bars
        return True

    def remove(self, bar, mirror=False):
        self.bars.discard(bar)
        if mirror:
            a, b = bar
            self.bars.discard(edge((-a[0], a[1]), (-b[0], b[1])))
        self.emitters &= self.nodes

    def toggle(self, p, mirror=False):
        if p == CORE or p not in self.nodes:
            return False
        points = {p}
        if mirror and (-p[0], p[1]) in self.nodes:
            points.add((-p[0], p[1]))
        if p in self.emitters:
            self.emitters -= points
        elif len(self.emitters | points) <= self.slots:
            self.emitters |= points
        else:
            return False
        return True

    def error(self):
        if not self.bars:
            return 'Draw a beam from the pilot core'
        if self.loose:
            return 'Connect the orange beams to the core'
        if len(self.emitters) > self.slots:
            return 'Remove excess lasers or add more beams'
        return self.limit_error()


def preset(paths, lasers):
    ship = Design()
    for path in paths:
        for a, b in zip(path, path[1:]):
            if not ship.add(a, b, mirror=True):
                raise ValueError("Invalid preset")
    ship.emitters.update(lasers)
    return ship


# Each path is reflected through the centerline.
NOSE = (0, -4)
TAIL = (0, 2)
MANTA = preset([
    [CORE, (0, -2), NOSE, (2, -1), (4, 0), (6, 2), (3, 2), (2, 1), TAIL, CORE],
    [(0, -2), (2, -1), CORE, (2, 1), (2, -1)],
    [(2, 1), (4, 0), (3, 2)],
    [(2, 1), (1, 3), TAIL],
], [(-4, 0), (4, 0)])

DART = preset([
    [CORE, (0, -2), NOSE, (1, -1), (2, 2), (1, 1), TAIL, CORE],
    [(0, -2), (1, -1), CORE, (1, 1), (1, -1)],
], [NOSE])

BASTION = preset([
    [CORE, (0, -2), (0, -4), (2, -3), (4, -1), (4, 2), (2, 3), TAIL, CORE],
    [(0, -2), (2, -3), (2, -1), CORE, (2, 1), TAIL],
    [(0, -2), (2, -1), (4, -1), (2, 1), (4, 2)],
    [(2, -1), (2, 1), (2, 3)],
], [(-2, -3), (0, -4), (2, -3)])

PRESETS = {'Manta': MANTA, 'Dart': DART, 'Bastion': BASTION, 'Custom': Design()}
