import unittest
from itertools import combinations

import numpy as np
from pygame import Vector2 as V

from yieldpoint.arena import Arena, BACKUP, BEAM_RADIUS, FIELD, Hostile, WARNING, hull_points, ricochet
from yieldpoint.design import BASTION, BUDGET, CORE, DART, Design, MANTA, PRESETS, edge
from yieldpoint.physics import Debris, Ship, STEP, YIELD_FORCE


class Construction(unittest.TestCase):
    def test_blueprints(self):
        for name, d in PRESETS.items():
            with self.subTest(name=name):
                self.assertLessEqual(d.cost, BUDGET)
                self.assertEqual(bool(d.error()), name == 'Custom')
                self.assertTrue(d.emitters <= d.nodes - {CORE})
        self.assertEqual([d.slots for d in (DART, MANTA, BASTION)], [1, 2, 3])
        self.assertEqual([d.core_count for d in (DART, MANTA, BASTION)], [6, 6, 6])

    def test_core_limit_counts_final_segments(self):
        d = MANTA.copy()
        self.assertFalse(d.add(CORE, (3, 0)))
        self.assertEqual(d, MANTA)
        # Extending a spoke and splitting another both keep the same six roots.
        self.assertTrue(d.add(CORE, (4, -2)))
        self.assertTrue(d.add(CORE, (0, -1)))
        self.assertEqual(d.core_count, 6)
        self.assertIn(edge((0, -1), (0, -2)), d.bars)

    def test_core_limit_rejects_whole_mirrored_or_crossing_edit(self):
        d = MANTA.copy()
        d.remove(edge(CORE, (0, -2)))
        before = d.copy()
        self.assertFalse(d.add(CORE, (3, 0), mirror=True))
        self.assertFalse(d.add((-3, 0), (3, 0)))
        self.assertEqual(d, before)
        self.assertTrue(d.add(CORE, (3, 0)))
        self.assertEqual(d.core_count, 6)

    def test_split_and_overlap_do_not_duplicate_material(self):
        d = Design()
        d.add((-3, 0), (3, 0))
        d.add((2, 0), (2, 1))
        d.add((1, 0), (3, 0))
        self.assertEqual(d.cost, 7)
        self.assertEqual(len(d.bars), 5)
        self.assertFalse(d.loose)

    def test_disconnected_frames_cannot_fly(self):
        d = Design()
        d.add((2, 0), (3, 0))
        self.assertTrue(d.error())
        d.add(CORE, (2, 0))
        self.assertFalse(d.error())

    def test_mirrored_edit_over_budget_is_atomic(self):
        d = BASTION.copy()
        self.assertFalse(d.add((-9, 5), (8, -4), True))
        self.assertEqual(d, BASTION)

    def test_mirrored_mounts_and_removal(self):
        d = MANTA.copy()
        d.emitters.clear()
        self.assertTrue(d.toggle((4, 0), True))
        self.assertFalse(d.toggle((6, 2)))
        self.assertEqual(d, MANTA)
        d.remove(edge((4, 0), (6, 2)), True)
        self.assertNotIn(edge((-4, 0), (-6, 2)), d.bars)


class Dynamics(unittest.TestCase):
    def test_only_direct_connections_are_reinforced_after_fracture(self):
        d = Design()
        d.add((-2, 0), (4, 0))
        d.add(CORE, (2, 0))
        s = Ship(d)
        np.testing.assert_allclose(s.yield_force / YIELD_FORCE, [2, 2, 1])
        s.load[0] = 1.1
        s.fracture()
        np.testing.assert_allclose(s.yield_force / YIELD_FORCE, [2, 1])

    def test_damaged_manta_can_tap_turn_without_shedding_hull(self):
        spokes = {e for e in MANTA.bars if CORE in e}
        for pair in combinations(sorted(spokes), 2):
            with self.subTest(remaining=pair):
                d = MANTA.copy()
                d.bars -= spokes - set(pair)
                s = Ship(d)
                for i in range(32):
                    s.step(0, int(i < 12))  # 100 ms steering input, then coast
                    s.fracture()
                self.assertGreater(len(s.edges), len(d.bars) // 2)

    def test_coast_reverse_and_drag(self):
        ship = Ship(MANTA)
        for _ in range(120):
            ship.step(1, 0)
        speed = -(ship.weights @ ship.vy)
        self.assertGreater(speed, 100)
        self.assertLess(ship.stress, 1)
        for _ in range(60):
            ship.step(0, 0)
        self.assertTrue(0 < -(ship.weights @ ship.vy) < speed)
        for _ in range(120):
            ship.step(-1, 0)
        self.assertGreater(ship.weights @ ship.vy, 0)
        self.assertAlmostEqual(ship.theta[0], 0)

    def test_misaligned_thrust_steers(self):
        d = MANTA.copy()
        d.emitters.remove((4, 0))
        ship = Ship(d)
        for _ in range(90):
            ship.step(1, 0)
        self.assertLess(ship.theta[0], -.01)

    def test_mass_and_torque_matter(self):
        light, heavy = Ship(DART), Ship(MANTA)
        self.assertLess(light.inertia, heavy.inertia)
        for _ in range(60):
            for ship in (light, heavy):
                ship.step(0, 1)
        self.assertGreater(light.theta[0], heavy.theta[0])
        angle = heavy.theta[0]
        for _ in range(60):
            heavy.step(0, 0)
        self.assertGreater(heavy.theta[0], angle)
        self.assertLess(abs(heavy.omega[0]), 1.)

    def test_spin_sheds_live_debris(self):
        game = Arena(MANTA, practice=True)
        for _ in range(360):
            game.step(turn=1)
            if game.enemies:
                break
        self.assertTrue(game.enemies)
        self.assertGreater(game.broken, 0)
        self.assertTrue(game.enemies[0].lines)
        self.assertGreater(game.enemies[0].vel.length(), 0)
        self.assertGreater(game.enemies[0].grace, 0)

    def test_fragment_inherits_linear_and_angular_momentum(self):
        d = Design()
        d.add(CORE, (2, 0))
        d.add((2, 0), (4, 0))
        d.toggle((4, 0))
        s = Ship(d)
        s.vx[:] = 72
        s.vy[:] = s.x * 2
        s.omega[:] = 2
        s.load[0] = 1.1
        cracks, pieces = s.fracture()
        self.assertEqual((len(cracks), len(pieces)), (1, 1))
        self.assertAlmostEqual(pieces[0].spin, 2)
        self.assertAlmostEqual(pieces[0].velocity.x, 72)
        self.assertFalse(s.emitters)
        self.assertEqual(s.points(), [V()])
        s.step(1, 1)
        self.assertTrue(np.isfinite(s.position).all())

    def test_impact_transmits_load_into_armor(self):
        g = Arena(MANTA, practice=True, seed=90)
        rock = Hostile.rock(g.ship.position+(0, -90), V(0, 190), g.rng)
        g.enemies.append(rock)
        for _ in range(75):
            g.step()
        self.assertFalse(g.dead)
        self.assertGreater(g.broken, 0)
        self.assertGreater(g.ship.vy[0], 0)
        self.assertTrue(any(e.name == 'impact' for e in g.events))


class ArenaRules(unittest.TestCase):
    def test_enlarged_hull_hits_without_changing_the_ship(self):
        g = Arena(MANTA, practice=True)
        ship = g.ship
        original = ship.points()
        tip = max(hull_points(ship), key=lambda p: p.x)
        self.assertEqual(tip.x - ship.position.x, 72)
        self.assertEqual(max(p.x for p in original) - ship.position.x, 48)
        self.assertEqual([p for p, _, _ in g.sights()],
                         [ship.position + (-48, 0), ship.position + (48, 0)])
        rock = Hostile(tip+(18, 0), V(-130, 0), 16, 0)
        g.enemies.append(rock)
        g.step()
        hit, = g.events
        self.assertEqual(hit.name, 'impact')
        self.assertAlmostEqual(hit.pos.x, tip.x)
        self.assertEqual(ship.points(), original)

    def test_only_pilot_bounces_light_the_wall(self):
        g = Arena(MANTA, practice=True)
        s = g.ship
        s.x += FIELD.right - s.position.x - 72 - BEAM_RADIUS
        s.vx[:] = 120
        g.enemies.append(Hostile(V(FIELD.left+15, 200), V(-100, 0), 15, 0))
        g.step()
        event, = g.events
        self.assertEqual(event.name, 'bounce')
        self.assertEqual(event.vector, V(-1, 0))
        self.assertEqual(event.pos, V(FIELD.right, FIELD.centery+24))
        self.assertLess(s.vx[0], 0)
        self.assertEqual(g.enemies[0].vel.x, 100)
        self.assertAlmostEqual(max(p.x for p in hull_points(s)), FIELD.right-BEAM_RADIUS)

    def test_detached_wing_stays_in_place_at_the_same_scale(self):
        d = Design()
        d.add(CORE, (2, 0))
        d.add((2, 0), (4, 0))
        g = Arena(d, practice=True)
        core, joint, tip = hull_points(g.ship)
        g.ship.load[0] = 1.1
        g._break()
        wing, = g.enemies
        (a, b), = wing.lines
        self.assertEqual((wing.pos+a, wing.pos+b), (joint, tip))
        self.assertEqual(g.events[0].pos, core.lerp(joint, .5))

    def test_rocks_exchange_only_normal_speed_without_player_events(self):
        g = Arena(MANTA, practice=True)
        a = Hostile(V(200, 200), V(120, 25), 18, 1)
        b = Hostile(V(236, 200+55*STEP), V(-90, -30), 18, -1)
        g.enemies = [a, b]
        g.step()
        self.assertEqual((a.vel, b.vel), (V(-90, 25), V(120, -30)))
        self.assertAlmostEqual(a.pos.distance_to(b.pos), 36)
        self.assertFalse(g.events)
        # Already separating, even if a third object pushes them together.
        b.pos.x -= 1
        ricochet(a, b)
        self.assertEqual((a.vel, b.vel), (V(-90, 25), V(120, -30)))

    def test_scrap_contacts_exchange_spin_and_conserve_energy(self):
        wing = Hostile.scrap(Debris(V(200, 200), V(), 0., [(V(-30, 0), V(30, 0))]))
        rock = Hostile(V(224, 160), V(0, 160), 16, 0)
        ricochet(wing, rock)
        self.assertEqual(wing.vel, V())  # Inside the bound but clear of the beam.
        rock.pos.y = 179

        def energy(obj):
            return (obj.vel.length_squared()/obj.inv_mass + obj.spin**2/obj.inv_inertia)/2

        before = energy(rock)
        momentum = rock.vel / rock.inv_mass
        ricochet(wing, rock)
        self.assertGreater(wing.spin, 0)
        self.assertAlmostEqual(energy(rock) + energy(wing), before)
        self.assertEqual(rock.vel/rock.inv_mass + wing.vel/wing.inv_mass, momentum)

    def test_elastic_wall(self):
        rock = Hostile(V(FIELD.left+15, FIELD.top+17), V(-150, 30), 15, 0)
        rock.move()
        self.assertEqual(rock.vel, V(150, 30))

    def test_spawn_grace_and_core_hit(self):
        g = Arena(MANTA, seed=2)
        self.assertEqual(len(g.incoming), 1)
        self.assertFalse(g.enemies)
        for _ in range(int(WARNING/STEP)-1):
            g.step()
        self.assertFalse(g.enemies)
        obj = g.incoming[0]
        obj.pos = g.ship.position
        obj.vel = V()
        for _ in range(5):
            g.step()
        self.assertTrue(obj.grace)
        self.assertFalse(g.dead)
        obj.grace = 0
        g.step()
        self.assertTrue(g.dead)
        self.assertEqual(g.cause, 'Direct hit')

    def test_backup_and_cooldown(self):
        d = DART.copy()
        d.emitters.clear()
        game = Arena(d, practice=True, seed=1)
        for y in (-100, -170):
            game.enemies.append(Hostile.rock(game.ship.position+(0, y), V(), game.rng))
        game.step(firing=True)
        self.assertEqual(game.cool, BACKUP)
        game.step(firing=True)
        self.assertEqual(game.kills, 1)
        for _ in range(round(BACKUP/STEP)):
            game.step(firing=True)
        self.assertEqual(game.kills, 2)

    def test_single_target_only_scores_once_for_a_volley(self):
        g = Arena(MANTA, practice=True, seed=10)
        g.enemies.append(Hostile.rock(g.ship.position+(0, -200), V(), g.rng))
        self.assertTrue(all(target for _, _, target in g.sights()))
        g.step(firing=True)
        self.assertEqual(g.kills, 1)
        self.assertEqual(g.score, 150)

    def test_debris_blocks_wave_then_repair_after_three(self):
        game = Arena(MANTA, seed=12)
        game.incoming.clear()
        game.ship.load[:] = 3  # Sustained overload, even after a step of damping.
        game.step()
        self.assertTrue(game.enemies)
        self.assertFalse(game.intermission)
        for wave in (1, 2, 3):
            game.enemies.clear()
            game.incoming.clear()
            game.step()
            self.assertGreater(game.intermission, 0)
            game.intermission = STEP
            game.step()
            self.assertEqual(len(game.incoming), wave+1)
            self.assertEqual(bool(game.ship.edges), wave == 3)
        self.assertEqual(game.score, 600)
