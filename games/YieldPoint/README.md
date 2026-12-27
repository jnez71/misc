# Yield Point

Build a ship, fly it into a swarm, then try to survive the return trip of your own severed wing.

Run either command from the directory containing `yieldpoint.py` and `pyproject.toml`.

With [uv](https://docs.astral.sh/uv/), the first launch sets up a local Python 3.12 environment and installs NumPy and Pygame.

```sh
uv run yieldpoint
```

With Python 3.12 and the dependencies already installed, you can run the game directly.

```sh
python yieldpoint.py
```

**Press Enter to fly the Manta.** Tap Left or Right to turn, release early to let momentum carry you, and hold Space to fire. Gold brackets mean a beam has a target. A direct hit on the white pilot core ends your run.

## Shipyard

Choose a blueprint or start with **Custom**. Each slot keeps its own edits until you close the game. Reset restores the original blueprint in that slot.

| Control | Action |
| --- | --- |
| 1 | Beam tool. Drag between grid points. |
| 2 | Laser tool. Click a joint to add or remove a forward-facing emitter. |
| 3 or right-click | Erase a beam or emitter. |
| X | Mirror edits across the vertical axis. |
| Z | Undo the last edit in this slot. |
| T | Test the design. In a test, N spawns a target, R rebuilds, and Esc returns to the shipyard. |
| Enter | Launch a scored run. |
| H | Open the flight manual. |

A beam costs its length in grid cells. Spend up to 100 units. You get one laser mount initially, a second at 40 units and a third at 75. Build a connected path to the core from every joint. Crossings only connect where there's a joint. Start or end a new beam on an existing beam to split it at a grid point.

**Up to six beams can connect directly to the core.** The shipyard marks them with thick violet lines. They withstand 2× the usual load before breaking, with the same cost, mass and stiffness as ordinary beams. Only the segment from the core to the first joint gets this reinforcement. A line through the core uses two connections. If a mirrored edit would exceed six, neither side is added.

Try the **Dart** for tight turns or **Bastion** for armor. Add triangles to spread loads. A wide hull can intercept a rock before it hits the core, but mass far from the center increases inertia. An asymmetric build can turn under straight thrust.

## Arena

| Control | Action |
| --- | --- |
| Up / Down or W / S | Forward or reverse thrust |
| Left / Right or A / D | Turn under torque |
| Space | Fire all lasers together as they recharge |
| Esc | Pause or resume. B returns to the shipyard while paused. |
| R or Enter | Retry after a loss. Esc returns to the shipyard. |
| K | Toggle music |
| M | Toggle sound effects |
| F11 | Toggle fullscreen |

- Watch the red countdown rings. Rocks launch along the dotted lines. Rocks and loose wreckage bounce off the walls and each other, so a clear path can close quickly.
- A cyan ripple and soft ping mark your own wall bounces. A deep thump means a threat hit the hull. A sharp crack means a beam broke.
- Watch **Load** and the individual struts. Ease off as they turn amber. A long spin can pull the frame apart even in an empty arena.
- A separated piece flashes gold before it becomes dangerous. Destroy the red rocks **and** loose wreckage to advance. If all emitters detach, the core switches to a slower backup beam.
- Each wave adds a rock. Damage persists until the ship is rebuilt after every third wave.
- Earn 150 points per rock, 60 per piece of wreckage and 100 times the wave number for clearing it. The best score lasts for the session.

## How it works

The arena runs at 120 fixed ticks per second with six physics substeps per tick. Each beam contributes mass to its endpoints. Axial springs resist stretching and compression, and elastic joints transmit bending and pilot torque. Force and torque act at the core. Drag increases on rotation when the turn keys are released. The arena scales the hull, contact points and laser mounts by 1.5 around the core while keeping the solver's beam lengths, mass and inertia unchanged.

A short load filter suppresses transient spikes. When a member fails, the solver keeps simulating the component connected to the core. Detached groups become rigid hazards with inherited motion, a separation impulse for slow fragments and a brief grace period. Tiny isolated joints burn away.

The shipyard and test flights share one sky. Each scored launch or retry generates a new one. Seven scales of noise shape a curved dust band, two colors light the clouds, and a final pass scatters 3,150 stars and adds rays to the brightest ones.

The shipyard's 84 BPM theme plays continuously through test flights and rebuilds. Scored flights double the tempo. Each wave changes the arrangement on the beat, adding bass, a lead melody and increasingly busy percussion. Wave ten brings in the full breakbeat, which continues through later waves. Use **K** and **M** anywhere, or click the music and effects controls in the shipyard or pause menu.

NumPy synthesizes the instruments and mixes stereo audio one beat ahead. Pygame plays it alongside the effects. These are the only runtime dependencies. The game uses local Lato and DejaVu fonts when available, with a Pygame fallback. It can run silently if audio is unavailable.

Run the tests with the standard library test runner. The window test uses SDL's dummy video and audio drivers.

```sh
uv run --locked python -m unittest discover -s tests -v
```

## Mathematical formulation

Choose the Manta and press **T** for a test flight. First, give it a short burst of thrust and release the key. Watch the load fall while the ship keeps moving. Then rebuild with **R** and hold **Right**. Even in an empty arena, the frame can tear itself apart.

A coasting wing can follow the core without being pulled sideways. A spinning wing has to change direction continuously. Where does the force to do that come from?

### From a drawing to a mechanical system

[The shipyard](yieldpoint/design.py) turns the drawing into a graph. Joints are nodes and beams are edges. Beams exchange forces only through shared joints, so drawing one line across another leaves them mechanically independent at the crossing. Node 0 is the pilot core.

An ideal pin lets its attached beams rotate freely. If the pilot spun such a pin, no steering torque would reach the wings. Instead, picture a small flywheel at each joint with elastic sockets for the attached beams. A beam can turn relative to its socket, and the socket pushes back.

[The frame solver](yieldpoint/physics.py) gives each joint two translational degrees of freedom and one rotational degree of freedom. Its center has position $`\mathbf{x}_i`$ and velocity $`\mathbf{v}_i`$. Its sockets turn together through angle $`\theta_i`$ at angular velocity $`\omega_i`$. The ship starts at rest with all angles measured from the blueprint.

A beam of rest length $`L_e`$ and mass per unit length $`\lambda`$ contributes half its mass to each end. Add up the contributions of every beam touching node $`i`$, plus the mass of the joint itself and any laser it carries.

```math
m_i=m_{i,\mathrm{hardware}}+\frac{\lambda}{2}\sum_{e\ni i}L_e
```

Each flywheel also has a local moment of inertia $`J_i`$ that resists changes in its spin. The core has a fixed $`J_0`$. At other joints, $`J_i`$ is proportional to mass. The whole frame has mass $`M`$, center of mass $`\mathbf{X}`$, center velocity $`\mathbf{V}`$ and moment of inertia $`I`$ about that center.

```math
\begin{aligned}
M &= \sum_i m_i,\\
\mathbf{X} &= \frac{1}{M}\sum_i m_i\mathbf{x}_i,\qquad
\mathbf{V} = \frac{1}{M}\sum_i m_i\mathbf{v}_i,\\
I &= \sum_i\left(J_i+m_i\lVert\mathbf{x}_i-\mathbf{X}\rVert^2\right).
\end{aligned}
```

The two terms in $`I`$ account for spinning each flywheel about its own center and carrying it around the ship's center. This is the parallel-axis theorem. At twice the radius, a given mass contributes **four times** as much to the second term. That explains why two designs of equal mass can steer very differently.

### Separating stretch from rotation

Take one beam with ends $`a`$ and $`b`$. Write its displacement as length times direction, $`\mathbf{d}=\ell\mathbf{u}`$. Let $`\mathbf{u}^{\perp}=(-u_y,u_x)`$ be a quarter turn. The screen axes point right and down, so positive rotations appear clockwise. The planar cross product is the scalar $`\mathbf{a}\times\mathbf{b}=\mathbf{a}^{\perp}\cdot\mathbf{b}`$.

```math
\begin{aligned}
\mathbf{d} &= \mathbf{x}_b-\mathbf{x}_a,\\
\ell &= \lVert\mathbf{d}\rVert,\qquad \mathbf{u}=\mathbf{d}/\ell,\\
\mathbf{v}_b-\mathbf{v}_a
&=\dot{\ell}\,\mathbf{u}+\ell\Omega\,\mathbf{u}^{\perp}.
\end{aligned}
```

The last line comes from differentiating $`\ell\mathbf{u}`$. A dot above a symbol means its rate of change per second. The component along the beam changes its length. The perpendicular component sweeps out an arc, so dividing by the length gives the beam's angular velocity $`\Omega`$.

```math
\begin{aligned}
\dot{\ell} &= \mathbf{u}\cdot(\mathbf{v}_b-\mathbf{v}_a),\\
\Omega &= \frac{\mathbf{u}\times(\mathbf{v}_b-\mathbf{v}_a)}{\ell}.
\end{aligned}
```

The solver puts a small floor on $`\ell`$ to keep divisions finite if two joints nearly coincide. A shared velocity cancels from both equations. Flying faster in a straight line therefore adds no internal load by itself.

### How a beam carries force and torque

**Along the beam**, a spring responds to how much the beam has stretched or compressed. A damper responds to how fast its length is changing. For rest length $`L`$, axial rigidity $`K`$ and damping time $`\tau_a`$, the signed axial force is

```math
A=\frac{K}{L}\left(\ell-L+\tau_a\dot{\ell}\right).
```

Positive $`A`$ pulls the ends together. Negative $`A`$ pushes them apart. Dividing by $`L`$ makes the elastic force depend on fractional stretch. Hold two beams at the same percentage stretch and they pull equally hard, even if one is twice as long.

**At each socket**, let $`\phi`$ be the beam's rotation from its blueprint direction. The mismatch at end $`i`$ is $`\phi-\theta_i`$. With socket stiffness $`k_i`$ and damping time $`\tau_b`$, the torque exerted on that joint is

```math
T_i=k_i\left[\sin(\phi-\theta_i)+\tau_b(\Omega-\omega_i)\right].
```

For a small mismatch the sine is nearly the angle in radians, giving a torsional spring. The core has stiffer sockets to transmit the pilot's torque. The solver computes the sine directly from the blueprint direction $`\mathbf{u}_0`$ and the current direction. There is no need to keep track of how many turns the beam has made.

```math
\begin{aligned}
s &= \mathbf{u}_0\times\mathbf{u},\qquad c=\mathbf{u}_0\cdot\mathbf{u},\\
\sin(\phi-\theta_i)&=s\cos\theta_i-c\sin\theta_i.
\end{aligned}
```

**Where does the reaction torque go?** Two equal and opposite transverse forces separated by $`\ell`$ form a couple. Choose their signed strength $`S`$ so the couple balances the two socket torques.

```math
\begin{aligned}
T_a+T_b-\ell S&=0,\\
\mathbf{F}_{e,a}&=A\mathbf{u}+S\mathbf{u}^{\perp},\\
\mathbf{F}_{e,b}&=-\mathbf{F}_{e,a}.
\end{aligned}
```

The first equation gives the shear force $`S=(T_a+T_b)/\ell`$. The two end forces cancel, and their moment cancels the torque applied to the sockets. Locally, the beam can still pull one joint sideways and turn another. This is how twisting the core moves a distant wing.

### Thrust, steering and coasting

Sum the incident beam forces and socket torques at each node to get $`\mathbf{F}_i`$ and $`N_i`$. Only the core also receives pilot input. Throttle $`p`$ and steering $`q`$ each take values −1, 0 or 1. Forward and right are positive. The forward direction follows the core, starting straight up.

```math
\begin{aligned}
\mathbf{f} &= (\sin\theta_0,-\cos\theta_0),\\
\mathbf{F}_{\mathrm{pilot}}&=p\min(F_{\max},M a_{\max})\,\mathbf{f},\\
N_{\mathrm{pilot}}&=q\min(N_{\max},I\alpha_{\max}).
\end{aligned}
```

The motor has fixed force and torque limits. The other terms convert acceleration limits $`a_{\max}`$ and $`\alpha_{\max}`$ into lower force and torque limits for a light remnant. Otherwise the same motor that turned a full ship would send a bare core spinning wildly. If the thrust line misses the center of mass, thrust itself produces a turning moment $`(\mathbf{x}_0-\mathbf{X})\times\mathbf{F}_{\mathrm{pilot}}`$.

To allow a long coast and still make steering precise, split each velocity into the common motion $`\mathbf{V}`$ and the motion relative to it. Apply drag rate $`\gamma`$ to the first part and $`\beta`$ to the second. The solver increases $`\beta`$ when you release the turn key, so the ship settles into its new heading.

```math
\begin{aligned}
\dot{\mathbf{v}}_i &=
\frac{\mathbf{F}_i}{m_i}
-\gamma\mathbf{V}-\beta(\mathbf{v}_i-\mathbf{V}),\\
\dot{\omega}_i &= \frac{N_i}{J_i}-\beta\omega_i.
\end{aligned}
```

Multiply the first equation by $`m_i`$ and sum over the intact frame. Internal forces cancel in pairs. The relative velocities also cancel because $`\mathbf{V}`$ is the mass-weighted mean. Between impacts and fractures, the center of mass obeys a much simpler equation.

```math
M\dot{\mathbf{V}}=\mathbf{F}_{\mathrm{pilot}}-\gamma M\mathbf{V}.
```

Release the throttle and the solution is exponential decay. The time to halve the speed is $`\ln(2)/\gamma`$, about **2.77 seconds** with the current linear drag. You can turn to face a new direction while still drifting along the old one.

### Advancing the simulation

The equations above describe rates of change. The game takes short steps of duration $`h`$ using **semi-implicit Euler**. It evaluates forces from the current state, updates velocities, then moves the joints using those new velocities. A prime marks the next state.

```math
\begin{aligned}
\mathbf{v}_i' &= \mathbf{v}_i+h\dot{\mathbf{v}}_i,
&\omega_i' &= \omega_i+h\dot{\omega}_i,\\
\mathbf{x}_i' &= \mathbf{x}_i+h\mathbf{v}_i',
&\theta_i' &= \theta_i+h\omega_i'.
\end{aligned}
```

A stiff spring can reverse a joint's motion within one rendered frame. A long step can miss the reversal and add energy to the spring. The solver takes six short substeps per 120 Hz arena tick, so $`h=1/720`$ s, independent of rendering speed. For example, the discrete coasting solution after $`k`$ substeps is $`\mathbf{V}_k=(1-h\gamma)^k\mathbf{V}_0`$.

### Why a steady spin can break a beam

Imagine a single outer mass $`m`$ moving in a circle of radius $`r`$ on a radial beam. Even at constant angular speed $`\Omega`$, its velocity changes direction. If that beam supplies all the centripetal force, a force limit $`Y`$ gives the estimate

```math
F_{\mathrm{inward}}=mr\Omega^2,
\qquad
|\Omega|_{\mathrm{crit}}=\sqrt{\frac{Y}{mr}}.
```

Doubling spin speed quadruples the required force. Doubling beam strength buys only a factor of $`\sqrt{2}`$ in speed. In a triangular frame several beams share the load. The solver evaluates each beam directly, using the forces it just computed.

Axial and transverse forces are perpendicular. Their resultant divided by the beam's force limit gives a dimensionless load ratio $`\rho`$. A direct core connection has twice the usual limit. This reinforcement leaves the beam's mass and axial stiffness unchanged.

```math
\begin{aligned}
\rho &= \frac{\sqrt{A^2+S^2}}{Y},\\
Q' &= Q+\frac{h}{\tau_f}(\rho-Q),\\
H' &= \max\left(Q',(1-\delta h)H\right).
\end{aligned}
```

**Which load breaks a beam?** Both $`Q`$ and $`H`$ start at zero. Each substep moves $`Q`$ partway toward the instantaneous load, with response time $`\tau_f`$. This lets a brief spike subside while a sustained overload builds. At the end of the tick, all beams with $`Q\ge 1`$ break together.

**Which load do you see?** Beam color follows $`H`$, which holds a fading peak so you can see a short-lived load. The rate $`\delta`$ controls that fade. The load meter shows the largest surviving $`H`$ as a percentage capped at 100%.

### What a detached wing inherits

Remove the broken edges and find the connected components of the graph. The component containing the pilot remains flexible. Surviving joints keep their assigned masses and local inertias, including the mass originally assigned to them by failed beams. A light, isolated joint burns away. Each remaining loose component becomes one rigid threat.

Recompute $`M`$, $`\mathbf{X}`$, $`\mathbf{V}`$ and $`I`$ using only that component's nodes. Its center travels at $`\mathbf{V}`$, preserving linear momentum. Its angular momentum about the center has two sources, the motion of the joints around the center and the spin of the joints themselves.

```math
\begin{aligned}
L_{\mathrm{orb}} &= \sum_i m_i(\mathbf{x}_i-\mathbf{X})
                    \times(\mathbf{v}_i-\mathbf{V}),\\
L_{\mathrm{spin}} &= \sum_i J_i\omega_i,\\
\Omega_D &= \frac{L_{\mathrm{orb}}+L_{\mathrm{spin}}}{I}.
\end{aligned}
```

This choice of rigid spin preserves angular momentum while discarding internal vibration. The arena then nudges slow fragments away from the core, caps launch speed and spin, and grants a short grace period so the piece can clear the ship.

### Impacts and effective mass

[The arena](yieldpoint/arena.py) uses a disk for each rock, a chain of small disks along each piece of wreckage, and thick line segments for the live beams. The arena enlarges the live frame around the core by a factor $`z`$. Drawing and contact detection use the same positions $`\mathbf{P}_i`$, while the solver keeps the original lengths, masses and velocities.

```math
\mathbf{P}_i=\mathbf{x}_0+z(\mathbf{x}_i-\mathbf{x}_0)
```

A spring acts over time. A collision delivers an **impulse**, a change in momentum concentrated into one tick. For two overlapping threats, take the deepest disk overlap and point the unit normal $`\mathbf{n}`$ from the chosen disk on A toward the chosen disk on B. Separate them along that normal in proportion to their inverse masses. There is no tangential friction.

#### Why an off-center hit produces spin

A point on a spinning body moves with the center plus a contribution from rotation. For center velocity $`\mathbf{U}`$, spin $`\Omega`$ and offset $`\mathbf{r}`$ from the center to the contact, the point moves at $`\mathbf{U}+\Omega\mathbf{r}^{\perp}`$. The signed lever arm $`b`$ and normal contact speed $`u`$ are

```math
b=\mathbf{r}\times\mathbf{n},\qquad
u=\mathbf{U}\cdot\mathbf{n}+b\Omega.
```

An impulse of magnitude $`P`$ along the normal adds $`P\mathbf{n}`$ to linear momentum and $`bP`$ to angular momentum. Substituting those changes back into the contact speed gives the **effective inverse mass** $`w`$, the change in contact speed per unit impulse.

```math
\begin{aligned}
\Delta\mathbf{U}&=\frac{P}{m}\mathbf{n},\qquad
\Delta\Omega=\frac{bP}{I},\\
\Delta u&=P\left(\frac{1}{m}+\frac{b^2}{I}\right)=Pw.
\end{aligned}
```

The arena assigns a collision mass by threat type and approximates the inertia by $`I=mR^2/2`$ using the bounding radius $`R`$. On a rock the normal passes through the center, so $`b=0`$. On a severed wing the same impulse can send the tip spinning.

Apply $`-P\mathbf{n}`$ to A and $`+P\mathbf{n}`$ to B. Together these reduce the closing speed $`u_A-u_B`$ by $`P(w_A+w_B)`$. The coefficient of restitution $`\varepsilon`$ specifies the fraction of the approach speed recovered on rebound. Solving for the required impulse gives

```math
P=\frac{(1+\varepsilon)\max(0,u_A-u_B)}{w_A+w_B}.
```

The maximum prevents a second kick when the bodies are already separating. Two threats collide elastically with $`\varepsilon=1`$. For two equal-mass rocks this simply exchanges the normal components of velocity.

#### Why a hit halfway along a beam feels different

Outside the grace period, a disk touching the core ends the run. Otherwise the arena chooses the deepest overlap with a beam and moves the threat out of it. The closest point on a beam is the projection of the disk center $`\mathbf{p}`$ onto the segment from $`\mathbf{P}_a`$ to $`\mathbf{P}_b`$, clamped to its endpoints.

```math
\begin{aligned}
\mathbf{d}&=\mathbf{P}_b-\mathbf{P}_a,\\
t&=\mathrm{clip}\left(
\frac{(\mathbf{p}-\mathbf{P}_a)\cdot\mathbf{d}}
     {\mathbf{d}\cdot\mathbf{d}},0,1\right),\\
\mathbf{q}&=\mathbf{P}_a+t\mathbf{d}.
\end{aligned}
```

The solver guards against a vanishing denominator if the beam collapses. Take the beam as A and the threat as B, with the normal pointing from $`\mathbf{q}`$ toward $`\mathbf{p}`$. Interpolate the **unscaled** endpoint velocities at $`t`$, then distribute the impulse back to the nodes with the same weights.

```math
\begin{aligned}
u_A &= \left[(1-t)\mathbf{v}_a+t\mathbf{v}_b\right]\cdot\mathbf{n},\\
\Delta\mathbf{v}_a &= -\frac{(1-t)P}{m_a}\mathbf{n},\qquad
\Delta\mathbf{v}_b = -\frac{tP}{m_b}\mathbf{n},\\
w_A &= \frac{(1-t)^2}{m_a}+\frac{t^2}{m_b}.
\end{aligned}
```

The weights are squared because they enter twice, once when distributing the impulse and again when measuring the response. For equal endpoint masses $`m`$, a hit at one end sees effective mass $`m`$. A hit at the midpoint sees $`2m`$ because both ends share the blow.

Hull impacts use partial restitution. The arena also caps the outgoing threat speed. A hit changes joint velocities immediately, after the frame update. On the next tick the springs and sockets transmit that disturbance through the frame. A beam can therefore break some distance from the point of impact.

#### Why walls spare the hull

A threat reflects its normal velocity at a wall. For the ship, the arena shifts the whole frame just inside the boundary. If the center is moving into the wall, every node receives the same velocity change, with wall restitution $`\varepsilon_w`$ and inward unit normal $`\mathbf{n}`$.

```math
\Delta\mathbf{v}_i=-(1+\varepsilon_w)(\mathbf{V}\cdot\mathbf{n})\mathbf{n}
```

Subtract the changes at the two ends of any beam and the result is zero. The bounce redirects the ship while leaving every relative velocity unchanged.

The same distinction explains the Manta experiment. On a coast, the joints can travel together with almost no load. In a steady turn, a wing that looks perfectly still relative to the pilot needs a continuous inward pull. The faster you spin, the harder the beams have to pull.
