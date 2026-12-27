"""The original score. One stereo beat is synthesized ahead of playback.

The yard counts at 84 BPM. The race counts twice as fast, using the same
F# minor motif. Patterns are in sixteenths of the current four-beat bar.
"""
from functools import lru_cache
from math import tau

import numpy as np

RATE = 44100
BEAT = RATE * 60 // 168
# Sub-bass root followed by the upper chord voicing, in MIDI note numbers.
CHORDS = {
    'F#m': (30, 54, 57, 61, 68),
    'D':   (26, 50, 57, 61, 66),
    'A':   (33, 52, 57, 61, 71),
    'E':   (28, 52, 56, 59, 66),
    'Bm':  (35, 54, 59, 62, 69),
    'C#m': (37, 52, 56, 61, 71),
}
YARD = ('D', 'E', 'F#m', 'A', 'D', 'Bm', 'F#m', 'E')
RACE = ('F#m', 'D', 'A', 'E', 'F#m', 'D', 'Bm', 'C#m')
# (onset, pitch, length). The responses leave room for the echoes.
HOOK = {
    'F#m': ((0, 73, 5), (6, 69, 2), (9, 71, 2), (12, 73, 3)),
    'D':   ((0, 76, 3), (3, 73, 4), (8, 69, 3), (12, 66, 3)),
    'A':   ((2, 69, 2), (4, 73, 3), (7, 76, 4), (12, 78, 3)),
    'E':   ((0, 76, 5), (6, 71, 3), (11, 68, 2), (14, 69, 2)),
    'Bm':  ((0, 74, 4), (6, 71, 2), (10, 74, 2), (12, 78, 3)),
    'C#m': ((0, 76, 4), (6, 73, 3), (10, 71, 2), (13, 68, 2)),
}


def _time(seconds):
    return np.arange(round(RATE*seconds), dtype=np.float32) / RATE


def _noise(t, low, high, seed):
    """Band-limited noise with gently rolled edges."""
    x = np.random.default_rng(seed).standard_normal(len(t), dtype=np.float32)
    f = np.fft.rfftfreq(len(x), 1/RATE)
    shape = (1 - np.exp(-(f/low)**2)) * np.exp(-(f/high)**2)
    x = np.fft.irfft(np.fft.rfft(x)*shape, len(t)).astype('f')
    return x / x.std()


def _sweep(t, body, drop, speed):
    return np.sin(tau*(body*t + (drop/speed)*(1-np.exp(-speed*t))))


@lru_cache(None)
def _drum(name):
    if name == 'kick':
        t = _time(.34)
        body = _sweep(t, 48, 132, 34)*np.exp(-12*t)
        knock = _sweep(t, 127, 710, 234)*np.exp(-68*t)
        x = np.tanh(1.9*body + .94*knock + .31*_noise(t, 1800, 7900, 11)*np.exp(-360*t))
    elif name in ('snare', 'ghost'):
        t = _time(.36)
        pitch = 203 if name == 'snare' else 253
        body = _sweep(t, pitch, 162, 67)*np.exp(-19*t)
        wires = _noise(t, 870, 11500, 12)*np.exp(-14*t)
        # Slightly staggered stick/clap transients above a resonant shell.
        clap = _noise(t, 380, 4200, 13) * np.exp(-21*t)
        clap *= .44 + .85*(np.sin(tau*92*t) > 0)
        x = np.tanh(1.28*body + .65*wires + .58*clap)
        if name == 'ghost':
            x *= np.exp(-14*t)
    elif name == 'rim':
        t = _time(.15)
        x = (.36*_noise(t, 500, 8000, 14) + np.sin(tau*795*t)
             + .65*np.sin(tau*1270*t))*np.exp(-46*t)
    else:
        duration, decay, seed = {
            'hat': (.11, 58, 15), 'open': (.39, 12, 16),
            'shake': (.16, 32, 17), 'crash': (1.86, 3, 18),
            'rise': (4*BEAT/RATE, 2.8, 19)
        }[name]
        t = _time(duration)
        x = _noise(t, 5300, 15500, seed)
        x += .24*np.sin(tau*4289*t)*np.sin(3.3*np.sin(tau*3511*t))
        x *= np.exp(-decay*t)
        if name == 'shake':
            x *= np.minimum(1, t*85)
        if name == 'rise':
            x = x[::-1].copy()
    x *= np.minimum(t*2600, 1)*np.minimum((t[-1]-t)*130, 1)
    return x


@lru_cache(maxsize=112)
def _voice(name, note):
    """Synthesize one pitch, then gate and pan it separately for each note."""
    hz = 440 * 2**((note-69)/12)
    length, attack = {
        'glass': (2.6, .008), 'pad': (3.7, .36), 'round': (2.6, .020),
        'drive': (.92, .004), 'pluck': (.60, .002), 'lead': (1.22, .014),
    }[name]
    t = _time(length)
    p = tau*hz*t
    if name == 'glass':
        # Tines ringing against a softer, detuned fundamental.
        mod = np.sin(2.005*p)*(.16 + 1.22*np.exp(-13*t))
        x = np.sin(p+mod) + .33*np.sin(.998*p+.7*mod) + .12*np.sin(3.001*p)*np.exp(-5*t)
        x *= np.exp(-1.92*t)
    elif name == 'pad':
        x = (.64*np.sin(p + .42*np.sin(tau*.39*t)) + .41*np.sin(.996*p)
             + .32*np.sin(1.005*p) + .24*np.sin(2.003*p) + .11*np.sin(2.992*p))
        x *= .85 + .15*np.sin(4*t+note)
    elif name == 'round':
        x = np.tanh(1.26*np.sin(p) + .39*np.sin(2*p) + .12*np.sin(3*p))
    elif name == 'drive':
        # Clean sub under a pair of phase-modulated, beating mid-bass voices.
        mod = (1.23 + .79*np.cos(23*t) + 1.23*np.exp(-25*t))*np.sin(2*p)
        growl = np.sin(2.01*p+mod) + np.sin(1.986*p+mod*.76)
        x = .84*np.sin(p) + .53*np.tanh(1.8*growl + .55*np.sin(3*p))
    elif name == 'pluck':
        x = np.sin(p+1.5*np.exp(-18*t)*np.sin(2*p)) + .46*np.sin(2.004*p)
        x *= np.exp(-8*t)
    else:
        # A short scoop and delayed vibrato, with detuned saw harmonics.
        phase = p - .012*hz*(1-np.exp(-47*t)) + .19*np.sin(32*t)*np.minimum(t*4, 1)
        x = np.zeros_like(t)
        for partial in range(1, 10):
            ph = phase*partial
            x += (np.sin(ph) + .68*np.sin(ph*1.005) + .63*np.sin(ph*.996))/partial
        x = np.tanh(.64*x)*(.82+.18*np.exp(-14*t))
    return x*np.minimum(1, t/attack)*np.minimum(1, (t[-1]-t)*12)


@lru_cache(maxsize=1)
def _room():
    """Stereo early reflections and a short, dark, diffuse tail."""
    t = _time(.95)
    ir = np.array([_noise(t, 180, 5200, seed) for seed in (220, 221)])
    ir *= (t > .026)*np.exp(-5.2*t)
    ir /= np.linalg.norm(ir, axis=1)[:, None]
    return np.fft.rfft(ir, 65536)


class Score:
    """Render beat-sized blocks with a rolling buffer for tails across beats."""

    def __init__(self, yard=False):
        self.yard = yard
        self.beat = 0
        self.step = BEAT / (2 if yard else 4)
        self.notes = np.zeros((12*BEAT, 2), dtype='f')
        self.drums = np.zeros_like(self.notes)
        self.room = np.zeros((65536, 2), dtype='f')
        self.duck = np.ones(2*BEAT, dtype='f')
        t = _time(BEAT/RATE)
        # Ease into the kick over 5 ms. An instant gain change on a ringing
        # chord would click at the start of the beat.
        self.pump = 1-(.24 if yard else .71)*np.minimum(t*200, 1)*np.exp(-14*t)

    def _offset(self, step):
        return round(step*self.step) - self.at

    @staticmethod
    def _mix(bus, offset, samples, gain, pan):
        part = bus[offset:offset+len(samples)]
        part[:, 0] += samples*(gain*(1-pan))
        part[:, 1] += samples*(gain*(1+pan))

    def hit(self, drum, step, gain, pan=0.):
        at = self._offset(step)
        if not 0 <= at < BEAT:
            return
        self._mix(self.drums, at, _drum(drum), gain, pan)
        if drum == 'kick':
            self.duck[at:at+BEAT] *= self.pump

    def play(self, voice, note, step, length, gain, pan=0., echo=0.):
        at = self._offset(step)
        if not 0 <= at < BEAT:
            return
        samples = _voice(voice, note)
        gate = round(self.step*length)
        if gate < len(samples):
            release = {'pad': .46, 'round': .09, 'drive': .026, 'lead': .066}.get(voice, .14)
            samples = samples[:gate+round(RATE*release)].copy()
            samples[gate:] *= np.linspace(1, 0, len(samples)-gate, dtype='f')
        self._mix(self.notes, at, samples, gain, pan)
        if echo:
            for tap, side in ((1, .64), (2, -.64), (3, .36)):
                delay = round(3*self.step*tap)
                self._mix(self.notes, at+delay, samples, gain*echo**tap, side)

    def _chord(self, chord, duration, volume):
        for note, pan in zip(chord[1:], (-.53, .36, -.23, .57)):
            self.play('pad', note, 0, duration, volume, pan)

    def _yard(self, bar):
        name = YARD[bar % 8]
        chord = CHORDS[name]
        self._chord(chord, 15.4, .115)
        self.play('round', chord[0]+12, 0, 11, .225)
        self.play('round', chord[0]+19, 12, 3, .117)
        # A gently staggered fingerpicked figure in the left hand.
        for i, step in enumerate((0, 3.06, 6, 8.05, 11, 14.04)):
            n = chord[(1, 2, 3, 2, 4, 3)[i]]
            self.play('glass', n, step, 5, .13 if i%3 else .18, -.24+i*.06, .23)
        if bar % 4 != 3:
            for step, key, length in HOOK[name]:
                if bar % 16 < 8 and step > 7:
                    continue
                self.play('glass', key, step+.06, length+1, .13, .16, .31)
        elif bar % 8 == 7:
            for i, note in enumerate((71, 68, 64, 66)):
                self.play('glass', note, 2+3*i, 4, .115, .2, .34)
        for step in (0, 6, 10):
            self.hit('kick', step, .107 if step == 0 else .053)
        self.hit('rim', 8, .048, -.17)
        for step in (2.07, 6.04, 10.08, 14.07):
            self.hit('shake', step, .031, .3)

    def _breakbeat(self, bar, wave):
        # Switch from half time to a rolling two-step, then slice the last
        # beat into ghost notes, flams and alternating turnaround fills.
        kicks = (0, 6, 11) if wave < 6 else (0, 10)
        if wave >= 8:
            kicks = ((0, 10), (0, 7, 10), (0, 3, 10), (0, 6, 10))[bar%4]
        for step in kicks:
            self.hit('kick', step, .82 if step in (0, 10) else .59)
        for step in ((8,) if wave < 6 else (4, 12)):
            self.hit('snare', step, .56)
            self.hit('rim', step+.10, .16, -.22)
        for step in range(0, 16, 2 if wave >= 2 else 4):
            self.hit('hat', step+.025, .12 if step%4 else .065, .22)
        if wave >= 3:
            self.hit('open', 6, .071, -.31)
            self.hit('open', 14, .093, -.31)
        if wave >= 5:
            self.hit('ghost', 15.05 if bar%2 else 13.08, .14, .25)
        if wave >= 7:
            for step in (1, 5, 9, 11, 13, 15):
                self.hit('shake', step+.09, .077 if step%4 == 1 else .051, -.38)
        if wave >= 9:
            for step in (3.07, 7.04, 9.06):
                self.hit('ghost', step, .20 if step > 7 else .118, .16)
            self.hit('open', 2, .07, .22)
        if wave >= 10:
            for step in ((1.09, 8, 14), (2, 8, 13.06), (5.07, 8, 14), (2, 8, 11))[bar%4]:
                self.hit('rim', step, .128, -.28)
            if bar%4 == 3:
                for step, gain in ((12.84, .24), (13.54, .17), (14, .35), (15, .28), (15.5, .19)):
                    self.hit('ghost', step, gain, (step-14)*.3)
            elif bar%2:
                self.hit('kick', 14, .50)
                self.hit('ghost', 15.51, .122)
        if bar%8 == 0:
            self.hit('crash', 0, .112, .13)
        if wave >= 4 and bar%8 == 7:
            self.hit('rise', 0, .126, -.17)

    def _race(self, bar, wave):
        name = RACE[(bar//2)%8]
        chord = CHORDS[name]
        root = chord[0]
        self._breakbeat(bar, wave)
        self._chord(chord, 15, .086)
        if wave < 4:
            pattern = [(0, 5, 0), (6, 4, 0), (11, 3, 7), (14, 2, 0)]
        elif bar%2:
            pattern = [(0, 3, 0), (3, 3, 12), (6, 4, 0), (10, 3, 0), (13, 3, 7)]
        else:
            pattern = [(0, 6, 0), (6, 2, 7), (8, 2, 12), (10, 5, 0)]
        for step, length, interval in pattern:
            voice = 'drive' if wave >= 4 else 'round'
            self.play(voice, root+interval, step, length-.22, .41 if not interval else .35)
        # Offbeat ostinato and a contrasting upper voice.
        for i, step in enumerate((0, 3, 6, 10, 12, 14)):
            key = chord[(2, 3, 4, 3, 2, 3)[i]]
            self.play('pluck', key, step, 2.2, .21, .25*(-1)**i, .26)
        if wave >= 2:
            for i, step in enumerate((2, 5, 9, 13)):
                self.play('pluck', chord[i+1]+12, step, 1, .086, -.4, .24)
        if wave >= 5 and (bar%2 == 0 or wave >= 8):
            for step, key, length in HOOK[name]:
                if bar%2:
                    if step < 6:
                        continue
                    key = chord[3]+12 if step < 10 else chord[2]+12
                self.play('lead', key, step, length-.36, .206, .05, .34)
                if wave >= 10:
                    self.play('lead', key-12, step+.045, length-.5, .103, -.28)
        if wave >= 7 and bar%4 in (1, 3):
            for step in (2, 6, 10, 14):
                for key in chord[1:4]:
                    self.play('pluck', key, step, 1, .092, .28)

    def render(self, wave=1):
        """Return contiguous signed 16-bit stereo at the mixer rate."""
        bar, beat = divmod(self.beat, 8 if self.yard else 4)
        self.at = beat*BEAT
        if self.yard:
            self._yard(bar)
        else:
            self._race(bar, min(wave, 10))

        # Reverb by convolution with stereo room responses. Carry the tail
        # across block boundaries, as with notes, percussion and sidechain.
        dry = self.notes[:BEAT]
        drums = self.drums[:BEAT]
        send = (dry+.18*drums).mean(axis=1)
        self.room += np.fft.irfft(_room()*np.fft.rfft(send, 65536), axis=1).T
        mix = (dry+.24*self.room[:BEAT])*self.duck[:BEAT, None] + drums
        pcm = (np.tanh(mix*(1.6 if self.yard else 1.32))*24500).astype(np.int16)
        for bus in (self.notes, self.drums, self.room, self.duck):
            bus[:-BEAT] = bus[BEAT:]
            bus[-BEAT:] = 1 if bus is self.duck else 0
        self.beat += 1
        return pcm
