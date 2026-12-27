"""Synthesized effects and gapless music playback, optional on silent devices."""
from concurrent.futures import ThreadPoolExecutor
from math import tau

import numpy as np
import pygame as pg

from .music import RATE, Score


def _sounds():
    rng = np.random.default_rng(73)

    def sound(samples):
        # Soft saturation leaves headroom for simultaneous events.
        pcm = (np.tanh(samples) * 14200).astype(np.int16)
        return pg.sndarray.make_sound(np.column_stack((pcm, pcm)))

    def tone(duration, start, end, decay, noise=0., gain=1.):
        t = np.arange(int(duration*RATE)) / RATE
        phase = tau*np.cumsum(end + (start-end)*np.exp(-t*6/duration))/RATE
        wave = np.sin(phase) + .21*np.sin(phase*2.03)
        if noise:
            static = rng.normal(size=t.size)
            wave += noise*np.convolve(static, np.ones(9)/3, 'same')
        envelope = np.minimum(t*550, 1)*np.exp(-t*decay)*np.minimum(1, (duration-t)*70)
        return wave*envelope*gain

    def chord(notes, gap, gain):
        step = int(gap*RATE)
        notes_audio = np.zeros(int(RATE*.58)+step*len(notes))
        for i, freq in enumerate(notes):
            sample = tone(.58, freq*1.02, freq, 8, gain=gain)
            notes_audio[i*step:i*step+sample.size] += sample
        return notes_audio

    bank = {
        'tick': tone(.10, 790, 520, 31, gain=.32),
        'build': chord([640, 960], .039, .31),
        'error': tone(.26, 185, 82, 9, gain=.48),
        'wave': chord([330, 494, 660], .105, .42),
        'clear': chord([494, 587, 740, 988], .105, .49),
        'repair': chord([392, 587, 784, 1174], .078, .41),
        'beam': tone(.34, 1470, 107, 11, .07, .62) + tone(.34, 375, 46, 22, .19, 1.1),
        'impact': (tone(.55, 112, 47, 7, .048, 1.52) +
                   tone(.55, 305, 94, 16, gain=.74)),
        'kill': tone(.63, 312, 62, 8, .95, .87) + tone(.63, 790, 185, 11, gain=.36),
        'snap': tone(.20, 1280, 342, 24, 1.1, .88),
        'alarm': tone(.17, 436, 402, 9, gain=.34),
        'death': tone(1.65, 245, 32, 3.3, .67, 1.6) + tone(1.65, 841, 54, 5, gain=.53),
        'bounce': (tone(.24, 183, 246, 17, .02, .36) +
                   tone(.24, 452, 492, 14, gain=.16)),
    }
    t = np.arange(RATE) / RATE
    hiss = np.convolve(rng.normal(size=RATE), np.ones(75)/9, 'same')
    bank['engine'] = .42*np.sin(tau*57*t) + .22*np.sin(tau*115*t) + hiss*.57
    for name, samples in bank.items():
        yield name, sound(samples)


class Audio:
    def __init__(self):
        self.enabled = self.music_enabled = False
        self.volume = self.warning = 0.
        self.level = self.duck = 0.
        self.bank = {}
        try:
            pg.mixer.init(RATE, -16, 2, 512, allowedchanges=0)
            pg.mixer.set_num_channels(20)
            pg.mixer.set_reserved(3)
            self.bank = dict(_sounds())
            self.engine = pg.mixer.Channel(0)
            self.engine.play(self.bank['engine'], loops=-1)
            self.engine.set_volume(0.)
            self.music = pg.mixer.Channel(1)
            self.tail = pg.mixer.Channel(2)
            self.enabled = self.music_enabled = True
            # NumPy renders off the game loop. All mixer calls stay on the
            # main thread, and a single worker keeps the score in beat order.
            self.synth = ThreadPoolExecutor(max_workers=1)
            self.start_music(yard=True)
        except pg.error:
            self.bank.clear()
            pg.mixer.quit()

    def close(self):
        if self.bank:
            self.synth.shutdown(cancel_futures=True)

    def toggle(self):
        if self.bank:
            self.enabled = not self.enabled
            if not self.enabled:
                for sound in self.bank.values():
                    if sound != self.bank['engine']:
                        sound.stop()
                self.engine.set_volume(0)
            self.play('tick')

    def toggle_music(self):
        if self.bank:
            self.music_enabled = not self.music_enabled
            if not self.music_enabled:
                self.level = 0.
                self.music.set_volume(0)
                self.tail.set_volume(0)

    def start_music(self, yard):
        if self.bank:
            self.score = Score(yard)
            self.pending = self.synth.submit(self.score.render)
            self.tail.stop()
            self.music, self.tail = self.tail, self.music
            self.fade = 0.

    def _stream(self, dt, wave, quiet):
        # Keep a beat queued even during hit stops. Muting changes only the
        # volume, so switching sound back on preserves the current phrase.
        if self.music.get_queue() is None:
            if self.pending is None:
                self.pending = self.synth.submit(self.score.render, wave)
            if self.pending.done() or not self.music.get_busy():
                self.music.queue(pg.sndarray.make_sound(self.pending.result()))
                self.pending = None
        target = (.16 if quiet else .36) if self.music_enabled else 0.
        self.duck = max(0., self.duck-dt)
        target *= 1-1.6*self.duck
        self.level += min(1., 9*dt)*(target-self.level)
        if self.fade < 1:
            self.fade = min(1., self.fade+dt/.25)
            self.tail.set_volume(self.level*(1-self.fade))
            if self.fade == 1:
                self.tail.stop()
        self.music.set_volume(self.level*self.fade)

    def play(self, name, power=1.):
        if not self.enabled or name not in self.bank:
            return
        sound = self.bank[name]
        if name in ('impact', 'bounce', 'snap') and sound.get_num_channels() >= 2:
            return
        channel = sound.play()
        if name == 'impact':
            self.duck = .26
        if channel and name in ('impact', 'bounce'):
            channel.set_volume(.42+.58*min(power, 1.))

    def update(self, dt, game, paused=False):
        if not self.bank:
            return
        self._stream(dt, game.wave if game else 1, paused or (game and game.dead))
        if not self.enabled:
            return
        target = 0
        if game and not game.dead and not paused:
            target = .39 if game.throttle else .14 if game.turn else 0.
            if game.ship.stress > .76 and self.warning <= 0:
                self.play('alarm')
                self.warning = .26
        self.warning -= dt
        self.volume += min(1., 12*dt)*(target-self.volume)
        self.engine.set_volume(self.volume)
