from manim_imports_ext import *
import subprocess


AUDIO_DIR = "/Users/grant/3Blue1Brown Dropbox/3Blue1Brown/videos/2026/merch_shorts/Vinyl/AudioSnippets/"


def load_audio_samples(file_path, sample_rate=44100):
    """
    Decode an audio file to a mono float array in [-1, 1] using ffmpeg.
    """
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", file_path,
        "-f", "f32le",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def get_bar_amplitudes(samples, n_bars):
    """
    Split samples into n_bars windows and return the RMS of each, normalized so the max is 1.
    """
    windows = np.array_split(samples, n_bars)
    amps = np.array([np.sqrt(np.mean(w**2)) if len(w) > 0 else 0 for w in windows])
    return amps / max(amps.max(), 1e-8)


class AnimatedWaveform(InteractiveScene):
    audio_file = os.path.join(AUDIO_DIR, "ClaritySnippet.mp3")
    sample_rate = 44100
    n_bars = 300
    waveform_width = FRAME_WIDTH - 1.0
    max_bar_height = 4.0
    min_bar_height = 0.05
    bar_stroke_width = 3
    bar_color = WHITE
    low_opacity = 0.2
    high_opacity = 1.0
    low_height = 0.1
    fade_width = 0.005  # Width of the opacity transition, as a fraction of the total duration
    play_sound = True

    def construct(self):
        # Load audio
        samples = load_audio_samples(self.audio_file, self.sample_rate)
        duration = len(samples) / self.sample_rate
        amps = get_bar_amplitudes(samples, self.n_bars)

        # Create waveform bars
        waveform = self.get_waveform(amps)
        bar_alphas = np.linspace(0, 1, self.n_bars)
        for bar in waveform:
            bar.original_height = bar.get_height()
            bar.set_height(self.low_height, stretch=True)

        # Progress tracker, from 0 to 1 over the duration of the audio
        progress = ValueTracker(0)

        def update_waveform(waveform):
            alpha = progress.get_value()
            weights = np.clip((alpha - bar_alphas) / self.fade_width + 1, 0, 1)
            for bar, weight in zip(waveform, weights):
                opacity = interpolate(self.low_opacity, self.high_opacity, weight)
                height = interpolate(self.low_height, bar.original_height, weight)
                bar.set_stroke(opacity=opacity)
                bar.set_height(height, stretch=True)

        waveform.add_updater(update_waveform)
        self.add(waveform)
        self.wait()

        # Play
        if self.play_sound:
            self.add_sound(self.audio_file)
        self.play(progress.animate.set_value(1 + self.fade_width), run_time=duration, rate_func=linear)
        self.wait()

    def get_waveform(self, amps):
        heights = self.min_bar_height + (self.max_bar_height - self.min_bar_height) * amps
        waveform = VGroup(
            Line(ORIGIN, height * UP).move_to(ORIGIN)
            for height in heights
        )
        waveform.arrange(RIGHT, buff=self.waveform_width / (len(heights) - 1))
        waveform.move_to(ORIGIN)
        waveform.set_stroke(self.bar_color, self.bar_stroke_width, opacity=self.low_opacity)
        waveform.set_flat_stroke(True)
        return waveform


class ClarityWaveform(AnimatedWaveform):
    audio_file = os.path.join(AUDIO_DIR, "ClaritySnippet.mp3")


class BasisVectorsWaveform(AnimatedWaveform):
    audio_file = os.path.join(AUDIO_DIR, "BasisVectorsSnippet.wav")


class FractalsWaveform(AnimatedWaveform):
    audio_file = os.path.join(AUDIO_DIR, "FractalsSnippet.mp3")


class NudgesWaveform(AnimatedWaveform):
    audio_file = os.path.join(AUDIO_DIR, "NudgesSnippet.wav")


class TransformersWaveform(AnimatedWaveform):
    audio_file = os.path.join(AUDIO_DIR, "TransformersSnippet.mp3")


class TrinketsWaveform(AnimatedWaveform):
    audio_file = os.path.join(AUDIO_DIR, "TrinketsSnippet.wav")


class OcclusionsWaveform(AnimatedWaveform):
    audio_file = os.path.join(AUDIO_DIR, "OcclusionsSnippet.mp3")


class ZetaWaveform(AnimatedWaveform):
    audio_file = os.path.join(AUDIO_DIR, "ZetaSnippet.wav")


def get_band_spectrogram(
    samples,
    sample_rate,
    frame_rate,
    n_bands,
    window_size=4096,
    min_freq=40,
    max_freq=16000,
    dynamic_range=40,
    headroom=0,
):
    """
    Return an array of shape (n_frames, n_bands) with values in [0, 1], giving
    the loudness of log-spaced frequency bands at each frame (frame_rate frames per second).
    Each band is normalized against its own loud moments, so all bands get to move.
    """
    hop = sample_rate / frame_rate
    n_frames = int(len(samples) / hop) + 1
    padded = np.pad(samples, (window_size // 2, window_size))
    window = np.hanning(window_size)
    segments = np.array([
        padded[int(i * hop):int(i * hop) + window_size] * window
        for i in range(n_frames)
    ])
    mags = np.abs(np.fft.rfft(segments, axis=1))
    freqs = np.fft.rfftfreq(window_size, 1 / sample_rate)

    # Group FFT bins into log-spaced bands
    edges = np.geomspace(min_freq, max_freq, n_bands + 1)
    bin_edges = np.searchsorted(freqs, edges)
    bands = np.array([
        mags[:, lo:max(hi, lo + 1)].mean(axis=1)
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:])
    ]).T

    # Convert to decibels, normalized per band
    db = 20 * np.log10(bands + 1e-8)
    ceiling = np.percentile(db, 98, axis=0)
    return np.clip((db - ceiling - headroom + dynamic_range) / dynamic_range, 0, 1)


def smooth_with_decay(values, decay):
    """
    Along axis 0, jump up immediately but fall off gradually, giving bars a punchier feel.
    """
    result = values.copy()
    for i in range(1, len(result)):
        result[i] = np.maximum(result[i], result[i - 1] * decay)
    return result


class AnimatedSpectrum(InteractiveScene):
    audio_file = os.path.join(AUDIO_DIR, "ClaritySnippet.mp3")
    sample_rate = 44100
    analysis_frame_rate = 60
    n_bars = 128
    min_freq = 40
    max_freq = 16000
    dynamic_range = 30  # In decibels
    headroom = 6  # In decibels; how far above each band's typical loud level full bar height sits
    decay = 0.75  # Per analysis frame; lower means bars fall faster
    spectrum_width = FRAME_WIDTH - 2.0
    max_bar_height = 2.0
    min_bar_height = 0.02
    bar_stroke_width = 3
    bar_colors = [BLUE, TEAL, YELLOW]
    centered = True  # If False, bars grow upward from a baseline
    play_sound = True

    def construct(self):
        # Analyze audio
        samples = load_audio_samples(self.audio_file, self.sample_rate)
        duration = len(samples) / self.sample_rate
        spectrogram = get_band_spectrogram(
            samples, self.sample_rate, self.analysis_frame_rate, self.n_bars,
            min_freq=self.min_freq,
            max_freq=self.max_freq,
            dynamic_range=self.dynamic_range,
            headroom=self.headroom,
        )
        spectrogram = smooth_with_decay(spectrogram, self.decay)
        frame_times = np.arange(len(spectrogram)) / self.analysis_frame_rate

        # Bars
        bars = self.get_bars()
        xs = [bar.get_x() for bar in bars]
        baseline = bars.get_y() if self.centered else bars.get_bottom()[1]
        time_tracker = ValueTracker(0)

        def update_bars(bars):
            t = time_tracker.get_value()
            levels = np.array([
                np.interp(t, frame_times, spectrogram[:, i])
                for i in range(self.n_bars)
            ])
            heights = interpolate(self.min_bar_height, self.max_bar_height, levels)
            for bar, x, height in zip(bars, xs, heights):
                if self.centered:
                    bar.put_start_and_end_on(np.array([x, baseline - height / 2, 0]), np.array([x, baseline + height / 2, 0]))
                else:
                    bar.put_start_and_end_on(np.array([x, baseline, 0]), np.array([x, baseline + height, 0]))

        bars.add_updater(update_bars)
        self.add(bars)
        self.wait()

        # Play
        if self.play_sound:
            self.add_sound(self.audio_file)
        self.play(time_tracker.animate.set_value(duration), run_time=duration, rate_func=linear)
        self.wait()

    def get_bars(self):
        bars = VGroup(
            Line(ORIGIN, self.min_bar_height * UP)
            for _ in range(self.n_bars)
        )
        bars.arrange(RIGHT, buff=self.spectrum_width / (self.n_bars - 1), aligned_edge=DOWN)
        bars.move_to(ORIGIN)
        if not self.centered:
            bars.shift(self.max_bar_height / 2 * DOWN)
        bars.set_stroke(width=self.bar_stroke_width)
        for bar, color in zip(bars, color_gradient(self.bar_colors, self.n_bars)):
            bar.set_stroke(color)
        bars.set_flat_stroke(True)
        return bars


class ClaritySpectrum(AnimatedSpectrum):
    audio_file = os.path.join(AUDIO_DIR, "ClaritySnippet.mp3")


class BasisVectorsSpectrum(AnimatedSpectrum):
    audio_file = os.path.join(AUDIO_DIR, "BasisVectorsSnippet.wav")


class FractalsSpectrum(AnimatedSpectrum):
    audio_file = os.path.join(AUDIO_DIR, "FractalsSnippet.mp3")


class NudgesSpectrum(AnimatedSpectrum):
    audio_file = os.path.join(AUDIO_DIR, "NudgesSnippet.wav")


class TransformersSpectrum(AnimatedSpectrum):
    audio_file = os.path.join(AUDIO_DIR, "TransformersSnippet.mp3")


class TrinketsSpectrum(AnimatedSpectrum):
    audio_file = os.path.join(AUDIO_DIR, "TrinketsSnippet.wav")


class OcclusionsSpectrum(AnimatedSpectrum):
    audio_file = os.path.join(AUDIO_DIR, "OcclusionsSnippet.mp3")


class ZetaSpectrum(AnimatedSpectrum):
    audio_file = os.path.join(AUDIO_DIR, "ZetaSnippet.wav")
