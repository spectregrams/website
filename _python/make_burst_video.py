"""Make the UK-GLASGOW solar radio burst video for the website.

Event: type II burst on 2026-09-05, observed by UK-GLASGOW.

The video moves a time cursor across the spectrogram and shows the spectrum at
that time. It then zooms into the fine structure and does the same again.

The audio is a sonification. Each radio frequency is a tone with a fixed pitch,
and a stronger signal is louder. Only the frequencies on screen are audible, so
the zoom filters out the others.

Run: python3 make_burst_video.py
Input: the e-Callisto FITS files in FILES, in the folder data/ (not in Git).
Output: assets/uk_glasgow_burst_20260905.mp4
Requires: numpy, matplotlib, astropy, and the ffmpeg program.
"""

from __future__ import annotations

import dataclasses
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.font_manager as font_manager
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import numpy.typing as npt
from astropy.io import fits
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
OUTPUT_PATH = HERE.parent / "assets" / "uk_glasgow_burst_20260905.mp4"
FILES = (
    "UK-GLASGOW_20260905_150000_04.fit.gz",
    "UK-GLASGOW_20260905_151500_04.fit.gz",
)
STATION = "UK-GLASGOW"

# --- Digits to dB (e-Callisto convention) ------------------------------------
ADC_FULL_SCALE_MV = 2500.0
ADC_MAX_CODE = 255.0
DETECTOR_MV_PER_DB = 25.4

# --- Times (UT) ---------------------------------------------------------------
EVENT_DATE = "2026-09-05"
BACKGROUND_START = np.datetime64(f"{EVENT_DATE}T15:05:00")
BACKGROUND_END = np.datetime64(f"{EVENT_DATE}T15:12:30")
PANEL_START = np.datetime64(f"{EVENT_DATE}T15:12:00")
PANEL_END = np.datetime64(f"{EVENT_DATE}T15:21:00")
ZOOM_START = np.datetime64(f"{EVENT_DATE}T15:15:20")
ZOOM_END = np.datetime64(f"{EVENT_DATE}T15:15:40")

# A time sample is a dropout if this fraction of its channels differ from the
# neighbour average by more than the threshold.
DROPOUT_THRESHOLD_DB = 1.2
DROPOUT_MIN_CHANNEL_FRACTION = 0.15

# --- Animation ----------------------------------------------------------------
FRAMES_PER_SECOND = 12.5
FULL_VIEW_STEP = np.timedelta64(3, "s")
BOX_FRAMES = 15
ZOOM_TRANSITION_FRAMES = 18
ZOOMED_HOLD_FRAMES = 10
LAST_HOLD_FRAMES = 25

# --- Audio --------------------------------------------------------------------
SAMPLE_RATE_HZ = 44100
PITCH_RANGE_HZ = (200.0, 3200.0)
TONES = 128
# A power above 1 makes the strong parts stand out more from the weak parts.
LOUDNESS_EXPONENT = 3.0
# Tones fade out over this range above the highest frequency on screen.
FILTER_EDGE_MHZ = 0.25
PEAK_AMPLITUDE = 0.9

# --- Appearance ---------------------------------------------------------------
WIDTH_PX = 1200
HEIGHT_PX = 800
DPI = 100
# The same font as the website.
FONT_PATH = HERE.parent / "assets" / "fonts" / "Roboto-Regular.ttf"
FONT_SIZE_PT = 16.0
# The same colours as style.css. The accent is the orange of the logo.
BACKGROUND_COLOR = "#0e0e0e"
TEXT_COLOR = "#e4e4e4"
MUTED_COLOR = "#9a9a9a"
RULE_COLOR = "#2c2c2c"
ACCENT_COLOR = "#fc870c"
COLORMAP = "gnuplot2"


@dataclasses.dataclass(frozen=True)
class Spectrogram:
    """Values with shape (frequency, time). Frequency is ascending."""

    values: npt.NDArray[np.float64]
    times: npt.NDArray[np.datetime64]
    frequencies_mhz: npt.NDArray[np.float64]


@dataclasses.dataclass(frozen=True)
class View:
    """Axis and colour limits. Times are matplotlib date numbers."""

    times: tuple[float, float]
    frequencies_mhz: tuple[float, float]
    colour_db: tuple[float, float]
    spectrum_db: tuple[float, float]


FULL_VIEW = View(
    times=(mdates.date2num(PANEL_START), mdates.date2num(PANEL_END)),
    frequencies_mhz=(54.0, 62.0),
    colour_db=(0.0, 12.0),
    spectrum_db=(-2.0, 16.0),
)
ZOOM_VIEW = View(
    times=(mdates.date2num(ZOOM_START), mdates.date2num(ZOOM_END)),
    frequencies_mhz=(54.0, 58.5),
    colour_db=(7.7, 11.7),
    spectrum_db=(6.0, 13.0),
)


@dataclasses.dataclass(frozen=True)
class Scene:
    """The figure and the artists that change between frames."""

    fig: Figure
    ax_spectrogram: Axes
    ax_spectrum: Axes
    image: AxesImage
    cursor: Line2D
    spectrum: Line2D
    time_label: Text
    zoom_box: Rectangle


@dataclasses.dataclass(frozen=True)
class Frame:
    """The picture of one video frame and the loudness of each tone during it."""

    pixels: npt.NDArray[np.uint8]
    loudness: npt.NDArray[np.float64]


def read_digits() -> Spectrogram:
    """Read the FITS files and join them in time."""
    digits_parts: list[npt.NDArray[np.float64]] = []
    times_parts: list[npt.NDArray[np.datetime64]] = []
    for name in FILES:
        with fits.open(DATA_DIR / name) as hdul:
            header = hdul[0].header
            start = np.datetime64(
                f"{header['DATE-OBS'].replace('/', '-')}T{header['TIME-OBS']}", "us"
            )
            offsets_s = np.asarray(hdul[1].data["TIME"][0], dtype=np.float64)
            frequencies_mhz = np.asarray(
                hdul[1].data["FREQUENCY"][0], dtype=np.float64
            )[::-1]
            digits_parts.append(np.asarray(hdul[0].data, dtype=np.float64)[::-1, :])
        times_parts.append(start + np.rint(offsets_s * 1e6).astype("timedelta64[us]"))
    return Spectrogram(
        values=np.concatenate(digits_parts, axis=1),
        times=np.concatenate(times_parts),
        frequencies_mhz=frequencies_mhz,
    )


def crop_time(
    spectrogram: Spectrogram, start: np.datetime64, end: np.datetime64
) -> Spectrogram:
    """Keep the samples with start <= time <= end."""
    mask = (spectrogram.times >= start) & (spectrogram.times <= end)
    return dataclasses.replace(
        spectrogram, values=spectrogram.values[:, mask], times=spectrogram.times[mask]
    )


def to_db_above_background(spectrogram: Spectrogram) -> Spectrogram:
    """Convert digits to dB above the mean linear power of the background interval."""
    linear = 10.0 ** (
        spectrogram.values
        * (ADC_FULL_SCALE_MV / ADC_MAX_CODE / DETECTOR_MV_PER_DB)
        / 10.0
    )
    background = crop_time(
        dataclasses.replace(spectrogram, values=linear),
        BACKGROUND_START,
        BACKGROUND_END,
    ).values.mean(axis=1, keepdims=True)
    return dataclasses.replace(
        spectrogram, values=10.0 * np.log10(linear / background)
    )


def repair_dropouts(spectrogram: Spectrogram) -> Spectrogram:
    """Replace each dropout sample by the mean of the samples on its left and right.

    The mean is taken in linear power. The input holds dB above background.
    """
    db = spectrogram.values
    neighbour_mean = (10.0 ** (db[:, :-2] / 10.0) + 10.0 ** (db[:, 2:] / 10.0)) / 2.0
    neighbour_db = 10.0 * np.log10(neighbour_mean)
    deviates = np.abs(db[:, 1:-1] - neighbour_db) > DROPOUT_THRESHOLD_DB
    is_dropout = deviates.mean(axis=0) > DROPOUT_MIN_CHANNEL_FRACTION
    repaired = db.copy()
    repaired[:, 1:-1][:, is_dropout] = neighbour_db[:, is_dropout]
    return dataclasses.replace(spectrogram, values=repaired)


def build_scene(spectrogram: Spectrogram) -> Scene:
    """Draw the parts of the figure that the animation later changes."""
    fig, (ax_spectrogram, ax_spectrum) = plt.subplots(
        2,
        1,
        figsize=(WIDTH_PX / DPI, HEIGHT_PX / DPI),
        dpi=DPI,
        gridspec_kw={"height_ratios": [1.35, 1.0]},
    )
    fig.subplots_adjust(left=0.085, right=0.965, top=0.975, bottom=0.085, hspace=0.3)

    half_channel = float(np.median(np.diff(spectrogram.frequencies_mhz))) / 2.0
    image = ax_spectrogram.imshow(
        spectrogram.values,
        origin="lower",
        aspect="auto",
        extent=(
            mdates.date2num(spectrogram.times[0]),
            mdates.date2num(spectrogram.times[-1]),
            spectrogram.frequencies_mhz[0] - half_channel,
            spectrogram.frequencies_mhz[-1] + half_channel,
        ),
        cmap=COLORMAP,
        interpolation="antialiased",
    )
    ax_spectrogram.set_xlabel(f"Time on {EVENT_DATE} (UT)")
    ax_spectrogram.set_ylabel("Frequency (MHz)")
    for spine in ax_spectrogram.spines.values():
        spine.set_edgecolor(ACCENT_COLOR)
    ax_spectrogram.axvline(
        mdates.date2num(BACKGROUND_END), color=MUTED_COLOR, linestyle="--"
    )
    add_label(ax_spectrogram, STATION, ACCENT_COLOR)
    outline = [path_effects.withStroke(linewidth=5.0, foreground="black")]
    cursor = ax_spectrogram.axvline(
        FULL_VIEW.times[0],
        color=ACCENT_COLOR,
        linewidth=3.0,
        # The outline keeps the line visible on the yellow parts of the burst.
        path_effects=outline,
    )
    zoom_box = ax_spectrogram.add_patch(
        Rectangle(
            (ZOOM_VIEW.times[0], ZOOM_VIEW.frequencies_mhz[0]),
            ZOOM_VIEW.times[1] - ZOOM_VIEW.times[0],
            ZOOM_VIEW.frequencies_mhz[1] - ZOOM_VIEW.frequencies_mhz[0],
            fill=False,
            edgecolor=ACCENT_COLOR,
            linewidth=3.5,
            path_effects=outline,
            visible=False,
        )
    )

    (spectrum,) = ax_spectrum.plot(
        spectrogram.frequencies_mhz,
        spectrogram.values[:, 0],
        color=ACCENT_COLOR,
        linewidth=1.5,
    )
    ax_spectrum.set_xlabel("Frequency (MHz)")
    ax_spectrum.set_ylabel("dB above background")
    for spine in ax_spectrum.spines.values():
        spine.set_edgecolor(RULE_COLOR)

    return Scene(
        fig=fig,
        ax_spectrogram=ax_spectrogram,
        ax_spectrum=ax_spectrum,
        image=image,
        cursor=cursor,
        spectrum=spectrum,
        time_label=add_label(ax_spectrum, "", TEXT_COLOR),
        zoom_box=zoom_box,
    )


def add_label(ax: Axes, text: str, color: str) -> Text:
    """Put a label in the top right corner of ax."""
    return ax.annotate(
        text,
        xy=(1.0, 1.0),
        xycoords="axes fraction",
        xytext=(-8, -8),
        textcoords="offset points",
        va="top",
        ha="right",
        color=color,
        bbox={"facecolor": BACKGROUND_COLOR, "alpha": 0.9, "edgecolor": "none"},
    )


def set_view(scene: Scene, view: View) -> None:
    """Apply the limits of view, with tick spacings that suit them."""
    scene.ax_spectrogram.set_xlim(*view.times)
    scene.ax_spectrogram.set_ylim(*view.frequencies_mhz)
    scene.image.set_clim(*view.colour_db)
    scene.ax_spectrum.set_xlim(*view.frequencies_mhz)
    scene.ax_spectrum.set_ylim(*view.spectrum_db)

    span_s = (view.times[1] - view.times[0]) * 86400.0
    locator: mdates.DateLocator
    if span_s > 120:
        locator = mdates.MinuteLocator()
    elif span_s > 30:
        locator = mdates.SecondLocator(bysecond=range(0, 60, 20))
    else:
        locator = mdates.SecondLocator(bysecond=range(0, 60, 5))
    time_format = "%H:%M" if span_s > 120 else "%H:%M:%S"
    scene.ax_spectrogram.xaxis.set_major_locator(locator)
    scene.ax_spectrogram.xaxis.set_major_formatter(mdates.DateFormatter(time_format))

    bandwidth = view.frequencies_mhz[1] - view.frequencies_mhz[0]
    scene.ax_spectrogram.yaxis.set_major_locator(
        mticker.MultipleLocator(2 if bandwidth > 5 else 1)
    )
    scene.ax_spectrum.yaxis.set_major_locator(
        mticker.MultipleLocator(4 if view.spectrum_db[1] - view.spectrum_db[0] > 8 else 2)
    )


def interpolate_view(start: View, end: View, fraction: float) -> View:
    """The view at a fraction of the way from start to end.

    The time and frequency spans change geometrically, so the zoom speed looks
    constant. The end region stays in view for all fractions.
    """

    def zoom(
        a: tuple[float, float], b: tuple[float, float]
    ) -> tuple[float, float]:
        span_a, span_b = a[1] - a[0], b[1] - b[0]
        span = span_a ** (1.0 - fraction) * span_b**fraction
        weight = (span - span_b) / (span_a - span_b)
        low = b[0] + (a[0] - b[0]) * weight
        return low, low + span

    def blend(
        a: tuple[float, float], b: tuple[float, float]
    ) -> tuple[float, float]:
        return (
            a[0] + (b[0] - a[0]) * fraction,
            a[1] + (b[1] - a[1]) * fraction,
        )

    return View(
        times=zoom(start.times, end.times),
        frequencies_mhz=zoom(start.frequencies_mhz, end.frequencies_mhz),
        colour_db=blend(start.colour_db, end.colour_db),
        spectrum_db=blend(start.spectrum_db, end.spectrum_db),
    )


def show_time(
    scene: Scene,
    spectrogram: Spectrogram,
    time: np.datetime64,
    unit: Literal["s", "ms"],
) -> None:
    """Move the cursor and the spectrum to the sample closest to time.

    unit: precision of the time label, for example "s" or "ms".
    """
    index = int(np.argmin(np.abs(spectrogram.times - time)))
    sample_time = spectrogram.times[index]
    scene.cursor.set_xdata([mdates.date2num(sample_time)] * 2)
    scene.spectrum.set_ydata(spectrogram.values[:, index])
    clock = np.datetime_as_string(sample_time, unit=unit).split("T")[1]
    # One decimal is enough for the 0.1 s sample interval.
    scene.time_label.set_text(f"{clock[:10]} UT")


def tone_loudness(scene: Scene) -> npt.NDArray[np.float64]:
    """Loudness of each tone, from what the scene shows."""
    tone_mhz = np.linspace(*FULL_VIEW.frequencies_mhz, TONES)
    # The cursor is hidden during the zoom. The levels then stay as in the full
    # view, so that only the filter changes the sound.
    low, high = (
        scene.image.get_clim() if scene.cursor.get_visible() else FULL_VIEW.colour_db
    )
    db = np.interp(
        tone_mhz,
        np.asarray(scene.spectrum.get_xdata(), dtype=np.float64),
        np.asarray(scene.spectrum.get_ydata(), dtype=np.float64),
    )
    level = np.clip((db - low) / (high - low), 0.0, 1.0)
    highest_mhz = scene.ax_spectrum.get_xlim()[1]
    band = np.clip(1.0 - (tone_mhz - highest_mhz) / FILTER_EDGE_MHZ, 0.0, 1.0)
    return np.asarray(level**LOUDNESS_EXPONENT * band, dtype=np.float64)


def capture(scene: Scene) -> Frame:
    """Draw the figure and return its RGB pixels with the matching sound."""
    canvas = scene.fig.canvas
    assert isinstance(canvas, FigureCanvasAgg)
    canvas.draw()
    return Frame(
        pixels=np.asarray(canvas.buffer_rgba())[:, :, :3].copy(),
        loudness=tone_loudness(scene),
    )


def make_frames(spectrogram: Spectrogram) -> list[Frame]:
    """Full view pass, zoom transition, then zoomed pass over every sample."""
    repaired = repair_dropouts(spectrogram)
    scene = build_scene(spectrogram)
    frames: list[Frame] = []

    set_view(scene, FULL_VIEW)
    # The last data sample can be slightly before PANEL_END.
    for time in np.arange(PANEL_START, PANEL_END + FULL_VIEW_STEP, FULL_VIEW_STEP):
        show_time(scene, spectrogram, time, unit="s")
        frames.append(capture(scene))

    # Only the zoomed view shows repaired data.
    scene.image.set_data(repaired.values)
    scene.cursor.set_visible(False)
    scene.zoom_box.set_visible(True)
    show_time(scene, repaired, ZOOM_START, unit="ms")
    frames.extend([capture(scene)] * BOX_FRAMES)

    for step in range(1, ZOOM_TRANSITION_FRAMES + 1):
        linear = step / ZOOM_TRANSITION_FRAMES
        eased = linear * linear * (3.0 - 2.0 * linear)
        set_view(scene, interpolate_view(FULL_VIEW, ZOOM_VIEW, eased))
        frames.append(capture(scene))

    scene.zoom_box.set_visible(False)
    scene.cursor.set_visible(True)
    frames.extend([capture(scene)] * ZOOMED_HOLD_FRAMES)

    for time in crop_time(repaired, ZOOM_START, ZOOM_END).times:
        show_time(scene, repaired, time, unit="ms")
        frames.append(capture(scene))

    plt.close(scene.fig)
    silence = dataclasses.replace(frames[-1], loudness=np.zeros(TONES))
    return frames + [silence] * LAST_HOLD_FRAMES


def synthesise(frames: list[Frame]) -> npt.NDArray[np.float64]:
    """Add the tones together. Loudness changes linearly between frames."""
    samples_per_frame = round(SAMPLE_RATE_HZ / FRAMES_PER_SECOND)
    samples = np.arange(samples_per_frame * len(frames))
    frame_centres = (np.arange(len(frames)) + 0.5) * samples_per_frame
    loudness = np.stack([frame.loudness for frame in frames], axis=1)
    pitches_hz = np.geomspace(*PITCH_RANGE_HZ, TONES)
    phases = np.random.default_rng(seed=0).uniform(0, 2 * np.pi, TONES)

    signal = np.zeros(samples.size)
    for pitch_hz, phase, envelope in zip(pitches_hz, phases, loudness):
        signal += np.interp(samples, frame_centres, envelope) * np.sin(
            2 * np.pi * pitch_hz * samples / SAMPLE_RATE_HZ + phase
        )
    return np.asarray(signal * (PEAK_AMPLITUDE / np.abs(signal).max()), dtype=np.float64)


def save_wav(signal: npt.NDArray[np.float64], path: Path) -> None:
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE_HZ)
        file.writeframes((signal * np.iinfo(np.int16).max).astype("<i2").tobytes())


def save_video(frames: list[Frame]) -> None:
    """Encode the pictures and the sound as an MP4 that browsers can play."""
    with tempfile.TemporaryDirectory() as directory:
        audio_path = Path(directory) / "audio.wav"
        save_wav(synthesise(frames), audio_path)
        command = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH_PX}x{HEIGHT_PX}",
            "-r", str(FRAMES_PER_SECOND), "-i", "-",
            "-i", str(audio_path),
            "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-movflags", "faststart",
            str(OUTPUT_PATH),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            assert process.stdin is not None
            for frame in frames:
                process.stdin.write(frame.pixels.tobytes())
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, command)


def main() -> None:
    font_manager.fontManager.addfont(str(FONT_PATH))
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=str(FONT_PATH)).get_name(),
            "font.size": FONT_SIZE_PT,
            "figure.facecolor": BACKGROUND_COLOR,
            "axes.facecolor": BACKGROUND_COLOR,
            "text.color": TEXT_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "xtick.color": MUTED_COLOR,
            "ytick.color": MUTED_COLOR,
        }
    )
    spectrogram = crop_time(
        to_db_above_background(read_digits()), PANEL_START, PANEL_END
    )
    save_video(make_frames(spectrogram))


if __name__ == "__main__":
    main()
