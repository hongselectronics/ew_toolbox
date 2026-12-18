"""Animated GIFs from Matplotlib figures, kept small.

``animate_figure`` draws a figure once per frame and writes the frames with
one palette for the whole film, storing after the first frame only the pixels
that change. For pictures where most of the frame stands still this comes out
a third to a half the size of Matplotlib's Pillow writer, which gives every
frame its own palette and stores it whole.
"""

from __future__ import annotations

import io

import numpy as np


def save_gif(render, frames: int, out_path, fps: float) -> None:
    """Write ``render(i)`` (an RGB uint8 picture, height x width x 3) for ``i`` in ``range(frames)`` as a GIF.

    The palette is taken from six frames spread over the film (octree quantizer, no dither), with the 32 commonest
    colours kept exact so that a white background stays white. ``render`` is called once for each of those six
    frames and then once for every frame in order, so it must not depend on being called in sequence.
    """
    from PIL import Image

    sample = np.concatenate([render(int(k)) for k in np.unique(np.linspace(0, frames - 1, 6).round())], axis=1)
    cut = Image.fromarray(sample).quantize(255, method=2, dither=0).getpalette()
    pal = np.array((list(cut) + [0] * 765)[:765], dtype=np.int32).reshape(255, 3)
    key = (sample[..., 0].astype(np.uint32) << 16) | (sample[..., 1].astype(np.uint32) << 8) | sample[..., 2]
    values, counts = np.unique(key, return_counts=True)
    free = np.ones(255, dtype=bool)
    for v in values[np.argsort(counts)[::-1][:32]]:
        colour = np.array([(v >> 16) & 255, (v >> 8) & 255, v & 255], dtype=np.int32)
        j = int(np.argmin(np.where(free, ((pal - colour) ** 2).sum(axis=1), np.iinfo(np.int32).max)))
        pal[j], free[j] = colour, False
    table = pal.astype(np.uint8).tobytes() + pal[254].astype(np.uint8).tobytes()    # entry 255 marks "unchanged"
    nearest = np.full(1 << 24, 255, dtype=np.uint8)                   # palette entry of each colour met so far
    shots, last = [], None
    for i in range(frames):
        rgb = render(i)
        key = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2]
        fresh = np.unique(key[nearest[key] == 255])
        for part in np.array_split(fresh, max(1, fresh.size // 20000)):
            colours = np.stack([(part >> 16) & 255, (part >> 8) & 255, part & 255], axis=1).astype(np.int32)
            nearest[part] = np.argmin(((colours[:, None, :] - pal[None, :, :]) ** 2).sum(axis=2), axis=1)
        index = nearest[key]
        shot = Image.fromarray(index if last is None else np.where(index == last, 255, index).astype(np.uint8))
        shot.putpalette(table)
        shots.append(shot)
        last = index
    shots[0].save(out_path, format="GIF", save_all=True, append_images=shots[1:], duration=int(1000 / fps), loop=0,
                  transparency=255, disposal=1, optimize=False)


def figure_rgb(fig, dpi: float) -> np.ndarray:
    """The figure as it stands, drawn at ``dpi``: an RGB uint8 array, height x width x 3."""
    raw = io.BytesIO()
    fig.savefig(raw, format="rgba", dpi=dpi)
    data = np.frombuffer(raw.getvalue(), dtype=np.uint8)
    w, h = int(fig.get_figwidth() * dpi), int(fig.get_figheight() * dpi)
    if w * h * 4 != data.size:                     # the renderer rounded a size the other way
        w, h = next((a, b) for a in (w, w + 1, w - 1) for b in (h, h + 1, h - 1) if a * b * 4 == data.size)
    return data.reshape(h, w, 4)[..., :3]


def animate_figure(fig, update, frames: int, out_path, fps: float = 8, dpi: float = 80) -> int:
    """Call ``update(i)`` and draw ``fig`` for each frame, and write the GIF. Returns the frame count.

    ``update`` must set the whole picture from ``i`` alone, since some frames are drawn twice (see ``save_gif``).
    """
    def render(i: int) -> np.ndarray:
        update(i)
        return figure_rgb(fig, dpi)

    save_gif(render, frames, out_path, fps)
    return int(frames)
