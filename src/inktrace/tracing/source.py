"""Admit one two-tone PNG and derive the stable facts every trace of it shares.

A source is read once. Everything here depends on the pixels alone, never on trace
settings, so region numbers stay the same from round to round.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import pathlib
import typing

import numpy as np
from PIL import Image
from scipy import ndimage

UPSAMPLE = 4
"""Sub-pixel grid density: contour samples per source pixel along each axis."""

MAX_DIMENSION_PX = 2048
MAX_REGIONS = 400
MIN_REGION_AREA_PX = 0.5
SPECK_AREA_PX = 6.0
MIN_CONTRAST = 64.0
MAX_MIDTONE_FRACTION = 0.35
MAX_MIDTONE_AREA_FRACTION = 0.04
INK_THRESHOLD = 127.5
_CHANNEL_SNAP = 8

RegionKind = typing.Literal["ink", "cutout"]


class SourceError(ValueError):
    """Reject a file that is not a usable two-tone PNG drawing."""


@dataclasses.dataclass(frozen=True)
class Region:
    """One connected area of ink, or one enclosed area of paper, in the source."""

    index: int
    kind: RegionKind
    parent: int | None
    area_px: float
    bbox: tuple[float, float, float, float]
    anchor: tuple[float, float]
    speck: bool


@dataclasses.dataclass(frozen=True)
class SourceImage:
    """Hold the normalised pixels of one drawing and its numbered regions.

    ``gray`` runs from 0 (ink) to 255 (paper) whatever the file's own polarity.
    ``field`` is the bicubic upsample of ``gray`` with a one-sample paper border.
    ``region_map`` has the shape of ``field`` and gives each sample its region index,
    or -1 for the open background and for dust below the minimum region area.
    """

    name: str
    digest: str
    width: int
    height: int
    ink_color: str
    gray: np.ndarray
    field: np.ndarray
    region_map: np.ndarray
    regions: tuple[Region, ...]

    @classmethod
    def load(cls, path: pathlib.Path | str) -> SourceImage:
        """Read and admit a PNG file."""
        file_path = pathlib.Path(path)
        try:
            data = file_path.read_bytes()
        except OSError as exc:
            raise SourceError(f"cannot read {file_path}: {exc}") from exc
        return cls.from_bytes(data, file_path.name)

    @classmethod
    def from_bytes(cls, data: bytes, name: str) -> SourceImage:
        """Admit PNG bytes."""
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except Exception as exc:  # Pillow raises many unrelated types for bad files
            raise SourceError(f"{name} is not a readable image") from exc
        if image.format != "PNG":
            raise SourceError(f"{name} is not a PNG file")
        return cls.from_image(image, name, hashlib.sha256(data).hexdigest())

    @classmethod
    def from_image(cls, image: Image.Image, name: str, digest: str | None = None) -> SourceImage:
        """Admit an in-memory image as a two-tone drawing."""
        width, height = image.size
        if min(width, height) < 8:
            raise SourceError(f"{name} is too small to trace ({width} x {height})")
        if max(width, height) > MAX_DIMENSION_PX:
            raise SourceError(
                f"{name} is {width} x {height}; the longest side may be {MAX_DIMENSION_PX} px"
            )
        rgba = np.asarray(image.convert("RGBA")).astype(np.float32)
        gray, ink_color = _normalise(rgba, name)
        if digest is None:
            digest = hashlib.sha256(gray.tobytes()).hexdigest()
        field = _upsample(gray)
        region_map, regions = _find_regions(field, name)
        return cls(
            name=name,
            digest=digest,
            width=width,
            height=height,
            ink_color=ink_color,
            gray=gray,
            field=field,
            region_map=region_map,
            regions=regions,
        )

    def edge_distance_px(self) -> np.ndarray:
        """Distance of every upsampled sample from the source's ink edge, in source px."""
        mask = self.field[1:-1, 1:-1] < INK_THRESHOLD
        inside = ndimage.distance_transform_edt(mask)
        outside = ndimage.distance_transform_edt(~mask)
        return ((inside + outside - 0.5) / UPSAMPLE).astype(np.float32)


def _normalise(rgba: np.ndarray, name: str) -> tuple[np.ndarray, str]:
    """Map the picture onto 0 = ink, 255 = paper and report the ink colour."""
    rgb, alpha = rgba[..., :3], rgba[..., 3] / 255.0
    luminance = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    if alpha.min() < 1.0:
        # transparent pixels are paper: flatten onto whichever tone contrasts with the art
        opaque = luminance[alpha > 0.5]
        backdrop = 255.0 if opaque.size == 0 or np.median(opaque) < 128 else 0.0
        luminance = alpha * luminance + (1 - alpha) * backdrop
    border = np.concatenate([luminance[0], luminance[-1], luminance[:, 0], luminance[:, -1]])
    inverted = bool(np.median(border) < 128)
    tone = 255.0 - luminance if inverted else luminance

    dark = tone[tone < 128]
    light = tone[tone >= 128]
    if dark.size == 0 or light.size == 0:
        raise SourceError(f"{name} has no ink on paper: the picture is a single tone")
    ink_level, paper_level = float(np.median(dark)), float(np.median(light))
    if paper_level - ink_level < MIN_CONTRAST:
        raise SourceError(f"{name} has too little contrast between ink and paper")
    gray = np.clip((tone - ink_level) / (paper_level - ink_level), 0.0, 1.0) * 255.0
    # anti-aliased edges are thin bands of mid-tone; shading and photographs fill areas with it
    midtone = (gray > 64) & (gray < 191)
    filled = float(np.mean(ndimage.binary_erosion(midtone, structure=np.ones((3, 3), dtype=bool))))
    if filled > MAX_MIDTONE_AREA_FRACTION or float(np.mean(midtone)) > MAX_MIDTONE_FRACTION:
        raise SourceError(
            f"{name} is not a two-tone drawing: it has shaded areas between ink and paper"
        )
    solid = gray < 32
    ink_rgb = np.median(rgb[solid], axis=0) if solid.any() else np.zeros(3)
    ink_color = "#" + "".join(f"{_snap_channel(float(v)):02x}" for v in ink_rgb)
    return gray.astype(np.float32), ink_color


def _snap_channel(value: float) -> int:
    """Round a colour channel, treating near-black and near-white as compression noise."""
    channel = int(round(value))
    if channel <= _CHANNEL_SNAP:
        return 0
    if channel >= 255 - _CHANNEL_SNAP:
        return 255
    return channel


def _upsample(gray: np.ndarray) -> np.ndarray:
    height, width = gray.shape
    picture = Image.fromarray(np.round(gray).astype(np.uint8), mode="L")
    big = picture.resize((width * UPSAMPLE, height * UPSAMPLE), Image.Resampling.BICUBIC)
    return np.pad(np.asarray(big).astype(np.float32), 1, constant_values=255.0)


def _find_regions(field: np.ndarray, name: str) -> tuple[np.ndarray, tuple[Region, ...]]:
    """Number the ink areas and the enclosed paper areas, largest first."""
    ink = field < INK_THRESHOLD
    ink_labels, ink_count = ndimage.label(ink, structure=np.ones((3, 3), dtype=bool))
    paper_labels, paper_count = ndimage.label(~ink)
    background = int(paper_labels[0, 0])
    sample_area = 1.0 / (UPSAMPLE * UPSAMPLE)

    found: list[tuple[RegionKind, int, float, tuple[slice, slice]]] = []
    labelled: tuple[tuple[RegionKind, np.ndarray, int], ...] = (
        ("ink", ink_labels, ink_count),
        ("cutout", paper_labels, paper_count),
    )
    for kind, labels, count in labelled:
        if count == 0:
            continue
        areas = np.bincount(labels.ravel(), minlength=count + 1) * sample_area
        for label, box in enumerate(ndimage.find_objects(labels), start=1):
            if box is None or (kind == "cutout" and label == background):
                continue
            if areas[label] >= MIN_REGION_AREA_PX:
                found.append((kind, label, float(areas[label]), box))
    if not any(kind == "ink" for kind, *_ in found):
        raise SourceError(f"{name} has no ink large enough to trace")
    if len(found) > MAX_REGIONS:
        raise SourceError(
            f"{name} has {len(found)} separate shapes; at most {MAX_REGIONS} can be traced"
        )
    found.sort(key=lambda item: (-item[2], item[0], item[1]))

    index_of = {(kind, label): index for index, (kind, label, _, _) in enumerate(found)}
    region_map = np.full(field.shape, -1, dtype=np.int32)
    regions: list[Region] = []
    for index, (kind, label, area, box) in enumerate(found):
        labels = ink_labels if kind == "ink" else paper_labels
        member = labels[box] == label
        region_map[box][member] = index
        rows, cols = box
        first_col = cols.start + int(np.argmax(member[0]))
        above = (rows.start - 1, first_col)
        if kind == "ink":
            holder = int(paper_labels[above])
            parent = index_of.get(("cutout", holder)) if holder != background else None
        else:
            parent = index_of.get(("ink", int(ink_labels[above])))
        depth = ndimage.distance_transform_edt(np.pad(member, 1))[1:-1, 1:-1]
        peak_row, peak_col = np.unravel_index(int(np.argmax(depth)), depth.shape)
        regions.append(
            Region(
                index=index,
                kind=kind,
                parent=parent,
                area_px=round(area, 1),
                bbox=(
                    round(_to_px(cols.start), 1),
                    round(_to_px(rows.start), 1),
                    round(_to_px(cols.stop), 1),
                    round(_to_px(rows.stop), 1),
                ),
                anchor=(
                    round(_to_px(cols.start + peak_col + 0.5), 1),
                    round(_to_px(rows.start + peak_row + 0.5), 1),
                ),
                speck=area < SPECK_AREA_PX,
            )
        )
    return region_map, tuple(regions)


def _to_px(sample: float) -> float:
    """Convert a padded upsampled sample edge coordinate to source pixels."""
    return (float(sample) - 1) / UPSAMPLE
