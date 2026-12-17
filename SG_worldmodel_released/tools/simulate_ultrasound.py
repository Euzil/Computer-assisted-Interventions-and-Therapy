"""Simulate B-mode frames and compound a tracked sweep in RAS millimetres."""
import argparse
import gzip
import json
import struct
from types import SimpleNamespace
from pathlib import Path

from _bootstrap import ROOT
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from sonograph.scene_graph.slice_sampler import DEFAULTS, probe_grid


def load_volume(path):
    try:
        import nibabel as nib
    except ModuleNotFoundError as error:
        if error.name != "nibabel":
            raise
    else:
        return nib.load(path)

    # Minimal reader for unscaled, little-endian 3D release files only.
    with gzip.open(path) as stream:
        header = stream.read(352)
        dims = struct.unpack_from("<4h", header, 40)
        dtype = {2: "u1", 4: "<i2", 16: "<f4", 64: "<f8"}.get(
            struct.unpack_from("<h", header, 70)[0])
        if (header[344:348] != b"n+1\x00" or dims[0] != 3 or not dtype
                or struct.unpack_from("<fff", header, 108) != (352., 1., 0.)
                or struct.unpack_from("<h", header, 254)[0] <= 0):
            raise ValueError(f"Install nibabel to read {path}")
        affine = np.eye(4)
        affine[:3] = np.frombuffer(header, "<f4", 12, 280).reshape(3, 4)
        array = np.frombuffer(stream.read(), dtype).reshape(dims[1:], order="F")
        return SimpleNamespace(affine=affine, dataobj=array)


def echoes(hu, labels, noise, step):
    """Rows run from transducer to far field. Parameters are illustrative."""
    finite = np.isfinite(hu)
    hu = np.where(finite, hu, -1000.)
    gas = (hu < -450) | np.isin(labels, [8, 9])
    bone = (labels == 14) | (hu > 550)
    tissue = ~gas & finite
    entered = np.maximum.accumulate(tissue, axis=0)
    contact = tissue[:int(15 / step) + 1].any(axis=0)
    valid = entered & contact & finite
    loss = step * (0.85 * gas + 0.32 * bone) * valid
    # Reflect at the front surface before attenuating deeper samples.
    transmission = np.exp(-(loss.cumsum(axis=0) - loss))
    depth = np.arange(len(hu))[:, None] * step
    smooth = ndi.gaussian_filter(hu, (1, .6))
    edge = np.minimum(abs(np.gradient(smooth, axis=0)) / 230, 1)
    scatter = np.where(np.isin(labels, [3, 6, 15]), .022, .32)
    signal = (scatter * noise + 1.6 * edge)
    signal *= transmission * np.exp(-depth / 175) * valid
    amplitude = ndi.gaussian_filter(signal, (.75, 1.1))
    gray = np.clip(78 * np.log1p(12 * amplitude), 0, 255)
    # Do not let the point-spread filter fill deep acoustic shadows.
    gray *= np.minimum(1., transmission / .08)
    return gray * valid, transmission * valid, valid


def geometry():
    p = DEFAULTS["probe"]
    radius, far = p["radius"], DEFAULTS["t_far_mm"]
    half = np.deg2rad(p["sector_angle"]) / 2
    angles = np.linspace(-half, half, 361)
    distance = radius + np.linspace(0, far, 361)[:, None]
    x, z = distance * np.sin(angles), distance * np.cos(angles) - radius
    rays = np.stack([x, x * 0, z]).reshape(3, -1)
    u, v, fan = probe_grid(DEFAULTS["output_size"], p, far)
    pixels = np.stack([(np.hypot(u, v + radius) - radius) * 360 / far,
                       (np.arctan2(u, v + radius) / half + 1) * 180])
    return rays, pixels, fan, far / 360


def write_volume(path, array, origin):
    # NRRD axis 0 varies fastest. The grid has 1 mm isotropic spacing.
    header = ("NRRD0005\ntype: uint8\ndimension: 3\nspace: right-anterior-superior\n"
              "sizes: %d %d %d\nspace directions: (1,0,0) (0,1,0) (0,0,1)\n"
              "encoding: raw\nspace origin: (%g,%g,%g)\n\n")
    with path.open("wb") as stream:
        stream.write((header % (*array.shape, *origin)).encode("ascii"))
        stream.write(array.astype('uint8').tobytes(order="F"))


def load_track(source):
    data = ROOT / "data"
    with np.load(source) as track:
        case = str(track["case_id"])
        poses, indices = track["pose_body_T"], track["frame_idx"]
    frame = json.loads((data / "navigation/body_frames" / (case + ".json")).read_text())["body_frame"]
    body = np.eye(4)
    body[:3, :3] = np.column_stack([frame[k + "_axis_world"] for k in "xyz"])
    body[:3, 3] = frame["origin_world_mm"]
    return case, body @ poses, indices


def load_case(case):
    data = ROOT / "data"
    images = [load_volume(data / "ct_volumes" / case / (name + ".nii.gz"))
              for name in ("ct", "labelmap")]
    ct = np.asarray(images[0].dataobj, dtype=np.float32)
    labels = np.asarray(images[1].dataobj)
    if labels.shape != ct.shape or not np.allclose(images[0].affine, images[1].affine):
        raise ValueError("CT and segmentation grids differ")
    return ct, labels, images[0].affine


def points(t, rays):
    return t[:3, :3] @ rays + t[:3, 3, None]


class Sweep:
    def __init__(self, transforms, seed=42):
        self.rays, self.pixels, self.fan, self.step = geometry()
        self.origin = np.floor(np.min([points(t, self.rays).min(axis=1) for t in transforms], axis=0))
        upper = np.ceil(np.max([points(t, self.rays).max(axis=1) for t in transforms], axis=0))
        self.shape = tuple((upper - self.origin).astype(int) + 1)
        self.texture = np.random.default_rng(seed).rayleigh(size=self.shape).astype('f')

    def render(self, case_data, t):
        ct, labels, affine = case_data
        vox = points(np.linalg.solve(affine, t), self.rays)
        local = points(t, self.rays) - self.origin[:, None]

        def sample(volume, coords, order=1, fill=0):
            return ndi.map_coordinates(volume, coords, order=order, cval=fill).reshape(361, 361)

        hu = sample(ct, vox, fill=np.nan)
        gray, trans, valid = echoes(hu, sample(labels, vox, 0), sample(self.texture, local), self.step)

        def scan(values):
            return (ndi.map_coordinates(values, self.pixels, order=1, mode="nearest") * self.fan).astype('uint8')

        return scan(gray), scan(255 * trans), local, gray, valid


def slice_ct(case_data, t):
    ct, labels, affine = case_data
    # Keep the co-registered rectangular plane, including points beyond the beam.
    x, z, _ = probe_grid(DEFAULTS["output_size"], DEFAULTS["probe"], DEFAULTS["t_far_mm"])
    coords = points(np.linalg.solve(affine, t), np.stack([x.ravel(), np.zeros(x.size), z.ravel()]))
    hu = ndi.map_coordinates(ct, coords, order=1, cval=-1000)
    mask = ndi.map_coordinates(labels, coords, order=0)
    return np.clip((hu + 200) * .51, 0, 255).astype(np.uint8).reshape(x.shape), mask.reshape(x.shape)


def simulate(source, out, seed):
    case, transforms, indices = load_track(source)
    case_data = load_case(case)
    sweep = Sweep(transforms, seed)
    shape, origin = sweep.shape, sweep.origin
    total, count = np.zeros(shape, 'f'), np.zeros(shape, 'f')
    frames, visibility = [], []
    for t in transforms:
        image, weight, local, gray, valid = sweep.render(case_data, t)
        frames.append(image)
        visibility.append(weight)
        grid = tuple(np.rint(local[:, valid.ravel()]).astype(int))
        np.add.at(total, grid, gray[valid])
        np.add.at(count, grid, 1)

    if not count.any():
        raise ValueError("No coupled beams found. Check registration and probe contact.")
    volume = np.divide(total, count, out=total, where=count > 0).round().astype('uint8')
    out.mkdir(parents=True, exist_ok=True)
    write_volume(out / "bmode.nrrd", volume, origin)
    write_volume(out / "coverage.nrrd", count > 0, origin)
    np.savez_compressed(out / "sweep.npz", bmode=frames, transmission=visibility,
                        frame_idx=indices, probe_to_ras=transforms, case_id=case,
                        trajectory_id=source.stem, seed=seed)
    for i, image in enumerate(frames):
        Image.fromarray(image).save(out / ("frame_%04d.png" % i))
    # Oblique maximum intensity projection for quick inspection.
    mip = ndi.rotate(volume, 32, axes=(0, 1), order=1).max(axis=1).T[::-1]
    panel = Image.fromarray(mip)
    panel.thumbnail((522, 393))
    preview = Image.new("L", (1566, 393))
    i = len(frames) // 2
    preview.paste(Image.fromarray(slice_ct(case_data, transforms[i])[0]))
    preview.paste(Image.fromarray(frames[i]), (522, 0))
    preview.paste(panel, (1305 - panel.width // 2, 196 - panel.height // 2))
    preview.save(out / "preview.png")
    print(source.stem, len(frames), shape, np.count_nonzero(count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    simulate(args.trajectory, args.output or ROOT / "outputs/ultrasound" / args.trajectory.stem, args.seed)
