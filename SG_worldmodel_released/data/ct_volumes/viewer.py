"""Local CT and simulated ultrasound viewer. Run with python3 viewer.py."""
import argparse
import json
import os
import sys
import traceback
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
from scipy.ndimage import find_objects
from simulate_ultrasound import Sweep, load_case, load_track, slice_ct

VENDOR = ROOT / 'sonograph/visualization/static/vendor/three'
DEFAULT_ORGAN = 'gallbladder'
FILES = {'/fusion.js': HERE / 'viewer.fusion.js', '/': HERE / 'viewer.html', '/viewer.js': HERE / 'viewer.js',
         '/three.module.min.js': VENDOR / 'three.module.min.js',
         '/OrbitControls.js': VENDOR / 'OrbitControls.js'}
TRACKS = sorted((HERE.parent / 'trajectory_labelmaps').glob('*/*/*/*.npz'))
CATALOG = {}
for index, path in enumerate(TRACKS):
    case = path.parent.name
    organ = path.parents[2].name
    CATALOG.setdefault(case, {}).setdefault(organ, []).append((index, path.stem))

case_data = lru_cache(maxsize=1)(load_case)


@lru_cache(maxsize=1)
def track(index):
    case, poses, ids = load_track(TRACKS[index])
    if case != TRACKS[index].parent.name:
        raise ValueError('Case ID mismatch')
    return case, poses, ids, Sweep(poses)


def surfaces(labels, affine):
    """Extract shared-vertex boundary quads and smooth in physical space."""
    stride = np.maximum(1, np.rint(2.5 / np.linalg.norm(affine[:3, :3], axis=0)).astype(int))
    grid = np.pad(labels[tuple(slice(None, None, n) for n in stride)], 1)
    chunks = []
    for label, region in enumerate(find_objects(labels), 1):
        if region is None:
            continue
        mask = grid == label
        spacing, offset = stride, np.zeros(3)
        if not mask.any():
            # A thin structure may fall entirely between display samples.
            mask = np.pad(labels[region] == label, 1)
            offset = np.array([axis.start for axis in region])
            spacing = np.ones(3)
        faces = []
        for axis in range(3):
            a, b, c = np.roll(np.eye(3, dtype=int), -axis, axis=0)
            for sign in (-1, 1):
                ijk = np.argwhere(mask & ~np.roll(mask, -sign, axis=axis))
                base = ijk + (a if sign > 0 else 0)
                corners = np.array([b * 0, b, b + c, c])[::sign]
                faces.append(np.ravel_multi_index((base[:, None, :] + corners).T, mask.shape).T)
        keys, inverse = np.unique(np.concatenate(faces), return_inverse=True)
        quads = inverse.reshape(-1, 4)
        vertices = (np.array(np.unravel_index(keys, mask.shape)).T - 1.5) * spacing + offset
        vertices = vertices @ affine[:3, :3].T + affine[:3, 3]
        src, dst = quads.ravel(), np.roll(quads, 1, axis=1).ravel()
        degree = np.bincount(src)
        for _ in range(3):
            mean = np.stack([np.bincount(src, weights=coord[dst]) / degree
                             for coord in vertices.T], axis=1)
            vertices = .5 * (vertices + mean)
        triangles = quads[:, [0, 1, 2, 0, 2, 3]]
        chunks.extend([np.array([label, len(keys), triangles.size], '<u4').tobytes(),
                       vertices.astype('<f4').tobytes(), triangles.astype('<u4').tobytes()])
    return b''.join(chunks)


@lru_cache(maxsize=64)
def frame_bytes(index, i):
    case, poses, _, sweep = track(index)
    data = case_data(case)
    us, transmission, *_ = sweep.render(data, poses[i])
    ct, labels = slice_ct(data, poses[i])
    # Packed channels are decoded as raw bytes in the client.
    return np.stack((us, ct, labels, transmission), axis=-1).tobytes()


def route(path):
    if path in FILES:
        return ('text/html' if path == '/' else 'text/javascript'), FILES[path].read_bytes()
    parts = path.strip('/').split('/')
    if path == '/cases':
        result = sorted(CATALOG)
    elif parts[0] == 'tracks':
        groups = CATALOG[parts[1]]
        result = dict(sorted(groups.items(), key=lambda item: item[0] != DEFAULT_ORGAN))
    elif parts[0] == 'model' and parts[1] in CATALOG:
        return 'application/octet-stream', surfaces(*case_data(parts[1])[1:])
    elif parts[0] == 'poses':
        case, poses, ids, _ = track(int(parts[1]))
        result = dict(case=case, poses=poses.tolist(), ids=ids.tolist())
    elif parts[0] == 'frame':
        return 'application/octet-stream', frame_bytes(int(parts[1]), int(parts[2]))
    else:
        raise KeyError(path)
    return 'application/json', json.dumps(result).encode()


RENDER_LOCK = Lock()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            path = urlsplit(self.path).path
            if path in FILES:
                mime, payload = route(path)
            else:
                # Bound memory when the user jumps between large volumes.
                with RENDER_LOCK:
                    mime, payload = route(path)
        except (KeyError, IndexError, ValueError):
            self.send_error(404)
            return
        except Exception:
            traceback.print_exc()
            self.send_error(500)
            return
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main(default_port=8765, default_config=None):
    global DEFAULT_ORGAN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=default_port)
    parser.add_argument('--config', type=Path, default=default_config, help='Initial organ from project YAML')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cpu',
                        help='Compatibility with live_closed_loop. Imaging runs on CPU.')
    args = parser.parse_args()
    if args.config:
        import yaml
        config = args.config if args.config.is_file() else ROOT / args.config
        with config.open() as stream:
            DEFAULT_ORGAN = yaml.safe_load(stream)['organ']
        if DEFAULT_ORGAN not in ('gallbladder', 'pancreas'):
            parser.error('Unknown organ in config')
    if args.device == 'cuda':
        print('Trajectory replay uses NumPy/SciPy on CPU. CUDA navigation is not run.', flush=True)
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        print(f'http://127.0.0.1:{server.server_port}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
