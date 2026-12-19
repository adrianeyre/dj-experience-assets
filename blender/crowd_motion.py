"""
The crowd's animations (app issue #157, ADR-0054): dance loops and reaction
clips on the crowd's shared skeleton, baked into one bone animation texture.

- Motion capture (CMU Graphics Lab Motion Capture Database, Bruce Hahne's BVH
  conversion) is retargeted onto the skeleton: each crowd bone copies the
  world rotation of the dancer's bone it maps to, turned from the dancer's
  T-pose on to the crowd's A-pose, so a limb points where the dancer's did,
  in the crowd's proportions.
- Each clip is cut into a loop a whole number of beats long. A dance's tempo
  is found from the bounce of the dancer's hips; idle and reaction clips are
  authored at a reference tempo. The loop is the stretch whose ends match
  best; the dancer's travel and turn across it are taken out, the turn put
  so they face the Booth on average, and what is left of the seam is spread
  over the loop, so the last frame runs on into the first.
- Clips motion capture lacks (nodding, two-stepping, most reactions) are
  keyed by hand below, as poses over beats. The Music Moments (app issue
  #211) are keyed with curves, arm and leg IK on true hinges and aimed
  hands, and checked for sliding feet and hands in the head.
- The bake: per frame (8 a beat at the clip's reference tempo), each bone's
  3x4 skinning matrix in glTF space (bind position in, posed position out),
  as three RGBA16F texels. One row a frame, every clip's rows one after the
  other, in one texture.
"""

import math
import os

import numpy as np

FRAMES_PER_BEAT = 8
MAX_ROWS = 2048  # the texture height every WebGL2 GPU accepts

# BVH (Y up, the dancer facing +Z, their left at +X) to Blender (Z up, facing -Y).
C = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


# ------------------------------------------------------------------ Rotations.
def axis_angle(axis, angle):
    """Rotation matrices about unit axes (..., 3) by angles (...), in radians."""
    axis = np.asarray(axis, dtype=float)
    angle = np.asarray(angle, dtype=float)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    c, s = np.cos(angle), np.sin(angle)
    t = 1 - c
    return np.stack([
        np.stack([t * x * x + c, t * x * y - s * z, t * x * z + s * y], -1),
        np.stack([t * x * y + s * z, t * y * y + c, t * y * z - s * x], -1),
        np.stack([t * x * z - s * y, t * y * z + s * x, t * z * z + c], -1),
    ], -2)


def euler(x=0.0, y=0.0, z=0.0):
    """Rz @ Ry @ Rx, in degrees, about the rest pose's axes."""
    r = lambda axis, a: axis_angle(np.array(axis, dtype=float), math.radians(a))  # noqa: E731
    return r((0, 0, 1), z) @ r((0, 1, 0), y) @ r((1, 0, 0), x)


def between(a, b):
    """The smallest rotation turning direction a on to direction b (both (..., 3))."""
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    v = np.cross(a, b)
    c = (a * b).sum(-1)
    s = np.linalg.norm(v, axis=-1)
    axis = np.where(s[..., None] > 1e-9, v / np.maximum(s, 1e-12)[..., None], np.array([1.0, 0.0, 0.0]))
    return axis_angle(axis, np.arctan2(s, c))


def to_axis_angle(m):
    """Rotation matrices (..., 3, 3) as (axis, angle)."""
    angle = np.arccos(np.clip((np.trace(m, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    axis = np.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1)
    norm = np.linalg.norm(axis, axis=-1, keepdims=True)
    return np.where(norm > 1e-9, axis / np.maximum(norm, 1e-12), np.array([1.0, 0.0, 0.0])), angle


def orthonormal(m):
    """The nearest rotation to each matrix (polar decomposition)."""
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    flip = np.linalg.det(r) < 0
    if flip.any():
        u[flip, :, -1] *= -1
        r = u @ vt
    return r


def yaw(d):
    """Which way a rotation turns the rest pose's facing (-Y), in radians about Z."""
    forward = d @ np.array([0.0, -1.0, 0.0])
    return np.arctan2(forward[..., 0], -forward[..., 1])


def rz(angle):
    return axis_angle(np.array([0.0, 0.0, 1.0]), angle)


# ------------------------------------------------------------------ BVH.
class Bvh:
    """A BVH file: its hierarchy, rest offsets and motion, posed in Blender space."""

    def __init__(self, path):
        text = open(path).read()
        head, motion = text.split('MOTION')
        tokens = head.split()
        self.names, self.parents, self.offsets, self.channels, self.ends = [], [], [], [], {}
        stack, opening, i = [], None, 0
        while i < len(tokens):
            t = tokens[i]
            if t in ('ROOT', 'JOINT'):
                self.parents.append(stack[-1][1] if stack else -1)
                self.names.append(tokens[i + 1])
                self.offsets.append(np.zeros(3))
                self.channels.append([])
                opening = ('joint', len(self.names) - 1)
                i += 2
            elif t == 'End':
                opening = ('end', stack[-1][1])
                i += 2
            elif t == '{':
                stack.append(opening)
                i += 1
            elif t == '}':
                stack.pop()
                i += 1
            elif t == 'OFFSET':
                kind, j = stack[-1]
                value = np.array([float(x) for x in tokens[i + 1:i + 4]])
                if kind == 'joint':
                    self.offsets[j] = value
                else:
                    self.ends[j] = value
                i += 4
            elif t == 'CHANNELS':
                count = int(tokens[i + 1])
                self.channels[stack[-1][1]] = tokens[i + 2:i + 2 + count]
                i += 2 + count
            else:
                i += 1
        lines = motion.strip().split('\n')
        frames = int(lines[0].split()[1])
        self.fps = 1 / float(lines[1].split()[2])
        self.motion = np.array(' '.join(lines[2:2 + frames]).split(), dtype=float).reshape(frames, -1)
        self.index = {n: k for k, n in enumerate(self.names)}
        # Rest positions (every rotation zero), in Blender space.
        rest = np.zeros((len(self.names), 3))
        for j, p in enumerate(self.parents):
            rest[j] = (rest[p] if p >= 0 else 0) + C @ self.offsets[j]
        self.rest = rest

    def point(self, name):
        """A joint's rest position, or its end site's as `<joint>.end`."""
        if name.endswith('.end'):
            j = self.index[name[:-4]]
            return self.rest[j] + C @ self.ends[j]
        return self.rest[self.index[name]]

    def pose(self, frames):
        """World rotations (F, J, 3, 3) and positions (F, J, 3) at whole frames, in Blender space."""
        data = self.motion[frames]
        count = len(frames)
        world = np.zeros((count, len(self.names), 3, 3))
        position = np.zeros((count, len(self.names), 3))
        column = 0
        axes = {'X': (1.0, 0.0, 0.0), 'Y': (0.0, 1.0, 0.0), 'Z': (0.0, 0.0, 1.0)}
        for j, channels in enumerate(self.channels):
            local = np.broadcast_to(np.identity(3), (count, 3, 3)).copy()
            offset = np.broadcast_to(self.offsets[j], (count, 3)).copy()
            for channel in channels:
                values = data[:, column]
                column += 1
                if channel.endswith('position'):
                    offset[:, 'XYZ'.index(channel[0])] = values
                else:
                    local = local @ axis_angle(np.array(axes[channel[0]]), np.radians(values))
            p = self.parents[j]
            if p < 0:
                world[:, j] = local
                position[:, j] = offset
            else:
                world[:, j] = world[:, p] @ local
                position[:, j] = position[:, p] + np.einsum('fij,fj->fi', world[:, p], offset)
        return C @ world @ C.T, position @ C.T


# Each crowd bone: the dancer's joint whose world rotation it copies, and the
# two dancer points its rest direction is measured between. Bones left out
# (fingers, thumbs, toes, props) move with their parent.
RETARGET = {
    'hips': ('Hips', 'LowerBack', 'Spine'),
    'spine': ('LowerBack', 'LowerBack', 'Spine'),
    'chest': ('Spine', 'Spine', 'Spine1'),
    'upper-chest': ('Spine1', 'Spine1', 'Neck1'),
    'neck': ('Neck', 'Neck', 'Neck1'),
    'head': ('Head', 'Head', 'Head.end'),
}
for _side, _s in (('Left', 'l'), ('Right', 'r')):
    RETARGET.update({
        f'clavicle-{_s}': (f'{_side}Shoulder', f'{_side}Shoulder', f'{_side}Arm'),
        f'upper-arm-{_s}': (f'{_side}Arm', f'{_side}Arm', f'{_side}ForeArm'),
        f'forearm-{_s}': (f'{_side}ForeArm', f'{_side}ForeArm', f'{_side}Hand'),
        f'hand-{_s}': (f'{_side}Hand', f'{_side}Hand', f'{_side}HandIndex1'),
        f'thigh-{_s}': (f'{_side}UpLeg', f'{_side}UpLeg', f'{_side}Leg'),
        f'shin-{_s}': (f'{_side}Leg', f'{_side}Leg', f'{_side}Foot'),
        f'foot-{_s}': (f'{_side}Foot', f'{_side}Foot', f'{_side}ToeBase'),
    })


# ------------------------------------------------------------------ The rig.
class Rig:
    """The crowd skeleton's rest pose, and posing it from per-bone rotations."""

    def __init__(self, skeleton):
        self.names = list(skeleton.names)
        self.index = {n: k for k, n in enumerate(self.names)}
        self.parent = [self.index.get(skeleton.parents.get(n), -1) for n in self.names]
        self.heads = np.array([skeleton.heads[n] for n in self.names], dtype=float)
        self.tails = np.array([skeleton.tails[n] for n in self.names], dtype=float)
        self.dirs = self.tails - self.heads
        self.lengths = np.linalg.norm(self.dirs, axis=1)
        self.height = skeleton.height

    def heads_from(self, d, root):
        """Posed bone heads (F, B, 3) from world rotations (F, B, 3, 3) and the hips' head (F, 3)."""
        heads = np.zeros(d.shape[:2] + (3,))
        for b, p in enumerate(self.parent):
            heads[:, b] = root if p < 0 else heads[:, p] + np.einsum('fij,j->fi', d[:, p], self.heads[b] - self.heads[p])
        return heads

    def matrices(self, d, heads):
        """Skinning matrices (F, B, 3, 4) in Blender space: posed = M @ (rest, 1)."""
        m = np.zeros(d.shape[:2] + (3, 4))
        m[..., :3] = d
        m[..., 3] = heads - np.einsum('fbij,bj->fbi', d, self.heads)
        return m

    def floor(self, d, heads):
        """
        How far to raise the pose so a foot rests on the floor: each frame's
        lowest point of either foot (ankle, ball or toe tip) against its rest
        height, taken at the 20th percentile of the frames, so a dancer on
        their toes for a moment isn't lifted off the floor for the whole loop.
        """
        lowest = np.full(len(d), np.inf)
        for s in 'lr':
            toes = self.index[f'toes-{s}']
            for bone in (f'foot-{s}', f'toes-{s}'):
                b = self.index[bone]
                lowest = np.minimum(lowest, heads[:, b, 2] - self.heads[b, 2])
            tip = heads[:, toes] + np.einsum('fij,j->fi', d[:, toes], self.dirs[toes])
            lowest = np.minimum(lowest, tip[:, 2] - self.tails[toes, 2])
        return -float(np.percentile(lowest, 20))


# ------------------------------------------------------------------ Motion capture.
def retarget(bvh, rig, frames):
    """The dancer's pose at whole frames, on the crowd rig: rotations (F, B, 3, 3) and hips (F, 3)."""
    world, position = bvh.pose(frames)
    d = np.zeros((len(frames), len(rig.names), 3, 3))
    for b, name in enumerate(rig.names):
        mapped = RETARGET.get(name)
        if mapped is None:
            d[:, b] = d[:, rig.parent[b]]
            continue
        joint, start, end = mapped
        turn = between(bvh.point(end) - bvh.point(start), rig.dirs[b])
        d[:, b] = world[:, bvh.index[joint]] @ turn.T
    leg = lambda points: sum(np.linalg.norm(points[k + 1] - points[k]) for k in range(len(points) - 1))  # noqa: E731
    scale = leg([rig.heads[rig.index['thigh-l']], rig.heads[rig.index['shin-l']], rig.heads[rig.index['foot-l']]]) / leg([bvh.point('LeftUpLeg'), bvh.point('LeftLeg'), bvh.point('LeftFoot')])
    hips = position[:, bvh.index['Hips']] * scale
    return d, hips


def features(rig, d, hips):
    """Each frame's pose, turned to face one way and centred on the hips: (F, B * 3)."""
    heads = rig.heads_from(d, hips)
    turn = rz(-yaw(d[:, 0]))
    local = np.einsum('fij,fbj->fbi', turn, heads - hips[:, None] * np.array([1, 1, 0]))
    return local.reshape(len(d), -1)


def tempo(hips_z, fps, bpm_range):
    """
    The beat periods (in frames) worth trying: the bounce of the hips' period
    if it clearly repeats within the range, or else every tempo in the range,
    so the loop search picks the one whose ends match best.
    """
    window = max(int(fps * 0.75), 3)
    signal = (hips_z - np.convolve(hips_z, np.ones(window) / window, mode='same'))[window // 2:-(window // 2)]
    low, high = int(fps * 60 / bpm_range[1]), int(fps * 60 / bpm_range[0]) + 1
    energy = float((signal * signal).mean()) or 1.0
    lags = [lag for lag in range(low, high) if lag < len(signal) - 1]
    scores = np.array([float((signal[:-lag] * signal[lag:]).mean()) / energy for lag in lags])
    if len(scores) and scores.max() >= 0.4:
        best = lags[int(np.argmax(scores))]
        return [best * k for k in (0.98, 0.99, 1.0, 1.01, 1.02)], True
    return [fps * 60 / bpm for bpm in np.arange(bpm_range[0], bpm_range[1] + 0.5, 1.0)], False


def find_loop(f, velocity, periods, beats, calm=0.0):
    """
    The start frame and length of the best loop: the ends match in pose and
    speed. `calm` also favours stretches with less movement (for idling).
    """
    best = None
    moving = np.concatenate([[0.0], np.cumsum(np.abs(velocity).mean(axis=1))])
    lengths = sorted({int(round(beats * period)) for period in periods})
    for length in lengths:
        starts = np.arange(0, len(f) - length)
        if len(starts) == 0:
            continue
        cost = np.abs(f[starts] - f[starts + length]).mean(axis=1) + 0.6 * np.abs(velocity[starts] - velocity[starts + length]).mean(axis=1)
        cost = cost + calm * (moving[starts + length] - moving[starts]) / length
        k = int(np.argmin(cost))
        if best is None or cost[k] < best[0]:
            best = (float(cost[k]), int(starts[k]), length)
    return best


def sample(d, hips, times):
    """The pose at fractional frames, blending the frames either side."""
    low = np.floor(times).astype(int)
    high = np.minimum(low + 1, len(d) - 1)
    t = (times - low)[:, None, None, None]
    rotations = orthonormal(d[low] * (1 - t) + d[high] * t)
    return rotations, hips[low] * (1 - t[:, 0, 0]) + hips[high] * t[:, 0, 0]


def make_loop(rig, d, hips, travel=False):
    """
    Turns a sampled stretch (N + 1 frames, the last the same moment as the
    first) into a seamless loop of N frames: takes out the turn and travel
    across it, faces the Booth (-Y) on average, centres it, spreads the rest
    of the seam over the loop and stands it on the floor. Returns rotations,
    hips and how far the dancer travelled in metres (forwards, sideways).
    """
    n = len(d) - 1
    ramp = np.arange(n + 1) / n
    # Turn: undo the drift in heading across the loop, about the hips.
    heading = np.unwrap(yaw(d[:, 0]))
    undo = rz(-(heading[n] - heading[0]) * ramp)
    pivot = hips * np.array([1, 1, 0])
    d = np.einsum('fij,fbjk->fbik', undo, d)
    hips = np.einsum('fij,fj->fi', undo, hips - pivot) + pivot
    # Travel: take it out, keeping its length and direction (relative to the facing) for walks.
    moved = (hips[n] - hips[0]) * np.array([1, 1, 0])
    hips = hips - moved * ramp[:, None]
    # Face the Booth on average, and centre on the rest pose's hips.
    face = rz(-float(np.angle(np.exp(1j * np.unwrap(yaw(d[:, 0]))).mean())))
    d = np.einsum('ij,fbjk->fbik', face, d)
    hips = hips @ face.T
    moved = face @ moved
    hips = hips - hips[:n].mean(axis=0) * np.array([1, 1, 0]) + rig.heads[0] * np.array([1, 1, 0])
    # Close the seam: each bone turns a share of what is left, in its rest frame.
    axis, angle = to_axis_angle(np.einsum('bji,bjk->bik', d[n], d[0]))
    d = d @ axis_angle(np.broadcast_to(axis, (n + 1,) + axis.shape), angle[None] * ramp[:, None])
    hips = hips + (hips[0] - hips[n]) * ramp[:, None]
    d, hips = d[:n], hips[:n]
    hips[:, 2] += rig.floor(d, rig.heads_from(d, hips))
    distance = (float(-moved[1]), float(moved[0])) if travel else (0.0, 0.0)
    return d, hips, distance


def mocap_clip(rig, bvh, spec):
    """Cuts one motion-capture clip into a seamless loop. Returns its rotations, hips and what was found."""
    first, last = (int(s * bvh.fps) for s in spec['seconds'])
    last = min(last, len(bvh.motion) - 2)
    frames = np.arange(first, last)
    d, hips = retarget(bvh, rig, frames)
    f = features(rig, d, hips)
    step = max(1, int(bvh.fps / 30))
    velocity = np.zeros_like(f)
    velocity[step:-step] = (f[2 * step:] - f[:-2 * step]) * (bvh.fps / (2 * step)) * 0.1
    if 'bpm' in spec:
        periods, bounce = [bvh.fps * 60 / spec['bpm']], False
    else:
        periods, bounce = tempo(hips[:, 2], bvh.fps, spec.get('range', (100, 135)))
    found_loop = find_loop(f, velocity, periods, spec['beats'], spec.get('calm', 0.0))
    if found_loop is None:
        raise ValueError(f'CMU {spec["clip"]}: {len(f) / bvh.fps:.1f} s searched is too short for {spec["beats"]} beats')
    cost, start, length = found_loop
    count = spec['beats'] * FRAMES_PER_BEAT
    times = start + np.arange(count + 1) * length / count
    d, hips = sample(d, hips, times)
    d, hips, moved = make_loop(rig, d, hips, travel=spec.get('travel', False))
    bpm = 60 * spec['beats'] * bvh.fps / length
    found = {
        'seconds': [round((first + start) / bvh.fps, 3), round((first + start + length) / bvh.fps, 3)],
        'bpm': round(bpm, 2),
        'seamCost': round(cost, 4),
        'tempoFrom': 'given' if 'bpm' in spec else ('the bounce of the hips' if bounce else 'the best seam'),
    }
    if spec.get('travel'):
        found['metresPerBeat'] = round(math.hypot(*moved) / spec['beats'], 4)
    return d, hips, found


# ------------------------------------------------------------------ Keyed by hand.
def wave(t, beats, cycles=1.0, phase=0.0):
    """A sine with a whole number of cycles over the loop (so it loops), t in beats."""
    return math.sin(2 * math.pi * (cycles * t / beats + phase))


def bump(t, period=1.0, at=0.0, width=0.35):
    """A smooth pulse once a period (in beats), peaking at `at`: 0 to 1."""
    x = ((t - at) / period + 0.5) % 1.0 - 0.5
    return max(0.0, math.cos(math.pi * x / width)) ** 2 if abs(x) < width else 0.0


def unit(*v):
    v = np.array(v, dtype=float)
    return v / np.linalg.norm(v)


def curve(t, period, keys):
    """
    A smooth loop through keyed values, as an animator's curve: `keys` is
    [(beat, value), ...] over a loop `period` beats long, in any order (values
    may be vectors). Between keys it is a monotone cubic (Fritsch-Carlson), so
    it eases in and out of each high and low without overshooting it, and
    the loop's last key runs smoothly into its first. A key given as
    (beat, value, slope) fixes its slope (value a beat), for a push or an
    impact that hits a key at speed.
    """
    keys = sorted(((k[0] % period,) + tuple(k[1:]) for k in keys), key=lambda k: k[0])
    n = len(keys)
    times = [k[0] for k in keys]
    values = [np.asarray(k[1], dtype=float) for k in keys]
    x = (t - times[0]) % period + times[0]
    # The keys either side, wrapping round the loop.
    i = max(k for k in range(n) if times[k] <= x)
    j = (i + 1) % n
    t0, t1 = times[i], times[j] + (period if j == 0 else 0.0)
    h = t1 - t0

    def slope(k):
        if len(keys[k]) > 2:
            return np.asarray(keys[k][2], dtype=float)
        a, b = (k - 1) % n, (k + 1) % n
        ta = times[a] - (period if a > k else 0.0)
        tb = times[b] + (period if b < k else 0.0)
        h0, h1 = times[k] - ta, tb - times[k]
        d0, d1 = (values[k] - values[a]) / h0, (values[b] - values[k]) / h1
        w0, w1 = 2 * h1 + h0, h1 + 2 * h0
        with np.errstate(divide='ignore', invalid='ignore'):
            m = (w0 + w1) / (w0 / d0 + w1 / d1)
        return np.where(d0 * d1 > 0, np.nan_to_num(m), 0.0)

    s = (x - t0) / h
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    out = h00 * values[i] + h10 * h * slope(i) + h01 * values[j] + h11 * h * slope(j)
    return out if out.ndim else float(out)


def smooth(x):
    """Smootherstep from 0 to 1 as x goes 0 to 1 (clamped): eases in and out with no jerk."""
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def frame_map(a0, b0, a1, b1):
    """The rotation taking direction a0 on to a1 and, about it, b0 on to b1 (b's square to a)."""
    def frame(a, b):
        a = a / np.linalg.norm(a)
        b = b - (b @ a) * a
        b = b / np.linalg.norm(b)
        return np.stack([a, b, np.cross(a, b)], axis=1)
    return frame(a1, b1) @ frame(a0, b0).T


def mirror(v):
    return np.asarray(v, dtype=float) * np.array([-1.0, 1.0, 1.0])


class Pose:
    """
    One keyed pose, in the rest pose's axes (X the person's left, -Y towards
    the Booth, Z up). `rot` turns a bone relative to its parent (degrees,
    Rz @ Ry @ Rx); `aim` points a limb bone along a direction in its anchor's
    rest frame (the upper chest for arms, the hips for legs). With `feet`,
    the legs reach down to the ankles' rest places (moved by `step`).
    """

    def __init__(self):
        self.root = np.zeros(3)
        self.turn = 0.0
        self.tilt = np.zeros(3)
        self.rots = {}
        self.aims = {}
        self.twists = {}
        self.steps = {'l': np.zeros(3), 'r': np.zeros(3)}
        self.feet = True
        self.reaches = {}
        self.rolls = None  # with heel rolls, the legs bend on a true knee hinge (the Music Moments)

    def reach(self, side, wrist, pole, fingers=None, palm=None, curl=12.0, share=0.5, frame='chest', thumb=None):
        """
        Puts the left wrist (side 'l'), the right (side 'r', mirrored) or both
        at `wrist`, a point in the rest pose's coordinates, carried with the
        upper chest (frame 'chest'), with the hips' travel and turn only
        (frame 'root'), or hung from the shoulder wherever it is, upright
        (frame 'shoulder'), the elbow bending towards `pole`. With `fingers` and
        `palm` (directions in the same frame), the hand points its fingers and
        turns its palm that way, the forearm taking `share` of the roll so the
        wrist doesn't wring. `curl` bends the fingers towards the palm, in
        degrees, and `thumb` the thumb (by default 0.4 of `curl`; negative
        opens it away from the palm).
        """
        spec = {'wrist': np.asarray(wrist, dtype=float), 'pole': np.asarray(pole, dtype=float), 'fingers': fingers, 'palm': palm, 'curl': curl, 'share': share, 'frame': frame, 'thumb': curl * 0.4 if thumb is None else thumb}
        if side in ('l', 'both'):
            self.reaches['l'] = spec
        if side in ('r', 'both'):
            self.reaches['r'] = {**spec, 'wrist': mirror(wrist), 'pole': mirror(pole), 'fingers': None if fingers is None else mirror(fingers), 'palm': None if palm is None else mirror(palm)}
        return self

    def roll(self, side, degrees, toes=0.0):
        """
        Lifts a heel `degrees`, the foot turning about the ball, which stays
        put (with `step` z, the ball lifts too: the foot pointed in the air).
        `toes`: how much of the turn the toes keep (0 flat on the floor, 1 in
        line with the foot).
        """
        if self.rolls is None:
            self.rolls = {'l': (0.0, 0.0), 'r': (0.0, 0.0)}
        self.rolls[side] = (float(degrees), float(toes))
        return self

    def rot(self, bone, x=0.0, y=0.0, z=0.0, side=None):
        """Turns `bone`, or with a side `<bone>-l`, `<bone>-r` (mirrored) or both."""
        if side is None:
            self.rots[bone] = euler(x, y, z)
        if side in ('l', 'both'):
            self.rots[f'{bone}-l'] = euler(x, y, z)
        if side in ('r', 'both'):
            self.rots[f'{bone}-r'] = euler(x, -y, -z)
        return self

    def aim(self, bone, direction, side='l'):
        """Points `<bone>-l` (and with side='both' `<bone>-r`, mirrored; side='r' mirrors on to the right only)."""
        v = unit(*direction)
        mirrored = v * np.array([-1, 1, 1])
        if side in ('l', 'both'):
            self.aims[f'{bone}-l'] = v
        if side in ('r', 'both'):
            self.aims[f'{bone}-r'] = mirrored
        return self

    def twist(self, bone, degrees, side='both'):
        """Rolls `<bone>-l` (and mirrored `<bone>-r`) about its own length."""
        if side in ('l', 'both'):
            self.twists[f'{bone}-l'] = degrees
        if side in ('r', 'both'):
            self.twists[f'{bone}-r'] = -degrees
        return self

    def step(self, side, x=0.0, y=0.0, z=0.0):
        self.steps[side] = np.array([x, y, z], dtype=float)
        return self


LEG_BONES = ('thigh', 'shin')


def solve(rig, pose):
    """A Pose's per-bone world rotations (B, 3, 3) and hips head (3)."""
    b_count = len(rig.names)
    d = np.zeros((b_count, 3, 3))
    turn = rz(math.radians(pose.turn))
    hips_head = rig.heads[0] + pose.root
    for b, name in enumerate(rig.names):
        p = rig.parent[b]
        if p < 0:
            d[b] = turn @ euler(*pose.tilt)
        elif name in pose.aims:
            anchor = d[0] if name.startswith(LEG_BONES) else d[rig.index['upper-chest']]
            d[b] = anchor @ between(rig.dirs[b], pose.aims[name])
        else:
            d[b] = d[p]
        if name in pose.rots:
            d[b] = d[b] @ pose.rots[name]
        if name in pose.twists:
            d[b] = d[b] @ axis_angle(rig.dirs[b] / rig.lengths[b], math.radians(pose.twists[name]))
    if pose.feet and pose.rolls is not None:
        hinged_legs(rig, pose, d, hips_head, turn)
    elif pose.feet:
        heads = rig.heads_from(d[None], hips_head[None])[0]
        forward = turn @ np.array([0.0, -1.0, 0.0])
        for s in 'lr':
            thigh, shin, foot = (rig.index[f'{n}-{s}'] for n in ('thigh', 'shin', 'foot'))
            hip = heads[thigh]
            pivot = rig.heads[0] * np.array([1, 1, 0])
            ankle = turn @ (rig.heads[foot] + pose.steps[s] - pivot) + pivot
            l1, l2 = rig.lengths[thigh], rig.lengths[shin]
            reach = ankle - hip
            dist = float(np.clip(np.linalg.norm(reach), abs(l1 - l2) + 1e-4, (l1 + l2) * 0.9995))
            u = reach / np.linalg.norm(reach)
            outward = turn @ np.array([0.18 if s == 'l' else -0.18, 0.0, 0.0])
            pole = forward + outward
            pole = pole - (pole @ u) * u
            pole /= np.linalg.norm(pole)
            a = math.acos(np.clip((l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist), -1, 1))
            knee = hip + l1 * (math.cos(a) * u + math.sin(a) * pole)
            end = hip + u * dist
            d[thigh] = between(turn @ rig.dirs[thigh], knee - hip) @ turn
            d[shin] = between(turn @ rig.dirs[shin], end - knee) @ turn
            d[foot] = turn @ euler(x=min(pose.steps[s][2], 0.2) * 250)  # a raised foot points its toes down a little
            d[rig.index[f'toes-{s}']] = d[foot]
    if pose.reaches:
        reach_arms(rig, pose, d, hips_head, turn)
    return d, hips_head


def two_bone(start, target, l1, l2, pole):
    """Two-bone IK: the middle joint and end, the chain bending towards `pole`, and the hinge's axis."""
    reach = target - start
    dist = float(np.clip(np.linalg.norm(reach), abs(l1 - l2) + 1e-4, (l1 + l2) * 0.9995))
    u = reach / np.linalg.norm(reach)
    p = pole - (pole @ u) * u
    p /= np.linalg.norm(p)
    a = math.acos(np.clip((l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist), -1, 1))
    middle = start + l1 * (math.cos(a) * u + math.sin(a) * p)
    hinge = np.cross(p, u)
    return middle, start + u * dist, hinge / np.linalg.norm(hinge)


def hinged_legs(rig, pose, d, hips_head, turn):
    """
    The Music Moments' legs: each ankle reaches its place, with the heel
    rolled up about the ball of the foot, and the thigh and shin turn on one
    knee hinge (square to the leg's plane), so the knee bends cleanly however
    deep the crouch.
    """
    heads = rig.heads_from(d[None], hips_head[None])[0]
    forward = turn @ np.array([0.0, -1.0, 0.0])
    pivot = rig.heads[0] * np.array([1, 1, 0])
    for s in 'lr':
        thigh, shin, foot, toes = (rig.index[f'{n}-{s}'] for n in ('thigh', 'shin', 'foot', 'toes'))
        degrees, toes_keep = pose.rolls[s]
        lift = euler(x=degrees)  # toes down
        ball = rig.heads[toes] + pose.steps[s]
        ankle = turn @ (ball + lift @ (rig.heads[foot] - rig.heads[toes]) - pivot) + pivot
        outward = turn @ np.array([0.18 if s == 'l' else -0.18, 0.0, 0.0])
        pole = forward + outward
        hip = heads[thigh]
        knee, end, hinge = two_bone(hip, ankle, rig.lengths[thigh], rig.lengths[shin], pole)
        # The rest leg's hinge, from the same pole, so a straight leg is the rest pose.
        rest_pole = np.array([0.0, -1.0, 0.0]) + np.array([0.18 if s == 'l' else -0.18, 0.0, 0.0])
        _, _, rest_hinge = two_bone(rig.heads[thigh], rig.heads[foot], rig.lengths[thigh], rig.lengths[shin], rest_pole)
        d[thigh] = frame_map(rig.dirs[thigh], rest_hinge, knee - hip, hinge)
        d[shin] = frame_map(rig.dirs[shin], rest_hinge, end - knee, hinge)
        d[foot] = turn @ lift
        d[toes] = turn @ euler(x=degrees * toes_keep)


def find_palms(rig, positions, joints, weights):
    """
    Which way each palm faces in the rest pose, from the body mesh: the
    normal of the flat of the hand (its vertices' least spread), on the side
    the fingers curl towards. Stored on the rig for palm_normal().
    """
    dominant = joints[np.arange(len(positions)), np.argmax(weights, axis=1)]
    rig.palms = {}
    for s in 'lr':
        hand, fingers = rig.index[f'hand-{s}'], rig.index[f'fingers-{s}']
        points = positions[np.isin(dominant, (hand, fingers))]
        centred = points - points.mean(axis=0)
        n = np.linalg.eigh(centred.T @ centred)[1][:, 0]
        along = rig.dirs[hand] / rig.lengths[hand]
        curl = rig.dirs[fingers] / rig.lengths[fingers] - along
        n = n - (n @ along) * along
        n /= np.linalg.norm(n)
        rig.palms[s] = n if n @ curl > 0 else -n
    return rig.palms


def palm_normal(rig, side, d_hand=None):
    """The way the palm faces (unit), at rest or turned by the hand's world rotation (find_palms first)."""
    n = rig.palms[side]
    return n if d_hand is None else d_hand @ n


def reach_arms(rig, pose, d, hips_head, turn):
    """Arm IK for the Pose's reaches: the upper arm and forearm on one elbow hinge, then the hand's aim."""
    heads = rig.heads_from(d[None], hips_head[None])[0]
    uc = rig.index['upper-chest']
    for s, r in pose.reaches.items():
        upper, fore, hand = (rig.index[f'{n}-{s}'] for n in ('upper-arm', 'forearm', 'hand'))
        if r['frame'] == 'chest':
            frame, origin, rest_origin = d[uc], heads[uc], rig.heads[uc]
        elif r['frame'] == 'shoulder':
            frame, origin, rest_origin = turn, heads[upper], rig.heads[upper]
        else:
            pivot = rig.heads[0] * np.array([1, 1, 0])
            frame, origin, rest_origin = turn, pivot + hips_head - rig.heads[0], pivot
        target = origin + frame @ (r['wrist'] - rest_origin)
        shoulder = heads[upper]
        elbow, wrist, hinge = two_bone(shoulder, target, rig.lengths[upper], rig.lengths[fore], frame @ r['pole'])
        rest_hinge = np.cross(rig.dirs[upper], rig.dirs[fore])
        d[upper] = frame_map(rig.dirs[upper], rest_hinge, elbow - shoulder, hinge)
        d[fore] = frame_map(rig.dirs[fore], rest_hinge, wrist - elbow, hinge)
        if r['fingers'] is not None:
            # The hand's aim: fingers and palm. The forearm rolls part of the way.
            want = frame_map(rig.dirs[hand], palm_normal(rig, s), frame @ np.asarray(r['fingers'], dtype=float), frame @ np.asarray(r['palm'], dtype=float))
            along = (wrist - elbow) / np.linalg.norm(wrist - elbow)
            have = d[fore] @ palm_normal(rig, s)
            goal = want @ palm_normal(rig, s)
            have, goal = have - (have @ along) * along, goal - (goal @ along) * along
            angle = math.atan2(np.cross(have, goal) @ along, have @ goal)
            d[fore] = axis_angle(along, r['share'] * angle) @ d[fore]
            d[hand] = want
        else:
            d[hand] = d[fore] @ pose.rots.get(f'hand-{s}', np.identity(3))
        # The fingers curl towards the palm, the thumb a little; the prop grip follows the hand.
        n = palm_normal(rig, s, d[hand])
        along = d[hand] @ (rig.dirs[hand] / rig.lengths[hand])
        bend = np.cross(along, n)
        d[rig.index[f'fingers-{s}']] = axis_angle(bend, math.radians(r['curl'])) @ d[hand]
        # The thumb folds across towards the palm, about its own axis: about the
        # fingers' it would swing out sideways from a fist.
        thumb = rig.index[f'thumb-{s}']
        thumb_along = d[hand] @ (rig.dirs[thumb] / rig.lengths[thumb])
        lateral = thumb_along - (thumb_along @ along) * along  # how far it sticks out from the hand's line
        thumb_bend = np.cross(lateral, n)  # turning that towards the palm folds it across
        thumb_bend = thumb_bend / max(np.linalg.norm(thumb_bend), 1e-9)
        if r['thumb'] >= 0:
            d[thumb] = axis_angle(thumb_bend, math.radians(1.6 * r['thumb'])) @ d[hand]
        else:  # opened away from the palm, as the Music Moments' claps were keyed
            d[thumb] = axis_angle(bend, math.radians(r['thumb'])) @ d[hand]
        d[rig.index[f'prop-hand-{s}']] = d[hand]


def keyed_clip(rig, beats, keys):
    """A hand-keyed loop: `keys(t)` gives the Pose at t beats. Returns rotations and hips."""
    count = beats * FRAMES_PER_BEAT
    d = np.zeros((count, len(rig.names), 3, 3))
    hips = np.zeros((count, 3))
    for i in range(count):
        d[i], hips[i] = solve(rig, keys(i / FRAMES_PER_BEAT))
    return d, hips


# The arms' and legs' rest directions are worked out from the skeleton, so
# keyed poses can say "this much from rest" as well as "point here".
def arms_down(p, side='both', out=0.18, forward=0.08):
    p.aim('upper-arm', (out, -forward, -1), side)
    p.aim('forearm', (out * 0.6, -forward - 0.25, -1), side)
    return p


def idle(p, t, beats, sway=1.0, seed=0.0):
    """A weight shift from foot to foot and a breath, under everything else."""
    shift = wave(t, beats, 1, seed)
    p.root = p.root + np.array([0.025 * sway * shift, 0.0, -0.01 - 0.008 * abs(shift)])
    p.tilt = p.tilt + np.array([0.0, -2.0 * sway * shift, 0.0])
    p.rot('spine', y=1.5 * sway * shift)
    p.rot('chest', x=1.0 * wave(t, beats, 2, seed + 0.25))
    return p


def keyed(name, beats):
    """The hand-keyed clips: name -> keys(t) for t in beats."""

    def nod(t):
        p = Pose()
        down = bump(t, 1, 0.0, 0.45)
        p.root = np.array([0.0, 0.0, -0.035 * down])
        p.tilt = np.array([2.0 * down, 0.0, 0.0])
        p.rot('neck', x=10 * down)
        p.rot('head', x=12 * down - 3, z=4 * wave(t, beats, 1))
        arms_down(p)
        p.aim('forearm', (0.15, -0.6, -0.8), 'both')
        return p

    def two_step(t):
        p = Pose()
        side = wave(t, beats, 1)  # one step left, one step right over 4 beats
        down = bump(t, 1, 0.0, 0.45)
        p.root = np.array([0.09 * side, 0.0, -0.035 * down - 0.015])
        p.tilt = np.array([0.0, -5 * side, 8 * side])
        lift = 0.035 * max(0.0, math.sin(4 * math.pi * t / beats))  # the trailing foot comes up as it steps in
        p.step('l', x=0.14 * max(side, 0) - 0.03, z=lift if side < 0 else 0.0)
        p.step('r', x=0.14 * min(side, 0) + 0.03, z=lift if side > 0 else 0.0)
        p.rot('chest', z=-6 * side)
        p.rot('head', x=6 * down, z=-4 * side)
        swing = wave(t, beats, 2)
        p.aim('upper-arm', (0.25, -0.45 * swing - 0.1, -1), 'l')
        p.aim('upper-arm', (0.25, 0.45 * swing - 0.1, -1), 'r')
        p.aim('forearm', (0.05, -1.0, -0.2), 'both')
        return p

    def bob_clap(t):
        p = Pose()
        down = bump(t, 1, 0.0, 0.45)
        p.root = np.array([0.0, 0.0, -0.04 * down])
        p.rot('head', x=8 * down)
        p.rot('chest', z=5 * wave(t, beats, 1))
        clap = bump(t, 2, 1.0, 0.3)
        spread = 1 - clap
        p.aim('upper-arm', (0.25 + 0.1 * spread, -0.75, -0.45), 'both')
        p.aim('forearm', (-0.55 + 0.6 * spread, -0.8, 0.25), 'both')
        p.twist('forearm', 70)
        p.twist('hand', 20)
        return p

    def jump_hands_up(t):
        p = Pose()
        air = bump(t, 1, 0.5, 0.3)
        crouch = bump(t, 1, 0.0, 0.3)
        p.root = np.array([0.0, 0.0, 0.16 * air - 0.08 * crouch])
        p.step('l', z=0.16 * air)
        p.step('r', z=0.16 * air)
        p.rot('head', x=-12 + 8 * crouch)
        p.rot('spine', x=-4 + 8 * crouch)
        pump = bump(t, 1, 0.5, 0.4)
        p.aim('upper-arm', (0.35, -0.1, 0.9), 'both')
        p.aim('forearm', (0.15 + 0.15 * pump, -0.1, 1), 'both')
        p.rot('hand', x=-20, side='both')
        return p

    def fist_pump(t):
        p = Pose()
        down = bump(t, 1, 0.0, 0.4)
        p.root = np.array([0.0, 0.0, -0.05 * down])
        p.rot('head', x=10 * down - 6)
        pump = bump(t, 1, 0.0, 0.3)
        p.aim('upper-arm', (0.25, -0.35, 0.85 - 0.25 * pump), 'r')
        p.aim('forearm', (0.0, -0.2, 1.0), 'r')
        p.rot('hand', x=-40, side='r')
        arms_down(p, 'l')
        p.aim('forearm', (0.1, -0.7, -0.6), 'l')
        return p

    def pogo(t):
        p = Pose()
        air = bump(t, 1, 0.5, 0.32)
        crouch = bump(t, 1, 0.0, 0.3)
        p.root = np.array([0.0, 0.0, 0.13 * air - 0.07 * crouch])
        p.step('l', z=0.13 * air)
        p.step('r', z=0.13 * air)
        p.rot('head', x=10 * crouch - 6)
        wave_arm = wave(t, beats, 2)
        p.aim('upper-arm', (0.3, -0.2, 0.9), 'both')
        p.aim('forearm', (0.2 + 0.25 * wave_arm, -0.2, 1), 'l')
        p.aim('forearm', (0.2 - 0.25 * wave_arm, -0.2, 1), 'r')
        return p

    def boo(t):
        p = idle(Pose(), t, beats, 0.6)
        shake = wave(t, beats, beats)  # thumbs shaking on every beat
        p.tilt = p.tilt + np.array([4.0, 0.0, 0.0])
        p.rot('head', x=-6, z=5 * wave(t, beats, 1))
        p.aim('upper-arm', (0.6, -0.75, -0.25 + 0.05 * shake), 'both')
        p.aim('forearm', (0.35, -0.9, -0.2 + 0.12 * shake), 'both')
        p.twist('forearm', 80)
        p.twist('hand', 40)
        p.root = p.root + np.array([0.0, 0.0, -0.02 * bump(t, 1, 0.0, 0.3)])
        return p

    def turn_away(t):
        p = idle(Pose(), t, beats, 0.7)
        p.turn = 155 + 6 * wave(t, beats, 1)
        p.rot('head', z=-20 * max(0.0, wave(t, beats, 1, 0.1)))
        arms_down(p)
        p.aim('forearm', (-0.3, -0.8, 0.0), 'both')  # arms folded
        p.aim('upper-arm', (0.3, -0.5, -0.8), 'both')
        return p

    def look_aside(t):
        p = idle(Pose(), t, beats, 0.5)
        look = wave(t, beats, 1)
        p.rot('neck', z=25 * look)
        p.rot('head', z=30 * look, x=4)
        p.rot('chest', z=10 * look)
        arms_down(p)
        return p

    def murmur(t):
        p = idle(Pose(), t, beats, 1.0, 0.3)
        lean = wave(t, beats, 1, 0.25)
        p.rot('chest', z=8 * lean, y=-4 * max(lean, 0))
        p.rot('head', z=25 * lean, y=-10 * max(lean, 0), x=6 * wave(t, beats, 4))
        p.aim('upper-arm', (0.3, -0.55, -0.8), 'both')
        p.aim('forearm', (-0.35, -0.85, 0.05), 'l')
        p.aim('forearm', (-0.35, -0.85, 0.12), 'r')
        return p

    def cheer(t):
        p = Pose()
        down = bump(t, 1, 0.0, 0.4)
        p.root = np.array([0.0, 0.0, -0.05 * down])
        shake = wave(t, beats, beats * 2)
        p.rot('head', x=-15)
        p.rot('spine', x=-4)
        p.aim('upper-arm', (0.45, -0.15, 0.85), 'both')
        p.aim('forearm', (0.35 + 0.12 * shake, -0.15, 0.9), 'l')
        p.aim('forearm', (0.35 - 0.12 * shake, -0.15, 0.9), 'r')
        p.rot('hand', x=-30, side='both')
        return p

    def phone(t):
        p = idle(Pose(), t, beats, 0.4)
        p.aim('upper-arm', (0.15, -0.75, 0.55 + 0.03 * wave(t, beats, 1)), 'r')
        p.aim('forearm', (-0.05, -0.55, 0.85), 'r')
        p.rot('hand', x=-75, y=0, z=0, side='r')
        p.rot('head', x=-12)
        arms_down(p, 'l')
        return p

    def lighter(t):
        p = idle(Pose(), t, beats, 0.3)
        sway = wave(t, beats, 1)
        p.aim('upper-arm', (0.25 + 0.2 * sway, -0.25, 0.95), 'l')
        p.aim('forearm', (0.2 + 0.3 * sway, -0.2, 1.0), 'l')
        p.rot('hand', x=-10, side='l')
        p.tilt = p.tilt + np.array([0.0, 4 * sway, 0.0])
        p.rot('head', x=-8, z=-8 * sway)
        arms_down(p, 'r')
        return p

    def crowd_surf(t):
        p = Pose()
        p.feet = False
        bob = wave(t, beats, 2)
        roll = wave(t, beats, 1)
        # Lying back on the crowd's hands: the hips up at hand height, tipped back.
        p.root = np.array([0.0, 0.25, 0.8 + 0.04 * bob])
        p.tilt = np.array([-80.0 + 3 * bob, 6 * roll, 0.0])
        p.rot('head', x=10, z=10 * roll)
        p.aim('upper-arm', (0.95, 0.05, 0.25 + 0.15 * bob), 'both')
        p.aim('forearm', (0.8, -0.1, 0.55), 'both')
        p.aim('thigh', (0.12, -0.1, -1), 'both')
        p.aim('shin', (0.15, 0.1, -1), 'both')
        p.rot('foot', x=-30, side='both')
        return p

    def shout(t):
        p = idle(Pose(), t, beats, 0.4)
        shake = bump(t, 1, 0.0, 0.35)
        p.tilt = p.tilt + np.array([8.0, 0.0, 0.0])
        p.rot('head', x=-14 + 6 * shake)
        p.rot('neck', x=6)
        p.aim('upper-arm', (0.2, -0.85, 0.35 + 0.15 * shake), 'r')
        p.aim('forearm', (0.05, -0.75, 0.6 + 0.2 * shake), 'r')
        p.rot('hand', x=-30, side='r')
        p.aim('upper-arm', (0.25, -0.35, -0.85), 'l')
        p.aim('forearm', (-0.05, -0.55, 0.3), 'l')  # a hand cupped to the mouth
        return p

    def stand_side(t):
        p = idle(Pose(), t, beats, 0.8, 0.6)
        p.rot('head', z=12 * wave(t, beats, 1, 0.3), x=3)
        p.aim('upper-arm', (0.3, -0.45, -0.85), 'both')
        p.aim('forearm', (-0.55, -0.8, 0.15), 'l')  # arms folded
        p.aim('forearm', (-0.6, -0.75, 0.22), 'r')
        return p


    # ---------------------------------------------- Dance Styles (app issue #164).
    # Each style has its own loops in the nodding, dancing and jumping Energy
    # Groups, played in place of the general club loops while a Track of a
    # Genre that has a style leads. Every jumping set has a hands-up loop.
    def arms(p, side, upper, fore):
        p.aim('upper-arm', upper, side)
        p.aim('forearm', fore, side)

    def conga_hands(p):
        """Both hands forward at shoulder height, as on the shoulders of the person in front."""
        arms(p, 'both', (0.12, -1.0, -0.22), (0.0, -1.0, 0.02))
        p.rot('hand', x=25, side='both')

    # Drum and bass: the skank.
    def skank_nod(t):
        p = Pose()
        down = bump(t, 1, 0.0, 0.4)
        roll = wave(t, beats, beats / 2)  # a shoulder forward each beat, left then right
        p.root = np.array([0.0, 0.0, -0.03 * down - 0.02])
        p.tilt = np.array([8.0 + 3 * down, 0.0, 0.0])
        p.rot('neck', x=8 * down)
        p.rot('head', x=14 * down - 4)
        p.rot('chest', z=10 * roll, y=3 * roll)
        p.step('l', z=0.035 * bump(t, 2, 0.5, 0.3))
        p.step('r', z=0.035 * bump(t, 2, 1.5, 0.3))
        arms(p, 'l', (0.3, -0.3 - 0.2 * roll, -0.85), (0.05, -0.95, 0.15))
        arms(p, 'r', (0.3, -0.3 + 0.2 * roll, -0.85), (0.05, -0.95, 0.15))
        return p

    def skank(t):
        p = Pose()
        # A knee up on every beat, left then right, kicking the foot a little out; the body bounces twice a beat.
        lk = bump(t, 2, 0.0, 0.32)
        rk = bump(t, 2, 1.0, 0.32)
        bounce = bump(t, 0.5, 0.25, 0.3)
        p.root = np.array([0.035 * (rk - lk), 0.0, -0.05 + 0.02 * bounce])
        p.tilt = np.array([16.0, 4 * (lk - rk), 8 * (lk - rk)])
        p.step('l', x=0.05 * lk, y=-0.1 * lk, z=0.2 * lk)
        p.step('r', x=-0.05 * rk, y=-0.1 * rk, z=0.2 * rk)
        p.rot('head', x=10 * bump(t, 1, 0.0, 0.4) - 10)
        # The arms pump against the knees, elbows bent.
        arms(p, 'l', (0.35, -0.2 + 0.55 * (rk - lk), -0.8), (0.1, -1.0, 0.3))
        arms(p, 'r', (0.35, -0.2 + 0.55 * (lk - rk), -0.8), (0.1, -1.0, 0.3))
        return p


    def gun_fingers(t):
        p = Pose()
        air = bump(t, 1, 0.5, 0.3)
        crouch = bump(t, 1, 0.0, 0.3)
        p.root = np.array([0.0, 0.0, 0.1 * air - 0.07 * crouch])
        p.step('l', z=0.1 * air)
        p.step('r', z=0.1 * air)
        p.tilt = np.array([6.0, 0.0, 0.0])
        # Gun fingers to the sky in the right hand, fired on every beat.
        fire = bump(t, 1, 0.0, 0.25)
        arms(p, 'r', (0.3, -0.25, 0.9), (0.15, -0.3 - 0.35 * fire, 1.0))
        p.rot('hand', x=-30, side='r')
        arms(p, 'l', (0.25, -0.2, -0.9), (0.1, -0.8, -0.25))
        p.rot('head', x=-6 + 10 * crouch)
        return p

    def skank_hands_up(t):
        p = Pose()
        air = bump(t, 1, 0.5, 0.3)
        crouch = bump(t, 1, 0.0, 0.3)
        p.root = np.array([0.0, 0.0, 0.11 * air - 0.07 * crouch])
        p.step('l', z=0.11 * air)
        p.step('r', z=0.11 * air)
        fire = bump(t, 1, 0.0, 0.25)
        arms(p, 'both', (0.35, -0.2, 0.9), (0.2, -0.25 - 0.3 * fire, 1.0))
        p.rot('hand', x=-30, side='both')
        p.rot('head', x=-12 + 8 * crouch)
        return p

    # House: footwork.
    def jack(t):
        p = Pose()
        # The house jack: the chest thrusts forward on the beat and rolls back between, the head against it.
        pulse = bump(t, 1, 0.0, 0.45)
        back = bump(t, 1, 0.5, 0.4)
        p.root = np.array([0.0, -0.03 * pulse + 0.02 * back, -0.04 * pulse - 0.01])
        p.tilt = np.array([6 * pulse - 4 * back, 0.0, 0.0])
        p.rot('chest', x=8 * pulse - 6 * back)
        p.rot('head', x=-8 * pulse + 8 * back)
        p.step('l', z=0.03 * bump(t, 2, 0.5, 0.25))
        p.step('r', z=0.03 * bump(t, 2, 1.5, 0.25))
        arms(p, 'both', (0.25, -0.3, -0.9), (0.05, -0.9, -0.1 + 0.25 * pulse))
        return p


    def heel_toe(t):
        p = Pose()
        # One foot taps its heel forward and its toe back each beat, the left for two beats then the right.
        left = 0.5 + 0.5 * wave(t, beats, 1, 0.25)
        tap = math.sin(2 * math.pi * t)
        lift = 0.035 * abs(tap)
        p.step('l', y=-0.13 * tap * left, z=lift * left)
        p.step('r', y=-0.13 * tap * (1 - left), z=lift * (1 - left))
        p.root = np.array([0.04 * (1 - 2 * left), 0.0, -0.04 - 0.012 * abs(tap)])
        p.turn = 14 * tap * (2 * left - 1)
        p.rot('chest', z=-8 * tap * (2 * left - 1))
        arms(p, 'both', (0.35, -0.4, -0.8), (-0.2, -0.9, 0.35))
        p.rot('head', x=8 * bump(t, 1, 0.0, 0.4))
        return p

    def skip(t):
        p = Pose()
        # A hop on each beat, the free foot kicking forward, left then right.
        air = bump(t, 1, 0.5, 0.3)
        crouch = bump(t, 1, 0.0, 0.3)
        lk = bump(t, 2, 0.5, 0.4)
        rk = bump(t, 2, 1.5, 0.4)
        p.root = np.array([0.0, 0.0, 0.1 * air - 0.06 * crouch])
        p.step('l', y=-0.18 * lk, z=0.1 * air + 0.12 * lk)
        p.step('r', y=-0.18 * rk, z=0.1 * air + 0.12 * rk)
        arms(p, 'l', (0.25, -0.5 * rk + 0.3 * lk, -0.85), (0.05, -0.9, 0.1))
        arms(p, 'r', (0.25, -0.5 * lk + 0.3 * rk, -0.85), (0.05, -0.9, 0.1))
        p.rot('head', x=6 * crouch - 4)
        return p

    def house_hands_up(t):
        p = Pose()
        air = bump(t, 1, 0.5, 0.3)
        crouch = bump(t, 1, 0.0, 0.3)
        sway = wave(t, beats, beats / 2)
        p.root = np.array([0.0, 0.0, 0.09 * air - 0.06 * crouch])
        p.step('l', z=0.09 * air)
        p.step('r', z=0.09 * air)
        p.tilt = np.array([0.0, 5 * sway, 0.0])
        arms(p, 'both', (0.4, -0.15, 0.9), (0.25 + 0.25 * sway, -0.15, 1.0))
        p.rot('hand', x=-20, side='both')
        p.rot('head', x=-12 + 8 * crouch, z=6 * sway)
        return p

    # Techno: stomping.
    def stomp_nod(t):
        p = Pose()
        down = bump(t, 1, 0.0, 0.4)
        p.root = np.array([0.03 * wave(t, beats, beats / 2), 0.0, -0.05 * down - 0.03])
        p.tilt = np.array([12 + 4 * down, 0.0, 0.0])
        p.rot('neck', x=12 * down)
        p.rot('head', x=14 * down)
        p.step('l', z=0.04 * bump(t, 2, 1.5, 0.3))
        p.step('r', z=0.04 * bump(t, 2, 0.5, 0.3))
        arms(p, 'both', (0.25, -0.3, -0.9), (0.05, -0.9, 0.2 - 0.4 * down))
        return p

    def stomp(t):
        p = Pose()
        # A foot raised high and stamped down on the beat, left then right; fists punch down as it lands.
        lk = bump(t, 2, 1.6, 0.3)
        rk = bump(t, 2, 0.6, 0.3)
        land = bump(t, 1, 0.0, 0.2)
        p.root = np.array([0.04 * (rk - lk), 0.0, -0.07 - 0.04 * land])
        p.tilt = np.array([18.0, 0.0, 0.0])
        p.step('l', y=-0.04 * lk, z=0.2 * lk)
        p.step('r', y=-0.04 * rk, z=0.2 * rk)
        p.rot('head', x=12 * land + 6)
        arms(p, 'both', (0.3, -0.35, -0.85), (0.05, -0.95, 0.3 - 0.5 * land))
        return p


    def stomp_jump(t):
        p = Pose()
        air = bump(t, 1, 0.5, 0.3)
        crouch = bump(t, 1, 0.0, 0.3)
        p.root = np.array([0.0, 0.0, 0.09 * air - 0.09 * crouch])
        p.step('l', z=0.09 * air)
        p.step('r', z=0.09 * air)
        p.tilt = np.array([12 - 8 * air, 0.0, 0.0])
        arms(p, 'r', (0.25, -0.35, 0.85 - 0.35 * crouch), (0.0, -0.2, 1.0))
        p.rot('hand', x=-40, side='r')
        arms(p, 'l', (0.3, -0.3, -0.85), (0.05, -0.9, 0.3 - 0.4 * crouch))
        p.rot('head', x=14 * crouch - 2)
        return p

    def stomp_hands_up(t):
        p = Pose()
        air = bump(t, 1, 0.5, 0.3)
        crouch = bump(t, 1, 0.0, 0.3)
        p.root = np.array([0.0, 0.0, 0.1 * air - 0.09 * crouch])
        p.step('l', z=0.1 * air)
        p.step('r', z=0.1 * air)
        p.tilt = np.array([10 - 8 * air, 0.0, 0.0])
        pump = bump(t, 1, 0.5, 0.35)
        arms(p, 'both', (0.3, -0.2, 0.9), (0.1 + 0.1 * pump, -0.2, 1.0))
        p.rot('hand', x=-40, side='both')
        p.rot('head', x=16 * crouch - 6)
        return p

    # Disco, as at a wedding: the conga.
    def step_touch(t):
        p = Pose()
        side = wave(t, beats, 1)
        down = bump(t, 1, 0.0, 0.45)
        lift = 0.03 * max(0.0, math.sin(4 * math.pi * t / beats))
        p.root = np.array([0.08 * side, 0.0, -0.03 * down - 0.015])
        p.tilt = np.array([0.0, -4 * side, 6 * side])
        p.step('l', x=0.12 * max(side, 0) - 0.03, z=lift if side < 0 else 0.0)
        p.step('r', x=0.12 * min(side, 0) + 0.03, z=lift if side > 0 else 0.0)
        # Finger snaps at the shoulders on every other beat.
        snap = bump(t, 2, 1.0, 0.3)
        arms(p, 'both', (0.4, -0.45, -0.7 + 0.25 * snap), (0.1, -0.7, 0.7))
        p.rot('head', x=5 * down, z=-6 * side)
        return p

    def conga(t):
        p = Pose()
        # One, two, three, kick: steps on beats 0-2 and a kick out to the right on 3, then 4-6 and a kick to the left on 7.
        small = lambda at: bump(t, beats, at, 0.06)
        lift_l = small(0.0) + small(2.0) + small(5.0)
        lift_r = small(1.0) + small(4.0) + small(6.0)
        kick_l = bump(t, beats, 7.0, 0.07)
        kick_r = bump(t, beats, 3.0, 0.07)
        p.step('l', x=0.22 * kick_l, y=-0.05 * kick_l, z=0.05 * lift_l + 0.16 * kick_l)
        p.step('r', x=-0.22 * kick_r, y=-0.05 * kick_r, z=0.05 * lift_r + 0.16 * kick_r)
        hips = wave(t, beats, beats / 2)
        p.root = np.array([0.03 * hips + 0.03 * (kick_r - kick_l), 0.0, -0.03 * bump(t, 1, 0.0, 0.4) - 0.02 + 0.02 * (kick_l + kick_r)])
        p.tilt = np.array([4.0, -5 * hips, 0.0])
        conga_hands(p)
        p.rot('head', x=4, z=8 * (kick_r - kick_l))
        return p


    def conga_kick(t):
        p = Pose()
        air = bump(t, 1, 0.5, 0.3)
        crouch = bump(t, 1, 0.0, 0.3)
        lk = bump(t, 2, 0.5, 0.35)
        rk = bump(t, 2, 1.5, 0.35)
        p.root = np.array([0.0, 0.0, 0.08 * air - 0.05 * crouch])
        p.step('l', x=0.2 * lk, z=0.08 * air + 0.1 * lk)
        p.step('r', x=-0.2 * rk, z=0.08 * air + 0.1 * rk)
        p.tilt = np.array([4.0, 6 * (rk - lk), 0.0])
        conga_hands(p)
        p.rot('head', x=-4 + 6 * crouch)
        return p

    def wedding_hands_up(t):
        p = Pose()
        # Hands up and waving side to side, bouncing on every beat.
        down = bump(t, 1, 0.0, 0.4)
        sway = wave(t, beats, beats / 2)
        p.root = np.array([0.04 * sway, 0.0, -0.05 * down])
        p.tilt = np.array([0.0, -6 * sway, 0.0])
        p.step('l', z=0.04 * bump(t, 2, 1.0, 0.3))
        p.step('r', z=0.04 * bump(t, 2, 0.0, 0.3))
        arms(p, 'both', (0.35 + 0.25 * sway, -0.15, 0.9), (0.3 + 0.4 * sway, -0.15, 1.0))
        p.rot('hand', x=-20, side='both')
        p.rot('head', x=-12, z=8 * sway)
        return p

    moments = {name: (lambda f: lambda t: f(t, beats))(f) for name, f in {**MOMENT_KEYS, **CLUB_KEYS}.items()}
    return {
        **moments,
        'nod': nod, 'two-step': two_step, 'bob-clap': bob_clap,
        'jump-hands-up': jump_hands_up, 'fist-pump': fist_pump, 'pogo': pogo,
        'boo': boo, 'turn-away': turn_away, 'look-aside': look_aside, 'murmur': murmur,
        'cheer': cheer, 'phone': phone, 'lighter': lighter, 'crowd-surf': crowd_surf,
        'shout': shout, 'stand-side': stand_side,
        'skank-nod': skank_nod, 'skank': skank, 'gun-fingers': gun_fingers, 'skank-hands-up': skank_hands_up,
        'jack': jack, 'heel-toe': heel_toe, 'skip': skip, 'house-hands-up': house_hands_up,
        'stomp-nod': stomp_nod, 'stomp': stomp, 'stomp-jump': stomp_jump, 'stomp-hands-up': stomp_hands_up,
        'step-touch': step_touch, 'conga': conga, 'conga-kick': conga_kick, 'wedding-hands-up': wedding_hands_up,
    }[name]


# ------------------------------------------------------------------ Music Moments.
# The crowd's reactions to what's in the music (app ADR-0060, issue #211),
# keyed by hand at REFERENCE_BPM: every pose is built from smooth curves
# over the beat, arms by IK to keyed wrist targets (the elbows on a true
# hinge, the hands aimed), legs by IK to planted feet that roll on the
# ball, so nothing slides; secondary motion (wrists, head, chest) trails
# the main motion for overlap and follow-through. Beat 0 is the downbeat
# the app lines the clip up with.
G_BEATS = 9.81 * (60 / 120) ** 2  # gravity, in metres a beat squared at the reference 120 BPM
SHOULDER = np.array([0.17, -0.019, 1.32])  # the rest pose's left shoulder


def per_beat(t, at=0.0):
    """Where t is within its beat, from `at`: 0 to 1."""
    return (t - at) % 1.0


def dip(t, at=0.0, width=0.5):
    """A smooth knee dip once a beat, deepest at `at` (0 to 1, a raised cosine `width` beats wide)."""
    return bump(t, 1.0, at, width)


def lean(degrees, v):
    """A direction tipped `degrees` about the forward axis (towards the person's left for +)."""
    return euler(y=degrees) @ np.asarray(v, dtype=float)


UPPER_ARM, FOREARM = 0.242, 0.239  # the shared skeleton's arm bones, in metres


def swing_arm(p, side, flex, abduct, bend, curl=20.0, fingers=None, palm=None):
    """
    An arm keyed by its angles, hung from the shoulder wherever the body
    puts it: `flex` swings it forward from hanging (90 level in front, 180
    overhead, negative behind), `abduct` out to the side, `bend` the elbow,
    in degrees, the left arm's way (side 'both' mirrors it on to the right).
    """
    hang = np.array([0.0, 0.0, -1.0])
    place = euler(x=-flex) @ euler(y=-abduct)
    upper = place @ hang
    fore = place @ euler(x=-bend) @ hang
    wrist = SHOULDER + UPPER_ARM * upper + FOREARM * fore
    pole = upper - fore if bend > 3 else upper - place @ euler(x=-3) @ hang
    p.reach(side, wrist, pole, fingers=fingers, palm=palm, curl=curl, frame='shoulder')
    return p


def relaxed_arm(p, side, swing=0.0, sway=0.0, curl=22.0):
    """
    A loose arm hanging by the thigh, the elbow soft, swinging forward by
    `swing` and out by `sway` degrees, the hand hanging on in line with the
    forearm, its palm to the thigh.
    """
    flex, abduct, bend = 7.0 + swing, 14.0 + sway, 20.0 + 0.5 * swing  # out enough that the relaxed fingers clear the thigh
    hang = euler(x=-flex) @ euler(y=-abduct) @ euler(x=-bend - 6.0) @ np.array([0.0, 0.0, -1.0])
    return swing_arm(p, side, flex, abduct, bend, curl, fingers=hang, palm=(-1.0, 0.25, 0.0))


def sway_base(t, beats, amount=1.0):
    """
    The Breakdown sway: the weight shifts from foot to foot, two beats each
    way, a little squarer than a sine so it settles on each foot. The hips
    carry over the standing foot, the free knee softens and its heel peels
    up, the chest counters the hips, the head rolls after the body and looks
    up towards the Booth. Returns the Pose and the shift (-1 right to 1 left).
    """
    p = Pose()
    phase = 2 * math.pi * t / 4
    shift = (math.sin(phase) + math.sin(3 * phase) / 6) / (5 / 6)
    late = math.sin(phase - 0.9)  # the upper body follows the hips
    later = math.sin(phase - 1.5)  # the head follows the chest
    swell = 1.0 + 0.12 * math.sin(2 * math.pi * t / beats)  # the second sway a little bigger, so it isn't a machine
    a = amount * swell
    transfer = 1 - abs(shift)
    p.root = np.array([0.08 * a * shift, 0.008 * math.sin(2 * phase), -0.022 - 0.018 * transfer - 0.006 * dip(t, 0.0, 0.6)])
    p.tilt = np.array([1.5, -5.5 * a * shift, 5.0 * a * late])
    p.rot('spine', y=3.0 * a * shift, z=-1.5 * a * late)
    p.rot('chest', y=3.5 * a * late, x=-2.0)
    p.rot('upper-chest', y=2.0 * a * late, x=-1.5 + 1.2 * math.sin(2 * math.pi * t / 2))  # a slow breath
    p.rot('neck', x=-6.0, y=-2.0 * a * later)
    p.rot('head', x=-10.0 + 2.0 * dip(t, 0.1, 0.6), y=-6.0 * a * later, z=-5.0 * a * math.sin(phase - 1.2))
    p.rot('clavicle', y=-2.0, side='both')
    # The free foot's heel peels up as the weight leaves it.
    p.roll('l', 9.0 * smooth(max(0.0, -shift - 0.35) / 0.65), 0.0)
    p.roll('r', 9.0 * smooth(max(0.0, shift - 0.35) / 0.65), 0.0)
    return p, shift, late


def moment_hands_up(t, beats):
    """
    Lead In: both hands up, waving side to side overhead, one cycle over the
    4 beats, the wrists leading and the hands whipping over at each end; the
    knees bounce up on every beat, so the hands are highest on each downbeat.
    """
    p = Pose()
    phase = 2 * math.pi * t / beats
    swing = 19.0 * math.sin(phase)  # the arms' lean, + to the person's left
    hand = 30.0 * math.sin(phase - 0.55)  # the hands trail the arms and whip past them
    down = 0.5 - 0.5 * math.cos(2 * math.pi * per_beat(t))  # 0 on the beat, 1 on the off-beat
    late_down = 0.5 - 0.5 * math.cos(2 * math.pi * per_beat(t, 0.12))
    p.root = np.array([-0.03 * math.sin(phase - 0.3), 0.0, -0.012 - 0.042 * down])
    p.tilt = np.array([-1.0 + 1.5 * down, 3.0 * math.sin(phase - 0.3), 0.0])
    p.rot('spine', x=-2.0, y=2.0 * math.sin(phase - 0.2))
    p.rot('chest', x=-4.0 + 1.5 * late_down, y=3.0 * math.sin(phase - 0.4))
    p.rot('upper-chest', x=-3.0, y=3.0 * math.sin(phase - 0.55))
    p.rot('neck', x=-6.0)
    p.rot('head', x=-12.0 + 4.0 * late_down, y=6.0 * math.sin(phase - 0.9), z=4.0 * math.sin(phase - 0.9))
    p.rot('clavicle', y=-20.0, side='both')
    reach = 0.468 + 0.01 * (1 - down)  # the arms stretch up on the beat
    for side, sign in (('l', 1.0), ('r', -1.0)):
        base = unit(sign * 0.42, -0.2, 1.0)
        arm = lean(swing, base)
        shoulder = SHOULDER * np.array([sign, 1, 1])
        wrist = shoulder + reach * arm
        fingers = lean(swing + hand - swing * 0.2, unit(sign * 0.25, -0.12, 1.0))
        palm = lean(swing * 0.5, unit(-sign * 0.25, -1.0, -0.1))
        pole = (sign * 0.6, 1.0, -0.3)  # the elbows soft, back out of sight
        if side == 'r':
            wrist, fingers, palm, pole = mirror(wrist), mirror(fingers), mirror(palm), mirror(pole)
        p.reach(side, wrist, pole, fingers=fingers, palm=palm, curl=8.0, share=0.5, frame='shoulder')
    p.roll('l', 0.0)  # feet flat: the legs on the knee hinge
    return p


def moment_clap(t, beats):
    """
    Build: an overhead clap on every beat, the hands meeting above and in
    front of the head at each whole beat, springing apart and accelerating
    back in; the knees bob down with each clap and the chest gives a little.
    """
    p = Pose()
    x = per_beat(t)
    u = x + 0.075 * math.sin(2 * math.pi * x)  # quick off the clap, gathering speed back in
    open_ = math.sin(math.pi * u)
    give = bump(t, 1.0, 0.1, 0.42)  # the body gives just after each clap
    sway = math.sin(2 * math.pi * t / beats)
    p.root = np.array([0.018 * sway, 0.0, -0.015 - 0.032 * give])
    p.tilt = np.array([1.0 * give, -2.0 * sway, 2.0 * math.sin(2 * math.pi * t / beats - 0.5)])
    p.rot('spine', x=-1.0, y=1.5 * sway)
    p.rot('chest', x=-3.0 + 2.5 * give)
    p.rot('upper-chest', x=-3.0 + 1.5 * give)
    p.rot('neck', x=-6.0)
    p.rot('head', x=-14.0 + 4.0 * bump(t, 1.0, 0.18, 0.4), z=3.0 * math.sin(2 * math.pi * t / beats - 1.0))
    p.rot('clavicle', y=-17.0 + 3.0 * open_, side='both')
    closed, apart = np.array([0.1, -0.15, 1.75]), np.array([0.2, -0.12, 1.67])
    wrist = closed + (apart - closed) * open_
    fingers = unit(-0.13, -0.1, 1.0) * (1 - open_) + unit(0.3, -0.2, 1.0) * open_
    palm = unit(-1.0, 0.0, 0.0) * (1 - open_) + unit(-0.8, -0.6, 0.1) * open_
    p.reach('both', wrist, (1.0, 0.5, -0.45), fingers=fingers, palm=palm, curl=-30.0 + 38.0 * open_, share=0.55, thumb=-50.0 + 52.0 * open_)  # flat to clap: the relaxed hand's curl undone
    p.roll('l', 0.0)
    return p


def crouch_root(t):
    """The crouch-and-spring's hips: height above rest (z) through the loop, with the flight ballistic."""
    t = t % 8.0
    lift, land = 0.12, 0.9
    take_off_z = 0.05
    v0 = G_BEATS * (land - lift) / 2
    if lift <= t <= land:
        tau = t - lift
        return take_off_z + v0 * tau - 0.5 * G_BEATS * tau * tau
    keys = [
        (0.0, -0.16, 2.0), (lift, take_off_z, v0), (land, take_off_z, -v0), (1.28, -0.17),
        (1.75, -0.04), (2.0, -0.065), (2.5, -0.02), (3.0, -0.075), (3.5, -0.045),
        (4.0, -0.13), (4.5, -0.1), (5.0, -0.19), (5.5, -0.16), (6.0, -0.25), (6.5, -0.22),
        (7.0, -0.31), (7.35, -0.29), (7.75, -0.4),
    ]
    # The flight's stretch is the curve's own segment between take-off and landing; skip it.
    return curve(t, 8.0, keys)


def moment_crouch(t, beats):
    """
    Build into Drop: on beat 0 the person explodes up out of a deep crouch,
    takes off just after it, is at the top of the jump with arms flung
    overhead at about beat 0.5 and lands just before beat 1, the knees taking
    the weight; they recover into a standing bounce, then from beat 3 sink a
    little more on every beat into a deep coil, hands dropping to the knees
    and head going down, and in the last half beat swing the arms back for
    the spring.
    """
    p = Pose()
    t = t % beats
    lift, land = 0.12, 0.9
    z = crouch_root(t)
    depth = max(0.0, -z)
    air = lift < t < land
    p.root = np.array([0.0, 0.28 * depth, z])
    # The torso folds over the knees as they bend, opens up through the spring.
    fold = curve(t, beats, [(0.0, 4.0), (0.3, -7.0), (0.75, -3.0), (1.15, 9.0), (1.5, 5.0), (2.2, 2.0), (4.0, 4.0), (7.0, 8.0), (7.7, 13.0)])
    p.tilt = np.array([55.0 * depth + fold, 0.0, 0.0])
    p.rot('spine', x=22.0 * depth + 0.5 * fold)
    p.rot('chest', x=18.0 * depth + 0.4 * fold)
    p.rot('upper-chest', x=8.0 * depth)
    head = curve(t, beats, [(0.0, -22.0), (0.45, -26.0), (0.95, 2.0), (1.35, 10.0), (2.0, -2.0), (3.0, 0.0), (5.0, 8.0), (7.0, 20.0), (7.55, 14.0)])
    p.rot('neck', x=0.35 * head - 12.0 * depth)
    p.rot('head', x=0.65 * head - 18.0 * depth)
    p.rot('clavicle', y=curve(t, beats, [(0.0, -6.0), (0.45, -22.0), (1.2, -5.0), (3.0, -2.0), (7.0, 2.0), (7.75, -4.0)]), side='both')
    # Feet: flat in the crouch, rolling on to the balls for the push, pointed
    # in the air, toes then heels on landing.
    roll = curve(t, beats, [(7.8, 0.0), (0.02, 12.0), (lift, 40.0), (0.5, 30.0), (land - 0.02, 22.0), (1.02, 0.0)])
    if 1.02 < t < 7.8:
        roll = 0.0
    feet_up = 0.0
    if air:
        tau = (t - lift) / (land - lift)
        feet_up = (crouch_root(t) - 0.05) + 0.11 * math.sin(math.pi * tau) ** 1.5  # knees tucked at the top
    toes = 0.55 if air else 0.0
    for s in 'lr':
        p.step(s, z=max(0.0, feet_up))
        p.roll(s, max(0.0, roll), toes)
    # Arms: swung back for the coil, flung up through the spring, out for
    # balance on landing, bouncing, then hanging towards the knees.
    flex, abduct, bend = curve(t, beats, [
        (7.0, (28.0, 12.0, 22.0)),
        (7.4, (14.0, 12.0, 16.0)),
        (7.7, (-62.0, 14.0, 10.0)),     # swung back: the deepest coil
        (0.05, (50.0, 16.0, 14.0)),     # whipping forward and up
        (0.24, (140.0, 18.0, 14.0)),
        (0.48, (172.0, 22.0, 10.0)),    # flung overhead at the top
        (0.72, (164.0, 27.0, 18.0)),
        (1.0, (115.0, 32.0, 24.0)),
        (1.3, (60.0, 26.0, 45.0)),      # out in front for balance on landing
        (1.85, (24.0, 15.0, 72.0)),     # bouncing, elbows bent
        (3.0, (22.0, 14.0, 76.0)),
        (4.4, (14.0, 12.0, 52.0)),
        (6.0, (18.0, 12.0, 30.0)),
    ])
    pump = bump(t, 1.0, 0.1, 0.4) if 1.8 < t < 4.2 else 0.0
    curl = curve(t, beats, [(7.6, 35.0), (0.3, 6.0), (1.2, 25.0), (3.0, 45.0), (6.0, 30.0)])
    swing_arm(p, 'both', flex - 6.0 * pump, abduct, bend + 12.0 * pump, curl)
    return p


def moment_sway(t, beats):
    p, shift, late = sway_base(t, beats)
    for side, sign in (('l', 1.0), ('r', -1.0)):
        # The arms hang loose and swing after the body, like pendulums.
        relaxed_arm(p, side, swing=4.0 * math.sin(2 * math.pi * t / 2 - 0.8 + sign), sway=-6.0 * math.sin(2 * math.pi * t / 4 - 1.3) * sign)
    return p


def moment_sway_phone(t, beats):
    """The sway, the right hand holding a phone up to film the Booth, kept steady against the body's sway."""
    p, shift, late = sway_base(t, beats, 0.85)
    relaxed_arm(p, 'l', swing=4.0 * math.sin(2 * math.pi * t / 2 - 0.8), sway=-6.0 * math.sin(2 * math.pi * t / 4 - 1.3))
    # Held out in front of the face, steadied: it moves a third as much as the chest.
    wrist = np.array([-0.25, -0.4, 1.66]) + np.array([-0.04 * shift, 0.0, 0.01 * math.sin(2 * math.pi * t / 2)])
    p.reach('r', mirror(wrist), mirror((-1.0, 0.3, -0.6)), fingers=mirror((0.227, 0.559, 0.798)), palm=mirror((0.962, -0.259, -0.092)), curl=20.0, share=0.5)
    p.rot('head', x=-6.0, y=-3.0 * shift)
    return p


def moment_sway_lighter(t, beats):
    """The sway, the left hand holding a lighter high, the arm swaying in an arc with the body and just after it."""
    p, shift, late = sway_base(t, beats, 0.9)
    relaxed_arm(p, 'r', swing=4.0 * math.sin(2 * math.pi * t / 2 - 0.8), sway=6.0 * math.sin(2 * math.pi * t / 4 - 1.3))
    arc = 16.0 * math.sin(2 * math.pi * t / 4 - 0.6)
    arm = lean(arc, unit(0.22, -0.2, 1.0))
    wrist = SHOULDER + 0.465 * arm
    fingers = lean(arc * 1.25, unit(-0.03, -0.16, 1.0))
    palm = lean(arc * 0.5, unit(-0.08, -0.98, -0.16))
    p.reach('l', wrist, (0.6, 1.0, -0.3), fingers=fingers, palm=palm, curl=30.0, share=0.5, frame='shoulder')
    p.rot('clavicle', y=-14.0, side='l')
    return p


MOMENT_KEYS = {
    'moment-hands-up': moment_hands_up, 'moment-clap': moment_clap, 'moment-crouch': moment_crouch,
    'moment-sway': moment_sway, 'moment-sway-phone': moment_sway_phone, 'moment-sway-lighter': moment_sway_lighter,
}


# ------------------------------------------------------------- Club dances.
# The general club loops (the nodding, dancing and jumping Energy Groups),
# keyed as people really dance in a club: the knees give on every beat (down
# fast on the beat, up on the "and"), the weight shifts from foot to foot with
# the hips dropping over the standing leg and the free heel peeling up, the
# chest turns against the hips, the head nods just after the body and looks
# up at the Booth, and the arms are bent at the elbow with loose fists,
# pumping with the bounce a moment after it. They replace motion capture
# that read as wandering and hunching, and early keyed loops that hardly
# moved and held the hands splayed.
def give(t, at=0.0):
    """The knees' give through a beat: 1 at the bottom just after the beat, 0 at the top on the "and"."""
    return curve(t - at, 1.0, [(0.0, 0.75), (0.12, 1.0), (0.3, 0.7), (0.62, 0.0), (0.85, 0.3)])


def groove_core(t, depth=0.035, sway=0.045, period=2.0, nod=7.0, twist=4.0, lean_in=2.0):
    """
    The body under every club loop. `period` beats on each foot. Returns
    the Pose, the shift (-1 right to 1 left) and the give, for the arms.
    """
    p = Pose()
    down = give(t)
    phase = math.pi * t / period
    shift = (math.sin(phase) + math.sin(3 * phase) / 5) / 0.8  # settles on each foot
    late = math.sin(phase - 0.6)
    later = math.sin(phase - 1.0)
    p.root = np.array([sway * shift, 0.004 * down, -0.018 - depth * down - 0.008 * (1 - abs(shift))])
    p.tilt = np.array([lean_in + 3.0 * down, -4.0 * shift, twist * late])
    p.rot('spine', y=2.5 * shift, x=1.5 * down)
    p.rot('chest', y=-2.0 * late, z=-1.2 * twist * late, x=1.0 * down)
    p.rot('upper-chest', z=-0.6 * twist * late)
    nodding = give(t, 0.14)
    p.rot('neck', x=-4.0 + 0.4 * nod * nodding)
    p.rot('head', x=-6.0 + 0.6 * nod * nodding, y=-3.0 * later, z=0.8 * twist * later)
    # The shoulders lift a little in turn on each beat.
    alternate = math.cos(math.pi * t)
    p.rot('clavicle', y=-1.5 + 3.0 * max(0.0, alternate) * down, side='l')
    p.rot('clavicle', y=-1.5 + 3.0 * max(0.0, -alternate) * down, side='r')
    # The free heel peels as the weight leaves it; both lift a touch at the top of each bounce.
    up = 1 - down
    p.roll('l', 14.0 * smooth(max(0.0, -shift - 0.3) / 0.7) + 3.0 * up, 0.0)
    p.roll('r', 14.0 * smooth(max(0.0, shift - 0.3) / 0.7) + 3.0 * up, 0.0)
    return p, shift, down


def pump_arms(p, t, shift, size=1.0, flex=30.0, bend=92.0, curl=30.0, abduct=14.0, sides='lr'):
    """
    Bent arms with loose fists, the forearms pumping with the bounce a moment
    after it, one a little before the other, the elbows swinging with the hips.
    """
    for side, sign in (('l', 1.0), ('r', -1.0)):
        if side not in sides:
            continue
        lag = give(t, 0.1 + (0.06 if side == 'r' else 0.0))
        alternate = math.cos(math.pi * t) * sign
        swing_arm(p, side,
                  flex + size * (12.0 * lag + 5.0 * alternate) + 6.0 * shift * sign,
                  abduct + 3.0 * shift * sign,
                  bend - size * (14.0 * lag) + 6.0 * alternate,
                  curl)
    return p


def club_nod(t, beats):
    """Nodding along: a small bounce on every beat, the weight easing over, arms low and loose."""
    p, shift, down = groove_core(t, depth=0.028, sway=0.03, period=2.0, nod=11.0, twist=3.0)
    for side, sign in (('l', 1.0), ('r', -1.0)):
        lag = give(t, 0.12)
        swing_arm(p, side, 14.0 + 7.0 * lag + 5.0 * shift * sign, 12.0, 48.0 - 10.0 * lag, 22.0)
    return p


def club_two_step(t, beats):
    """
    The side step: the left foot steps out on 1 and back in on 2, the right
    out on 3 and back on 4, the weight following each step, bouncing on
    every beat, the arms bent and swinging.
    """
    p, shift, down = groove_core(t, depth=0.032, sway=0.0, period=2.0, nod=7.0, twist=5.0)
    # Each foot's step out to its own side and back, and its lift while it moves.
    tt = t % beats

    def move(start, out):
        """A foot moving over 0.35 beats from `start`: (how far along, lift)."""
        k = (tt - start) / 0.35
        if 0.0 <= k <= 1.0:
            return (smooth(k) if out else 1.0 - smooth(k)), 0.035 * math.sin(math.pi * k)
        return None

    def foot(out_at, in_at):
        moving = move(out_at, True) or move(in_at, False)
        if moving:
            return moving
        return (1.0 if out_at < tt < in_at else 0.0), 0.0

    left, lift_l = foot(0.0, 1.0)
    right, lift_r = foot(2.0, 3.0)
    left_x, right_x = 0.11 * left, -0.11 * right
    p.step('l', x=left_x, z=lift_l)
    p.step('r', x=right_x, z=lift_r)
    weight = (left_x + right_x) / 2
    lean = curve(t, beats, [(0.0, 0.0), (0.5, 1.0), (1.5, 0.0), (2.5, -1.0), (3.5, 0.0)])
    p.root = p.root + np.array([weight + 0.03 * lean, 0.0, 0.0])
    p.tilt = p.tilt + np.array([0.0, -4.0 * lean, 0.0])
    p.rolls = {'l': (12.0 if lift_l > 0.003 else 0.0, 0.0), 'r': (12.0 if lift_r > 0.003 else 0.0, 0.0)}
    for side, sign in (('l', 1.0), ('r', -1.0)):
        lag = give(t, 0.12)
        swing = math.sin(math.pi * t / 2.0 - 0.5) * sign
        swing_arm(p, side, 22.0 + 10.0 * lag - 10.0 * swing, 14.0 + 4.0 * lean * sign, 75.0 - 10.0 * lag, 26.0)
    return p


def club_bob_clap(t, beats):
    """Bouncing, and clapping on the backbeat: 2 and 4."""
    p, shift, down = groove_core(t, depth=0.03, sway=0.03, period=2.0, nod=9.0, twist=3.0)
    clap = curve(t, 2.0, [(0.0, 0.0), (0.55, 0.15), (0.92, 0.85), (1.0, 1.0, 0.0), (1.12, 0.8), (1.5, 0.2)])
    for side in 'lr':
        # Hands meet in front of the chest on the clap.
        flex = 48.0 + 8.0 * clap
        abduct = 22.0 - 20.0 * clap
        bend = 88.0 + 10.0 * clap
        swing_arm(p, side, flex, abduct, bend, 18.0)
    return p


def club_bounce(t, beats):
    """Full dancing: a deep bounce, the weight shifting every two beats, arms pumping, bigger in the second bar."""
    bar = 1.0 + 0.2 * (0.5 - 0.5 * math.cos(2 * math.pi * t / beats))  # bigger through the second bar
    p, shift, down = groove_core(t, depth=0.05 * bar, sway=0.05, period=2.0, nod=9.0, twist=7.0 * bar, lean_in=3.0)
    pump_arms(p, t, shift, size=1.2 * bar)
    return p


def club_point(t, beats):
    """
    Pointing at the DJ: bouncing with the arms pumping for a bar, then the
    right arm goes up at the Booth on 5 and punches up on every beat to 8.
    """
    p, shift, down = groove_core(t, depth=0.045, sway=0.04, period=2.0, nod=8.0, twist=5.0)
    pump_arms(p, t, shift, size=1.1, sides='l')
    tt = t % beats
    up = smooth((tt - 3.6) / 0.45) * (1 - smooth((tt - 7.55) / 0.45)) if tt < 8.0 else 0.0
    punch = give(t, 0.05)
    flex = (1 - up) * (30.0 + 13.0 * give(t, 0.16)) + up * (128.0 + 14.0 * (1 - punch))
    bend = (1 - up) * (92.0 - 15.0 * give(t, 0.16)) + up * (22.0 + 26.0 * punch)
    swing_arm(p, 'r', flex, 14.0 + 6.0 * up, bend, 62.0)
    p.rot('head', x=-6.0 - 6.0 * up + 0.6 * 8.0 * give(t, 0.14), y=-3.0 * math.sin(math.pi * t / 2 - 1.0))
    return p


def club_twist(t, beats):
    """
    Twisting: the hips turn from side to side on every beat over bent knees,
    the shoulders against them, elbows out and moving with the chest.
    """
    p, shift, down = groove_core(t, depth=0.045, sway=0.02, period=2.0, nod=6.0, twist=0.0)
    turn = math.sin(math.pi * t - 0.2)  # one way on one beat, back on the next
    p.turn = 16.0 * turn
    p.rot('spine', z=-9.0 * turn)
    p.rot('chest', z=-9.0 * turn)
    p.rot('upper-chest', z=-6.0 * turn)
    p.rot('neck', z=-6.0 * turn)
    p.rot('head', x=-7.0 + 5.0 * give(t, 0.14), z=-8.0 * turn)
    for s in 'lr':
        p.roll(s, 10.0 * down + 6.0 * abs(turn), 0.0)
    for side, sign in (('l', 1.0), ('r', -1.0)):
        swing_arm(p, side, 34.0 + 10.0 * turn * sign, 30.0 + 6.0 * give(t, 0.1), 96.0 - 8.0 * turn * sign, 28.0)
    return p


def club_sway_wave(t, beats):
    """
    A wide sway from foot to foot, the arms low and pumping for a bar, then
    both hands up, waving over the head with the sway for a bar.
    """
    p, shift, down = groove_core(t, depth=0.04, sway=0.06, period=2.0, nod=7.0, twist=6.0)
    tt = t % beats
    up = smooth((tt - 3.5) / 0.5) * (1 - smooth((tt - 7.5) / 0.5)) if tt < 8.0 else 0.0
    if tt < 0.5:
        up = 0.0
    late = math.sin(math.pi * t / 2.0 - 0.9)
    for side, sign in (('l', 1.0), ('r', -1.0)):
        lag = give(t, 0.12 + (0.06 if side == 'r' else 0.0))
        low = (30.0 + 13.0 * lag + 6.0 * shift * sign, 14.0, 92.0 - 14.0 * lag)
        high = (158.0 - 6.0 * lag, 22.0 + 14.0 * late * sign, 22.0 + 10.0 * lag)
        flex, abduct, bend = (np.array(low) * (1 - up) + np.array(high) * up).tolist()
        swing_arm(p, side, flex, abduct, bend, 30.0 - 12.0 * up)
    p.rot('head', x=-6.0 - 8.0 * up + 0.6 * 7.0 * give(t, 0.14), y=-3.0 * late)
    return p


def jump_core(t, height=0.075, air=0.48, tuck=0.03):
    """
    A jump on every beat: down into the knees just before it, a push, a
    ballistic flight (`air` beats, rising `height`), and the landing taken in
    the knees on the next beat. Returns the Pose and how far up (0 to 1).
    """
    p = Pose()
    x = (t % 1.0)
    takeoff, land = 0.5 - air / 2, 0.5 + air / 2
    if takeoff <= x <= land:
        tau = (x - takeoff) / air
        z = 4 * height * tau * (1 - tau)
        feet = z - tuck * math.sin(math.pi * tau)
        rise = z / height
    else:
        # On the floor: the landing's give and the next push, deepest on the beat.
        k = (x - land) % 1.0 / (1.0 - air)  # 0 at landing to 1 at takeoff
        z = -0.06 * math.sin(math.pi * k) ** 1.2
        feet = 0.0
        rise = 0.0
    p.root = np.array([0.0, 0.0, z])
    for s in 'lr':
        p.step(s, z=max(0.0, feet))
        p.roll(s, 22.0 * rise + (10.0 if x < takeoff and x > takeoff - 0.12 else 0.0), 0.6 if rise > 0 else 0.0)
    crouch = max(0.0, -z) / 0.06
    p.tilt = np.array([6.0 * crouch + 1.0, 0.0, 0.0])
    p.rot('spine', x=4.0 * crouch)
    p.rot('head', x=-12.0 + 10.0 * crouch)
    return p, rise, crouch


def club_jump_hands_up(t, beats):
    """Jumping with both hands up, open, swaying side to side over the head, pushing up with each jump."""
    p, rise, crouch = jump_core(t)
    sway = math.sin(math.pi * t / 2.0)
    p.tilt = p.tilt + np.array([0.0, -3.0 * sway, 0.0])
    for side, sign in (('l', 1.0), ('r', -1.0)):
        swing_arm(p, side, 160.0 + 8.0 * rise - 10.0 * crouch, 24.0 + 12.0 * sway * sign, 20.0 + 18.0 * crouch, 18.0)
    p.rot('head', x=-16.0 + 10.0 * crouch)
    return p


def club_fist_pump(t, beats):
    """Bouncing on the toes, the right fist punching up on every beat, the left arm bent and pumping."""
    p, shift, down = groove_core(t, depth=0.05, sway=0.025, period=2.0, nod=10.0, twist=4.0)
    for s in 'lr':
        p.roll(s, 8.0 + 10.0 * (1 - down), 0.0)
    punch = give(t, 0.02)
    swing_arm(p, 'r', 138.0 + 22.0 * (1 - punch), 18.0, 18.0 + 55.0 * punch, 70.0)
    pump_arms(p, t, shift, size=1.3, sides='l')
    p.rot('head', x=-10.0 + 7.0 * give(t, 0.12))
    return p


def club_pogo(t, beats):
    """Pogoing: straight up and down on every beat, the arms bent at the sides bouncing against it."""
    p, rise, crouch = jump_core(t, height=0.09, air=0.52)
    for side, sign in (('l', 1.0), ('r', -1.0)):
        swing_arm(p, side, 26.0 + 22.0 * rise, 20.0 + 8.0 * rise, 95.0 - 25.0 * rise + 15.0 * crouch, 30.0)
    return p


CLUB_KEYS = {
    'club-nod': club_nod, 'club-two-step': club_two_step, 'club-bob-clap': club_bob_clap,
    'club-bounce': club_bounce, 'club-point': club_point, 'club-twist': club_twist, 'club-sway-wave': club_sway_wave,
    'club-jump-hands-up': club_jump_hands_up, 'club-fist-pump': club_fist_pump, 'club-pogo': club_pogo,
}


# ------------------------------------------------------------------ The clips.
# Energy Groups (ADR-0054) by Crowd Energy, and the reactions and Crowd
# Behaviour clips. `mocap`: a CMU clip, the seconds searched for the loop and
# the tempo (found from the hips' bounce, or given for clips with no beat).
# `keyed`: keyed by hand above. `holds`: what the app puts in a prop bone.
REFERENCE_BPM = 120.0
CLIPS = [
    # Idle sway.
    {'id': 'idle-wait', 'group': 'idle', 'beats': 8, 'mocap': {'clip': '137_28', 'seconds': (1, 30), 'bpm': REFERENCE_BPM, 'calm': 0.3}},
    {'id': 'idle-shift', 'group': 'idle', 'beats': 8, 'mocap': {'clip': '140_06', 'seconds': (1, 29), 'bpm': REFERENCE_BPM, 'calm': 0.3}},
    {'id': 'idle-still', 'group': 'idle', 'beats': 8, 'mocap': {'clip': '140_07', 'seconds': (0.5, 10), 'bpm': REFERENCE_BPM, 'calm': 0.3}},
    # Nodding and two-stepping.
    {'id': 'groove-nod', 'group': 'groove', 'beats': 4, 'keyed': 'club-nod', 'bpm': REFERENCE_BPM},
    {'id': 'groove-two-step', 'group': 'groove', 'beats': 4, 'keyed': 'club-two-step', 'bpm': REFERENCE_BPM},
    {'id': 'groove-bob-clap', 'group': 'groove', 'beats': 4, 'keyed': 'club-bob-clap', 'bpm': REFERENCE_BPM},
    # Full dancing.
    {'id': 'dance-bounce', 'group': 'dance', 'beats': 8, 'keyed': 'club-bounce', 'bpm': REFERENCE_BPM},
    {'id': 'dance-point', 'group': 'dance', 'beats': 8, 'keyed': 'club-point', 'bpm': REFERENCE_BPM},
    {'id': 'dance-twist', 'group': 'dance', 'beats': 8, 'keyed': 'club-twist', 'bpm': REFERENCE_BPM},
    {'id': 'dance-sway-wave', 'group': 'dance', 'beats': 8, 'keyed': 'club-sway-wave', 'bpm': REFERENCE_BPM},
    # Jumping with hands up.
    {'id': 'jump-hands-up', 'group': 'jump', 'beats': 4, 'keyed': 'club-jump-hands-up', 'bpm': REFERENCE_BPM},
    {'id': 'jump-fist-pump', 'group': 'jump', 'beats': 4, 'keyed': 'club-fist-pump', 'bpm': REFERENCE_BPM},
    {'id': 'jump-pogo', 'group': 'jump', 'beats': 4, 'keyed': 'club-pogo', 'bpm': REFERENCE_BPM},
    # Reactions and Crowd Behaviour.
    {'id': 'boo', 'group': 'reaction', 'beats': 4, 'keyed': 'boo', 'bpm': REFERENCE_BPM},
    {'id': 'turn-away', 'group': 'reaction', 'beats': 4, 'keyed': 'turn-away', 'bpm': REFERENCE_BPM},
    {'id': 'look-aside', 'group': 'reaction', 'beats': 8, 'keyed': 'look-aside', 'bpm': REFERENCE_BPM},
    {'id': 'murmur', 'group': 'reaction', 'beats': 8, 'keyed': 'murmur', 'bpm': REFERENCE_BPM},
    {'id': 'cheer', 'group': 'reaction', 'beats': 4, 'keyed': 'cheer', 'bpm': REFERENCE_BPM},
    {'id': 'phone', 'group': 'reaction', 'beats': 8, 'keyed': 'phone', 'bpm': REFERENCE_BPM, 'holds': {'prop-hand-r': 'phone'}},
    {'id': 'lighter', 'group': 'reaction', 'beats': 8, 'keyed': 'lighter', 'bpm': REFERENCE_BPM, 'holds': {'prop-hand-l': 'lighter'}},
    {'id': 'crowd-surf', 'group': 'reaction', 'beats': 8, 'keyed': 'crowd-surf', 'bpm': REFERENCE_BPM},
    {'id': 'walk', 'group': 'reaction', 'beats': 4, 'mocap': {'clip': '07_01', 'seconds': (0.1, 2.6), 'travel': True, 'range': (95, 135)}},
    {'id': 'shout', 'group': 'reaction', 'beats': 4, 'keyed': 'shout', 'bpm': REFERENCE_BPM},
    {'id': 'stand-side', 'group': 'reaction', 'beats': 8, 'keyed': 'stand-side', 'bpm': REFERENCE_BPM},
    # Music Moments (app ADR-0060, issue #211): the crowd's reactions to what's in the music.
    {'id': 'moment-hands-up', 'group': 'moment', 'beats': 4, 'keyed': 'moment-hands-up', 'bpm': REFERENCE_BPM},
    {'id': 'moment-clap', 'group': 'moment', 'beats': 4, 'keyed': 'moment-clap', 'bpm': REFERENCE_BPM},
    {'id': 'moment-crouch', 'group': 'moment', 'beats': 8, 'keyed': 'moment-crouch', 'bpm': REFERENCE_BPM},
    {'id': 'moment-sway', 'group': 'moment', 'beats': 8, 'keyed': 'moment-sway', 'bpm': REFERENCE_BPM},
    {'id': 'moment-sway-phone', 'group': 'moment', 'beats': 8, 'keyed': 'moment-sway-phone', 'bpm': REFERENCE_BPM, 'holds': {'prop-hand-r': 'phone'}},
    {'id': 'moment-sway-lighter', 'group': 'moment', 'beats': 8, 'keyed': 'moment-sway-lighter', 'bpm': REFERENCE_BPM, 'holds': {'prop-hand-l': 'lighter'}},
    # Dance Styles (app issue #164): each style's own loops in the nodding,
    # dancing and jumping Energy Groups, which the app plays in place of the
    # general club loops while a Track of a Genre with that style leads. Idle
    # sway is the same in every style. Each style's jumps include hands up.
    # The drum and bass skank.
    {'id': 'skank-groove-nod', 'group': 'groove', 'style': 'skank', 'beats': 4, 'keyed': 'skank-nod', 'bpm': REFERENCE_BPM},
    {'id': 'skank-dance-skank', 'group': 'dance', 'style': 'skank', 'beats': 4, 'keyed': 'skank', 'bpm': REFERENCE_BPM},
    {'id': 'skank-jump-gun-fingers', 'group': 'jump', 'style': 'skank', 'beats': 4, 'keyed': 'gun-fingers', 'bpm': REFERENCE_BPM},
    {'id': 'skank-jump-hands-up', 'group': 'jump', 'style': 'skank', 'beats': 4, 'keyed': 'skank-hands-up', 'bpm': REFERENCE_BPM},
    # House footwork.
    {'id': 'footwork-groove-jack', 'group': 'groove', 'style': 'footwork', 'beats': 4, 'keyed': 'jack', 'bpm': REFERENCE_BPM},
    {'id': 'footwork-dance-heel-toe', 'group': 'dance', 'style': 'footwork', 'beats': 4, 'keyed': 'heel-toe', 'bpm': REFERENCE_BPM},
    {'id': 'footwork-jump-skip', 'group': 'jump', 'style': 'footwork', 'beats': 4, 'keyed': 'skip', 'bpm': REFERENCE_BPM},
    {'id': 'footwork-jump-hands-up', 'group': 'jump', 'style': 'footwork', 'beats': 4, 'keyed': 'house-hands-up', 'bpm': REFERENCE_BPM},
    # Techno stomping.
    {'id': 'stomp-groove-nod', 'group': 'groove', 'style': 'stomp', 'beats': 4, 'keyed': 'stomp-nod', 'bpm': REFERENCE_BPM},
    {'id': 'stomp-dance-stomp', 'group': 'dance', 'style': 'stomp', 'beats': 4, 'keyed': 'stomp', 'bpm': REFERENCE_BPM},
    {'id': 'stomp-jump-fist-pump', 'group': 'jump', 'style': 'stomp', 'beats': 4, 'keyed': 'stomp-jump', 'bpm': REFERENCE_BPM},
    {'id': 'stomp-jump-hands-up', 'group': 'jump', 'style': 'stomp', 'beats': 4, 'keyed': 'stomp-hands-up', 'bpm': REFERENCE_BPM},
    # The wedding conga, for disco.
    {'id': 'conga-groove-step-touch', 'group': 'groove', 'style': 'conga', 'beats': 4, 'keyed': 'step-touch', 'bpm': REFERENCE_BPM},
    {'id': 'conga-dance-conga', 'group': 'dance', 'style': 'conga', 'beats': 8, 'keyed': 'conga', 'bpm': REFERENCE_BPM},
    {'id': 'conga-jump-kick', 'group': 'jump', 'style': 'conga', 'beats': 4, 'keyed': 'conga-kick', 'bpm': REFERENCE_BPM},
    {'id': 'conga-jump-hands-up', 'group': 'jump', 'style': 'conga', 'beats': 4, 'keyed': 'wedding-hands-up', 'bpm': REFERENCE_BPM},
]
ENERGY_GROUPS = ('idle', 'groove', 'dance', 'jump')
# Groups whose loops also have half-time and double-time versions: the Energy Groups and the Music Moments.
TIMED_GROUPS = ENERGY_GROUPS + ('moment',)
# The Dance Styles, and the Energy Groups each has its own loops in (idle sway is shared).
STYLES = ('skank', 'footwork', 'stomp', 'conga')
STYLE_GROUPS = ('groove', 'dance', 'jump')
CMU_DESCRIPTIONS = {
    '137_28': 'Normal Wait', '140_06': 'Idle', '140_07': 'Idle', '07_01': 'walk',
}


def bvh_path(sources, clip):
    subject = clip.split('_')[0]
    return os.path.join(sources, f'{int(subject):03d}', f'{clip}.bvh')


def build_clips(rig, sources):
    """Every clip's rotations, hips and catalogue entry, in CLIPS order."""
    built = []
    for spec in CLIPS:
        entry = {'id': spec['id'], 'group': spec['group'], 'beats': spec['beats']}
        if 'style' in spec:
            entry['style'] = spec['style']
        if 'mocap' in spec:
            mocap = dict(spec['mocap'], beats=spec['beats'])
            bvh = Bvh(bvh_path(sources, mocap['clip']))
            d, hips, found = mocap_clip(rig, bvh, mocap)
            entry['bpm'] = found.pop('bpm')
            entry['source'] = {'mocap': f'CMU {mocap["clip"]}', 'description': CMU_DESCRIPTIONS.get(mocap['clip'], ''), **found}
            if 'metresPerBeat' in found:
                entry['metresPerBeat'] = entry['source'].pop('metresPerBeat')
        else:
            d, hips = keyed_clip(rig, spec['beats'], keyed(spec['keyed'], spec['beats']))
            entry['bpm'] = spec['bpm']
            entry['source'] = {'keyed': spec['keyed']}
        if 'holds' in spec:
            entry['holds'] = spec['holds']
        built.append((entry, d, hips))
    return built


# ------------------------------------------------------------------ The bake.
def to_gltf_matrices(m):
    """Skinning matrices from Blender space to glTF space (Y up): C' M C'^-1."""
    g = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    out = np.zeros_like(m)
    out[..., :3] = g @ m[..., :3] @ g.T
    out[..., 3] = m[..., 3] @ g.T
    return out


# Music Moments' quality checks (issue #211), also made by pipeline/crowd.mjs
# from the published float16 data.
PLANTED = 0.005  # a ball of the foot within this of its rest height is on the floor (a heel 3 mm)
MAX_SLIDE = 0.003  # metres a planted foot may move across the floor from one frame to the next
HEAD_CENTRE = np.array([0.0, 0.02, 0.0])  # from the head mount (prop-head), Blender space
HEAD_REACH = np.array([0.11, 0.10, 0.165])  # the head and hair's half widths (side, front-back, up)
HAND_MARGIN = 0.035  # the palm's centre stays this far further out (the hand's thickness and a gap)


def foot_slide(rig, m):
    """
    The furthest a planted foot moves across the floor between two frames
    (wrapping round the loop), in metres: the ball of each foot while it is
    on the floor, and the ankle (over the heel) while the heel is down.
    """
    heads = np.einsum('fbij,bj->fbi', m[..., :3], rig.heads) + m[..., 3]
    worst = 0.0
    for s in 'lr':
        for bone, slack in ((f'toes-{s}', PLANTED), (f'foot-{s}', 0.003)):
            b = rig.index[bone]
            down = heads[:, b, 2] <= rig.heads[b, 2] + slack
            both = down & np.roll(down, -1)
            moves = np.linalg.norm(np.roll(heads[:, b, :2], -1, axis=0) - heads[:, b, :2], axis=1)
            if both.any():
                worst = max(worst, float(moves[both].max()))
    return worst


def hand_clearance(rig, m):
    """
    How clear of the head and hair the palms stay: the least, over the loop,
    of each palm centre's (prop-hand bone) scaled distance from the centre
    of an ellipsoid round the head (HEAD_REACH, grown by HAND_MARGIN) in the
    head's frame. Below 1, a hand is in the head or hair.
    """
    h, mount = rig.index['head'], rig.index['prop-head']
    centre = rig.heads[mount] + HEAD_CENTRE
    least = np.inf
    for s in 'lr':
        palm = np.einsum('fij,j->fi', m[:, rig.index[f'prop-hand-{s}'], :, :3], rig.heads[rig.index[f'prop-hand-{s}']]) + m[:, rig.index[f'prop-hand-{s}'], :, 3]
        posed_centre = np.einsum('fij,j->fi', m[:, h, :, :3], centre) + m[:, h, :, 3]
        local = np.einsum('fji,fj->fi', m[:, h, :, :3], palm - posed_centre)
        least = min(least, float(np.sqrt(((local / (HEAD_REACH + HAND_MARGIN)) ** 2).sum(axis=1)).min()))
    return least


def from_gltf_matrices(t):
    """The inverse of to_gltf_matrices, as float64."""
    g = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    t = t.astype(np.float64)
    out = np.zeros_like(t)
    out[..., :3] = g.T @ t[..., :3] @ g
    out[..., 3] = t[..., 3] @ g
    return out


def seam(rig, m):
    """
    In metres, the furthest any bone head moves from the last frame back to
    the first (the seam), the furthest one moves in the frames either side of
    the seam, and the furthest in any frame of the loop.
    """
    heads = np.einsum('fbij,bj->fbi', m[..., :3], rig.heads) + m[..., 3]
    steps = np.linalg.norm(np.diff(heads, axis=0), axis=2)
    jump = np.linalg.norm(heads[0] - heads[-1], axis=1)
    around = np.maximum(steps[0], steps[-1])
    return float(jump.max()), float(around.max()), float(steps.max())


def bake(rig, sources):
    """
    The bone animation texture (rows, bones * 3, 4) as float16 in glTF space,
    the catalogue of clips, and the Blender-space matrices for the renders.
    """
    clips = build_clips(rig, sources)
    rows, catalogue, blender = [], {}, {}
    row = 0
    for entry, d, hips in clips:
        heads = rig.heads_from(d, hips)
        m = rig.matrices(d, heads)
        baked = to_gltf_matrices(m).astype(np.float16)
        jump, around, step = seam(rig, m)
        frames = len(m)
        entry.update({
            'row': row,
            'frames': frames,
            'loop': {'start': row, 'end': row + frames},
            'seamMetres': round(jump, 4),
            'stepsBesideSeamMetres': round(around, 4),
            'largestStepMetres': round(step, 4),
        })
        if entry['group'] == 'moment':
            # Measured on the float16 data, as the app plays it.
            played = from_gltf_matrices(baked)
            entry['footSlideMetres'] = round(foot_slide(rig, played), 4)
            entry['handClearance'] = round(hand_clearance(rig, played), 3)
        rows.append(baked.reshape(frames, -1, 4))
        blender[entry['id']] = m
        catalogue[entry['id']] = entry
        row += frames
    # Half-time and double-time versions: the same rows, counted as twice or
    # half as many beats at twice or half the tempo, so a dancer moves on
    # every other beat of a fast Track, or twice a beat of a slow one.
    for entry in list(catalogue.values()):
        if entry['group'] not in TIMED_GROUPS:
            continue
        base = {k: entry[k] for k in ('group', 'style', 'row', 'frames', 'loop', 'source') if k in entry}
        catalogue[f'{entry["id"]}-half-time'] = {'id': f'{entry["id"]}-half-time', **base, 'of': entry['id'], 'beats': entry['beats'] * 2, 'bpm': round(entry['bpm'] * 2, 2), 'timing': 'half-time'}
        catalogue[f'{entry["id"]}-double-time'] = {'id': f'{entry["id"]}-double-time', **base, 'of': entry['id'], 'beats': entry['beats'] // 2, 'bpm': round(entry['bpm'] / 2, 2), 'timing': 'double-time'}
    texture = np.concatenate(rows)
    return texture, catalogue, blender


def animations_catalogue(rig, texture, catalogue):
    """What the asset manifest says about the bone animation texture."""
    groups, styles = {}, {}
    for clip in catalogue.values():
        timing = clip.get('timing', 'normal')
        # A Dance Style's loops are listed under their style, not with the general club loops.
        into = styles.setdefault(clip['style'], {}) if 'style' in clip else groups
        into.setdefault(clip['group'], {}).setdefault(timing, []).append(clip['id'])
    return {
        'format': {
            'type': 'RGBA16F',
            'width': int(texture.shape[1]),
            'height': int(texture.shape[0]),
            'texelsPerBone': 3,
            'bones': rig.names,
            'framesPerBeat': FRAMES_PER_BEAT,
            'layout': 'Row r is one frame. Texels 3b, 3b+1 and 3b+2 are rows 0-2 of bone b\'s 3x4 matrix M (b in `bones` order, the skin\'s joint order), which moves a point of the bind pose, in metres in glTF space, to where it is posed. Little-endian float16, rows one after another, no header. Every body and level of detail shares it. The GLB\'s positions are quantised: a vertex\'s skinning matrix for bone b is M * R, where R = joint world matrix at rest * inverse bind matrix, which is the same for every bone (the dequantize transform).',
            'timing': 'A clip of `beats` beats authored at `bpm` plays at (Track BPM / bpm) speed, so each beat lands on the Track\'s. Blend between the two frames either side. Half-time and double-time versions share their loop\'s rows.',
            'styles': 'A clip with a `style` belongs to that Dance Style (app issue #164): it is listed under `styles`, not `groups`, and played in place of its Energy Group\'s general loops while the style is danced. Idle sway has no style versions.',
        },
        'energyGroups': list(ENERGY_GROUPS),
        'groups': groups,
        'styles': styles,
        'clips': catalogue,
    }


# The reactions and Crowd Behaviour clips #157 asks for.
REACTIONS = ('boo', 'turn-away', 'look-aside', 'murmur', 'cheer', 'phone', 'lighter', 'crowd-surf', 'walk', 'shout', 'stand-side')
# The Music Moment clips the app's issue #211 asks for.
MOMENTS = ('moment-hands-up', 'moment-clap', 'moment-crouch', 'moment-sway', 'moment-sway-phone', 'moment-sway-lighter')
SEAM_SLACK = 1.5  # a seam may move up to this many times the steps beside it (plus 5 mm)


def check(animations):
    """The bake's own checks: seams, beat counts, the texture's size, every group, reaction and Music Moment, feet and hands."""
    problems = []
    height = animations['format']['height']
    if height > MAX_ROWS:
        problems.append(f'the animation texture is {height} rows; WebGL2 only promises {MAX_ROWS}')
    clips = animations['clips']
    for clip in clips.values():
        if 'of' in clip:
            loop = clips[clip['of']]
            if clip['frames'] != loop['frames'] or abs(clip['beats'] / clip['bpm'] - loop['beats'] / loop['bpm']) > 1e-3:
                problems.append(f'{clip["id"]}: doesn\'t last as long as {loop["id"]}, the loop it times differently')
        elif clip['frames'] != clip['beats'] * FRAMES_PER_BEAT:
            problems.append(f'{clip["id"]}: {clip["frames"]} frames for {clip["beats"]} beats at {FRAMES_PER_BEAT} a beat')
        if 'of' in clip:
            continue
        if clip['beats'] % 2:
            problems.append(f'{clip["id"]}: {clip["beats"]} beats; loops are an even number of beats, so each has a double-time version')
        if clip['seamMetres'] > SEAM_SLACK * clip['stepsBesideSeamMetres'] + 0.005:
            problems.append(f'{clip["id"]}: the seam jumps {clip["seamMetres"] * 1000:.0f} mm, against {clip["stepsBesideSeamMetres"] * 1000:.0f} mm a frame either side')
    for group in animations['energyGroups']:
        timings = animations['groups'].get(group, {})
        if len(timings.get('normal', [])) < 3:
            problems.append(f'Energy Group {group} has {len(timings.get("normal", []))} loops, not at least 3')
        for timing in ('half-time', 'double-time'):
            if len(timings.get(timing, [])) != len(timings.get('normal', [])):
                problems.append(f'Energy Group {group} lacks {timing} versions of its loops')
    for reaction in REACTIONS:
        if reaction not in clips:
            problems.append(f'no {reaction} clip')
    for style in STYLES:
        groups = animations['styles'].get(style, {})
        for group in STYLE_GROUPS:
            timings = groups.get(group, {})
            loops = timings.get('normal', [])
            if len(loops) < (2 if group == 'jump' else 1):
                problems.append(f'Dance Style {style} has {len(loops)} {group} loops')
            for timing in ('half-time', 'double-time'):
                if len(timings.get(timing, [])) != len(loops):
                    problems.append(f'Dance Style {style} lacks {timing} versions of its {group} loops')
        if not any('hands-up' in clip for clip in groups.get('jump', {}).get('normal', [])):
            problems.append(f'Dance Style {style} has no hands-up jump')
        for group in groups:
            if group not in STYLE_GROUPS:
                problems.append(f'Dance Style {style} has {group} loops; styles only have {", ".join(STYLE_GROUPS)}')
    for moment in MOMENTS:
        clip = clips.get(moment)
        if clip is None:
            problems.append(f'no {moment} clip')
            continue
        for timing in ('half-time', 'double-time'):
            if f'{moment}-{timing}' not in clips:
                problems.append(f'{moment} has no {timing} version')
        if clip['footSlideMetres'] > MAX_SLIDE:
            problems.append(f'{moment}: a planted foot slides {clip["footSlideMetres"] * 1000:.1f} mm in a frame (at most {MAX_SLIDE * 1000:.0f} mm)')
        if clip['handClearance'] < 1:
            problems.append(f'{moment}: a hand comes within {HAND_MARGIN * 1000:.0f} mm of the head and hair (clearance {clip["handClearance"]:.2f}, at least 1)')
    return problems
