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
  keyed by hand below, as poses over beats.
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
    if pose.feet:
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
    return d, hips_head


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

    return {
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
    {'id': 'groove-nod', 'group': 'groove', 'beats': 4, 'keyed': 'nod', 'bpm': REFERENCE_BPM},
    {'id': 'groove-two-step', 'group': 'groove', 'beats': 4, 'keyed': 'two-step', 'bpm': REFERENCE_BPM},
    {'id': 'groove-bob-clap', 'group': 'groove', 'beats': 4, 'keyed': 'bob-clap', 'bpm': REFERENCE_BPM},
    # Full dancing.
    {'id': 'dance-111', 'group': 'dance', 'beats': 8, 'mocap': {'clip': '111_05', 'seconds': (0.3, 7.5)}},
    {'id': 'dance-113', 'group': 'dance', 'beats': 8, 'mocap': {'clip': '113_04', 'seconds': (0.3, 8.0)}},
    {'id': 'dance-twist', 'group': 'dance', 'beats': 8, 'mocap': {'clip': '141_12', 'seconds': (0.2, 4.6)}},
    {'id': 'dance-mickey', 'group': 'dance', 'beats': 8, 'mocap': {'clip': '120_05', 'seconds': (0.5, 11.0)}},
    # Jumping with hands up.
    {'id': 'jump-hands-up', 'group': 'jump', 'beats': 4, 'keyed': 'jump-hands-up', 'bpm': REFERENCE_BPM},
    {'id': 'jump-fist-pump', 'group': 'jump', 'beats': 4, 'keyed': 'fist-pump', 'bpm': REFERENCE_BPM},
    {'id': 'jump-pogo', 'group': 'jump', 'beats': 4, 'keyed': 'pogo', 'bpm': REFERENCE_BPM},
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
# The Dance Styles, and the Energy Groups each has its own loops in (idle sway is shared).
STYLES = ('skank', 'footwork', 'stomp', 'conga')
STYLE_GROUPS = ('groove', 'dance', 'jump')
CMU_DESCRIPTIONS = {
    '137_28': 'Normal Wait', '140_06': 'Idle', '140_07': 'Idle', '111_05': 'Dance', '113_04': 'Dance',
    '141_12': 'Dance, Twist', '120_05': 'Mickey Dance', '07_01': 'walk',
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
        rows.append(baked.reshape(frames, -1, 4))
        blender[entry['id']] = m
        catalogue[entry['id']] = entry
        row += frames
    # Half-time and double-time versions: the same rows, counted as twice or
    # half as many beats at twice or half the tempo, so a dancer moves on
    # every other beat of a fast Track, or twice a beat of a slow one.
    for entry in list(catalogue.values()):
        if entry['group'] not in ENERGY_GROUPS:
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
SEAM_SLACK = 1.5  # a seam may move up to this many times the steps beside it (plus 5 mm)


def check(animations):
    """The bake's own checks: seams, beat counts, the texture's size, and every group and reaction."""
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
    return problems
