"""
Renders review shots of a gear GLB under the same studio lighting, so sourcing
routes can be compared side by side.

    blender -b --factory-startup -P blender/render.py -- --glb out/raw/<id>.glb --out out/renders/<id> [--samples 96]

Writes `<out>-player.jpg` (the view from the Booth, as in the game) and
`<out>-hero.jpg` (a close three-quarter view).
"""

import argparse
import math
import os
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(__file__))
import gear_kit as kit  # noqa: E402


def args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument('--glb', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--samples', type=int, default=96)
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=800)
    return parser.parse_args(argv)


def look_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()


def area_light(name, location, target, power, size, colour=(1, 1, 1)):
    data = bpy.data.lights.new(name, 'AREA')
    data.energy = power
    data.size = size
    data.color = colour
    light = bpy.data.objects.new(name, data)
    light.location = location
    look_at(light, target)
    kit.link(light)


def main():
    options = args()
    kit.reset_scene()
    bpy.ops.import_scene.gltf(filepath=os.path.abspath(options.glb))
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = options.samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = options.width
    scene.render.resolution_y = options.height
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.render.image_settings.file_format = 'JPEG'
    scene.render.image_settings.quality = 88

    world = bpy.data.worlds.new('studio')
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.012, 0.012, 0.016, 1)
    scene.world = world

    # A table under the gear.
    table = kit.box('table', (2.0, 0.04, 1.2), (0, -0.02, 0))
    kit.assign(table, kit.material('table', '#121216', roughness=0.7))

    target = kit.at(0, 0.05, 0)
    area_light('key', kit.at(-0.5, 0.9, 0.6), target, 60, 0.6, (1.0, 0.96, 0.92))
    area_light('fill', kit.at(0.7, 0.5, 0.4), target, 18, 0.8, (0.8, 0.85, 1.0))
    area_light('rim', kit.at(0.2, 0.6, -0.8), target, 30, 0.5, (0.85, 0.8, 1.0))

    camera_data = bpy.data.cameras.new('camera')
    camera = bpy.data.objects.new('camera', camera_data)
    kit.link(camera)
    scene.camera = camera

    # In the game the eye is at (0, 1.4, 0.48) and a left Deck at (-0.34, 0.9, -0.05).
    shots = {
        'player': (kit.at(0.34, 0.5, 0.53), kit.at(0.0, 0.0, -0.05), 50),
        'hero': (kit.at(-0.32, 0.26, 0.38), kit.at(-0.01, 0.05, 0.02), 40),
    }
    for name, (location, aim, lens) in shots.items():
        camera.location = location
        look_at(camera, aim)
        camera_data.lens = lens
        camera_data.sensor_width = 36
        scene.render.filepath = os.path.abspath(f'{options.out}-{name}.jpg')
        bpy.ops.render.render(write_still=True)
    print('RENDERED', options.out)


main()
