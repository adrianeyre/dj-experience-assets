// A three.js stage for one model at a time, shared by the index's preview and
// the 3D viewer: the Meshopt and KTX2 loaders, studio lighting with a soft
// shadow on the floor, orbit controls (drag to turn and tilt, right-drag or
// shift-drag to pan, scroll or pinch to zoom) and framing. It renders only
// while it is on screen and the tab is visible.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

export const THREE_BASE = 'https://cdn.jsdelivr.net/npm/three@0.170.0';

/** Whether the viewer asked for less motion. */
export const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

// The crowd's colours are a tint mask the app fills from a Venue's palettes; here each part gets one plain colour.
const CROWD_TINTS = { body: 0xc68e6a, outfit: 0x3d6fb6, hair: 0x3a2618 };
export const CROWD_PART = /^[a-z]+-\d+-(body|outfit|hair)-/;

let sharedLoader = null;
const cache = new Map();

/**
 * Creates a stage in `host` (an element that sizes it). Returns its API.
 *
 * @param {HTMLElement} host
 * @param {{ spin?: boolean, label?: string }} [options]
 */
export function createStage(host, { spin = false, label = 'The model' } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const canvas = renderer.domElement;
  canvas.className = 'stage-canvas';
  canvas.tabIndex = 0;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', `${label}. Drag to turn and tilt, right-drag or shift-drag to pan, scroll or pinch to zoom; the arrow keys pan.`);
  host.prepend(canvas);

  if (!sharedLoader) {
    const ktx2 = new KTX2Loader().setTranscoderPath(`${THREE_BASE}/examples/jsm/libs/basis/`).detectSupport(renderer);
    sharedLoader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).setKTX2Loader(ktx2);
  }

  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.9;

  const key = new THREE.DirectionalLight(0xffffff, 1.6);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.radius = 6;
  key.shadow.bias = -0.0005;
  const rim = new THREE.DirectionalLight(0xff8fb5, 0.7);
  scene.add(key, key.target, rim, new THREE.HemisphereLight(0xffffff, 0x2a2835, 0.5));

  const floor = new THREE.Mesh(new THREE.CircleGeometry(1, 64), new THREE.ShadowMaterial({ opacity: 0.32 }));
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 200);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.screenSpacePanning = true;
  controls.autoRotateSpeed = 1.2;
  controls.autoRotate = spin && !reducedMotion();
  controls.listenToKeyEvents(canvas);
  // A drag stops the spin, so the model stays where it was put.
  controls.addEventListener('start', () => {
    if (controls.autoRotate) {
      controls.autoRotate = false;
      api.onSpinChange?.(false);
    }
  });

  let current = null;
  let wireframe = false;
  let visible = true;

  const resize = () => {
    const { clientWidth: w, clientHeight: h } = host;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  const resizer = new ResizeObserver(resize);
  resizer.observe(host);
  const watcher = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; });
  watcher.observe(host);

  /** The bounds of what's visible of the model. */
  function bounds() {
    const box = new THREE.Box3();
    if (!current) return box;
    current.updateMatrixWorld(true);
    current.traverseVisible((o) => { if (o.isMesh) box.expandByObject(o); });
    return box;
  }

  /** Frames the visible model from three-quarters above, with the floor and light under it. */
  function frame() {
    const box = bounds();
    if (box.isEmpty()) return;
    const size = box.getSize(new THREE.Vector3());
    const centre = box.getCenter(new THREE.Vector3());
    const radius = Math.max(size.length() / 2, 0.01);
    const fit = radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2));
    const distance = fit * (camera.aspect < 1 ? 1.15 / Math.max(camera.aspect, 0.5) : 0.92);
    camera.position.copy(centre).add(new THREE.Vector3(0.55, 0.42, 1).normalize().multiplyScalar(distance));
    camera.near = distance / 100;
    camera.far = distance * 100;
    camera.updateProjectionMatrix();
    controls.target.copy(centre);
    controls.minDistance = radius * 0.15;
    controls.maxDistance = distance * 5;
    controls.update();

    floor.position.set(centre.x, box.min.y - radius * 0.002, centre.z);
    floor.scale.setScalar(radius * 3);
    key.position.copy(centre).add(new THREE.Vector3(radius * 1.5, radius * 3, radius * 2));
    key.target.position.copy(centre);
    const shadow = key.shadow.camera;
    shadow.left = shadow.bottom = -radius * 1.6;
    shadow.right = shadow.top = radius * 1.6;
    shadow.near = radius * 0.1;
    shadow.far = radius * 8;
    shadow.updateProjectionMatrix();
    rim.position.copy(centre).add(new THREE.Vector3(-radius * 2, radius, -radius * 2));
  }

  function applyWireframe() {
    current?.traverse((o) => {
      if (!o.isMesh) return;
      for (const material of [o.material].flat()) material.wireframe = wireframe;
    });
  }

  const api = {
    renderer,
    scene,
    camera,
    controls,
    canvas,
    /** Called with the new state when a drag stops the spin. */
    onSpinChange: null,
    get model() {
      return current;
    },

    /** Loads a GLB (cached by URL), reporting progress from 0 to 1. */
    async load(url, onProgress) {
      if (!cache.has(url)) {
        cache.set(url, sharedLoader.loadAsync(url, (event) => {
          if (event.lengthComputable) onProgress?.(event.loaded / event.total);
        }));
      }
      try {
        const gltf = await cache.get(url);
        onProgress?.(1);
        return gltf;
      } catch (error) {
        cache.delete(url);
        throw error;
      }
    },

    /** Shows a loaded glTF scene in place of the last. */
    show(object, { crowd = false } = {}) {
      if (current) scene.remove(current);
      current = object;
      object.traverse((o) => {
        if (!o.isMesh) return;
        o.castShadow = true;
        o.receiveShadow = true;
        if (crowd && !o.userData.tinted) {
          const part = CROWD_PART.exec(o.name)?.[1] ?? 'body';
          o.material = o.material.clone();
          o.material.vertexColors = false;
          o.material.color.set(CROWD_TINTS[part]);
          o.userData.tinted = true;
        }
      });
      scene.add(object);
      applyWireframe();
      frame();
    },

    frame,

    setSpin(on) {
      controls.autoRotate = on;
    },
    get spinning() {
      return controls.autoRotate;
    },

    setWireframe(on) {
      wireframe = on;
      applyWireframe();
    },

    /** The current view as a PNG data URL. */
    snapshot() {
      renderer.render(scene, camera);
      return canvas.toDataURL('image/png');
    },

    dispose() {
      renderer.setAnimationLoop(null);
      resizer.disconnect();
      watcher.disconnect();
      controls.dispose();
      renderer.dispose();
      canvas.remove();
    },
  };

  resize();
  renderer.setAnimationLoop(() => {
    if (!visible || document.hidden) return;
    controls.update();
    renderer.render(scene, camera);
  });
  return api;
}
