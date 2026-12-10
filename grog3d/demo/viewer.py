# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The demo's 3D viewer: a self-contained three.js page (in an iframe) with the project
page's look — hemisphere + directional light, clay ``0xb4b8bd`` (roughness 0.9, metalness 0,
double-sided), three.js' normal material — and Textured / Clay / Normals / VGGT points modes
that switch in the browser."""

from __future__ import annotations

import html
import json

THREE = "https://cdn.jsdelivr.net/npm/three@0.160.0"

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<style>
html,body{margin:0;height:100%;overflow:hidden;background:#f4f5f7;font:13px system-ui,sans-serif}
#bar{position:absolute;top:8px;left:8px;display:flex;gap:6px;z-index:2;flex-wrap:wrap}
#bar button{border:1px solid #c8ccd2;background:#fff;border-radius:6px;padding:4px 10px;cursor:pointer}
#bar button.on{background:#6b8e23;color:#fff;border-color:#6b8e23}
#status{position:absolute;bottom:8px;left:10px;color:#5b6270}
canvas{display:block;width:100%;height:100%}
</style>
<script type="importmap">{"imports":{"three":"__THREE__/build/three.module.js",
"three/addons/":"__THREE__/examples/jsm/"}}</script></head>
<body><div id="bar"></div><div id="status">loading…</div><canvas id="c"></canvas>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const CFG = __CONFIG__;
const CLAY = 0xb4b8bd;
const canvas = document.getElementById('c'), status = document.getElementById('status');
const renderer = new THREE.WebGLRenderer({canvas, antialias: true});
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.setPixelRatio(window.devicePixelRatio);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf4f5f7);
const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 1000);
scene.add(new THREE.HemisphereLight(0xffffff, 0x666666, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);  // follows the camera: edges always lit
sun.position.set(0.6, 1.0, 0.8);
camera.add(sun); camera.add(sun.target); sun.target.position.set(0, 0, -1);
scene.add(camera);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
const clay = new THREE.MeshStandardMaterial({color: CLAY, roughness: 0.9, metalness: 0,
                                             side: THREE.DoubleSide});
const normals = new THREE.MeshNormalMaterial({side: THREE.DoubleSide});
const loader = new GLTFLoader();
const roots = {}, KEY = {'Textured': 'textured', 'Clay': 'mesh', 'Normals': 'mesh',
                         'VGGT points': 'points'};
let mode = CFG.mode, framed = false;

function load(key) {
  if (!roots[key]) roots[key] = new Promise((resolve, reject) =>
    loader.load(CFG.files[key], g => { scene.add(g.scene); g.scene.visible = false; resolve(g.scene); },
                undefined, reject));
  return roots[key];
}
function frame(root) {  // the reference camera sits at the origin, looking down -z
  const box = new THREE.Box3().setFromObject(root), size = box.getSize(new THREE.Vector3()).length();
  const centre = box.getCenter(new THREE.Vector3());
  camera.near = size / 1000; camera.far = size * 20; camera.updateProjectionMatrix();
  camera.position.set(0, 0.08 * size, 0.25 * size);
  controls.target.copy(centre); controls.update(); framed = true;
}
function style(root, m) {
  root.traverse(o => {
    if (o.isPoints) {
      o.material = new THREE.PointsMaterial({size: 2, sizeAttenuation: false, vertexColors: true});
    } else if (o.isMesh) {
      o.userData.texture = o.userData.texture || o.material;
      o.material = m === 'Clay' ? clay : m === 'Normals' ? normals : o.userData.texture;
    }
  });
}
async function show(m) {
  mode = m; draw();
  status.textContent = 'loading ' + m + '…';
  try {
    const root = await load(KEY[m]);
    if (mode !== m) return;
    for (const r of Object.values(roots)) (await r).visible = false;
    style(root, m); root.visible = true;
    if (!framed) frame(root);
    status.textContent = '';
  } catch (e) { status.textContent = 'could not load ' + m + ': ' + e; }
}
function draw() {
  const bar = document.getElementById('bar'); bar.innerHTML = '';
  for (const m of CFG.modes) {
    const b = document.createElement('button'); b.textContent = m; b.className = m === mode ? 'on' : '';
    b.onclick = () => show(m); bar.appendChild(b);
  }
}
new ResizeObserver(() => {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
}).observe(canvas);
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
show(mode);
</script></body></html>"""


def viewer_html(
    files: dict[str, str], mode: str, height: int = 560, caption: str = ""
) -> str:
    """The viewer iframe for ``files`` (``mesh``: repaired mesh GLB; ``points``: VGGT points
    GLB; optional ``textured``: textured GLB; Y-up, local paths served by Gradio), opening on
    ``mode``, with ``caption`` in small text under it."""
    modes = (["Textured"] if "textured" in files else []) + [
        "Clay",
        "Normals",
        "VGGT points",
    ]
    config = {
        "files": {k: f"/gradio_api/file={v}" for k, v in files.items()},
        "modes": modes,
        "mode": mode if mode in modes else "Clay",
    }
    page = PAGE.replace("__THREE__", THREE).replace("__CONFIG__", json.dumps(config))
    frame = (
        f'<iframe srcdoc="{html.escape(page, quote=True)}" '
        f'style="width:100%;height:{height}px;border:0;border-radius:8px"></iframe>'
    )
    if caption:
        frame += (
            '<div style="font-size:13px;color:#5b6270;margin-top:4px">'
            f"{html.escape(caption)}</div>"
        )
    return frame
