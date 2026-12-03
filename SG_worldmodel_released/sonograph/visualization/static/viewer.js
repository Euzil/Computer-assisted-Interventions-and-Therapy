import * as THREE from "/vendor/three/three.module.min.js";
import { OrbitControls } from "/vendor/three/OrbitControls.js";
import { OBJLoader } from "/vendor/three/OBJLoader.js";

const $ = (id) => document.getElementById(id);
const SG_COLORS = {
  1: "#8b5cf6",
  2: "#d9992d",
  3: "#2c9a62",
  4: "#d26d60",
  6: "#d64060",
  7: "#527bd9",
  14: "#8e96a6",
};
const C = {
  muted: "#7b909c",
  accent: "#087f8c",
  plan: "#a47942",
  band: "#edf6f3",
  ok: "#13845b",
  cursor: "#243e4a",
};
const REASONS = {
  SHORTEST_GOAL_REACHING_PATH: "imagined goal match → shortest path",
  CLOSEST_GRAPH_FALLBACK: "no imagined match → closest imagined SG",
  NO_GOAL_REACHED: "no imagined match → no action",
  NO_EXECUTABLE_CANDIDATE: "no candidate passed the surface check",
  NO_VALID_TRAJECTORY: "no valid consensus trajectory",
};
const fmt = (x, n = 3) => (Number.isFinite(x) ? Number(x).toFixed(n) : "—");

let run = null,
  episode = null,
  goalRows = [],
  sceneData = null,
  stateIndex = 0,
  plan = null,
  traces = [],
  tracesLoading = false,
  branch = 1,
  predicted = null,
  playing = null;
let observeToken = 0,
  planToken = 0,
  frameToken = 0,
  imageTimer = null,
  caseToken = 0,
  episodeToken = 0,
  sliceToken = 0;
let live = null,
  liveStatus = null,
  liveVersion = -1,
  polling = false; // live mode: tools/live_closed_loop.py
const traceCache = new Map();
const pending = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
const legacy = () => run && run.viewer_mode === "project_default";
const nav = () =>
  run && run.navigation
    ? run.navigation
    : {
        mode: legacy() ? "legacy" : "hybrid",
        arrival: legacy() ? "stop" : "full_sg",
        no_match_fallback: legacy() ? null : "none",
        save_traces: true,
      };
const tau = () =>
  run &&
  run.full_sg_reference &&
  Number.isFinite(run.full_sg_reference.threshold)
    ? run.full_sg_reference.threshold
    : null;
const persistence = () =>
  run && run.stop_rule ? Number(run.stop_rule.persistence || 3) : 3;
const arrivalStep = (row) =>
  nav().arrival === "stop"
    ? row.first_stop_rule_step
    : row.first_full_sg_match_step;
const detailsOpen = () => $("more").open;

function message(text) {
  $("error").textContent = text;
  $("error").style.display = text ? "block" : "none";
}
async function api(url) {
  const r = await fetch(url);
  const d = await r.json();
  if (!r.ok) throw Error(d.error || "Request failed: " + url);
  return d;
}
function handle(fn) {
  return async (...a) => {
    try {
      await fn(...a);
    } catch (e) {
      message(e.message);
      console.error(e);
    }
  };
}
function option(value, label) {
  const o = document.createElement("option");
  o.value = value;
  o.textContent = label;
  return o;
}
function endpoint(kind, suffix = "") {
  return (
    "/api/" +
    kind +
    "/" +
    encodeURIComponent($("caseSelect").value) +
    "/" +
    encodeURIComponent($("startSelect").value) +
    suffix
  );
}
function values(id, entries) {
  const node = $(id);
  node.replaceChildren();
  if (!entries) return;
  for (const [k, v] of Object.entries(entries)) {
    node.append(k);
    const b = document.createElement("b");
    b.textContent = v;
    node.append(b);
  }
}

/* ---------- 3D stage ---------- */
let renderer = null,
  scene3 = null,
  camera = null,
  controls = null,
  dirty = true;
const groups = {};
const cutPlane = new THREE.Plane();
const surfaceColors = {
  1: "#a998ad",
  2: "#aa978a",
  3: "#648d73",
  4: "#bf9b96",
  6: "#af8280",
  7: "#829dad",
  13: "#c4ced2",
  14: "#d1c9b8",
};
let probeModel = null;
const cutawayEnabled = () => $("toggleCutaway").classList.contains("on");
function updateCutaway() {
  if (!episode || !camera) return;
  const T = episode.states[stateIndex].pose_world_T;
  const normal = new THREE.Vector3(T[0][1], T[1][1], T[2][1]);
  // Retain the half behind the current CT plane as seen by the camera.
  if (normal.dot(camera.position.clone().sub(vec(T))) > 0) normal.negate();
  cutPlane.setFromNormalAndCoplanarPoint(normal, vec(T));
}
function setCutaway() {
  groups.body?.traverse((o) => {
    if (!o.material) return;
    o.material.clippingPlanes = cutawayEnabled() ? [cutPlane] : [];
    o.material.needsUpdate = true;
  });
  updateCutaway();
  dirty = true;
}
async function loadProbeModel() {
  try {
    const obj = await new OBJLoader().loadAsync("/api/probe-model");
    // Same L15 alignment as GraphLearning: metres to mm, +90 degrees about x,
    // then put the contact footprint at the origin of the saved probe pose.
    obj.scale.setScalar(1000);
    obj.rotation.x = Math.PI / 2;
    obj.updateMatrixWorld(true);
    const center = new THREE.Box3()
      .setFromObject(obj)
      .getCenter(new THREE.Vector3());
    obj.position.sub(center.add(new THREE.Vector3(0, 0, 73.8)));
    const material = new THREE.MeshStandardMaterial({
      color: "#eeeae2",
      roughness: 0.6,
      metalness: 0.08,
      side: THREE.DoubleSide,
    });
    obj.traverse((o) => {
      if (!o.isMesh) return;
      const old = Array.isArray(o.material) ? o.material : [o.material];
      old.forEach((m) => m.dispose());
      o.material = material;
      o.userData.sharedResources = true;
    });
    probeModel = obj;
    drawProbe();
  } catch (error) {
    console.warn("Probe mesh unavailable; using the contact marker.", error);
  }
}
const vec = (T) => new THREE.Vector3(T[0][3], T[1][3], T[2][3]);
function clear(g) {
  for (const c of [...g.children]) {
    g.remove(c);
    c.traverse((x) => {
      if (x.userData.sharedResources) return;
      x.geometry?.dispose();
      const materials = Array.isArray(x.material) ? x.material : [x.material];
      materials.forEach((m) => m?.dispose());
    });
  }
}
function tube(poses, color, radius, opacity = 1) {
  const p = poses.map(vec);
  if (p.length < 2) return new THREE.Group();
  const mesh = new THREE.Mesh(
    new THREE.TubeGeometry(
      new THREE.CatmullRomCurve3(p, false, "centripetal"),
      Math.min(600, p.length * 3),
      radius,
      8,
      false,
    ),
    new THREE.MeshBasicMaterial({
      color,
      transparent: opacity < 1,
      opacity,
      depthTest: true,
    }),
  );
  mesh.renderOrder = 20;
  return mesh;
}
function thin(poses, color, opacity) {
  const g = new THREE.BufferGeometry().setFromPoints(poses.map(vec));
  const l = new THREE.Line(
    g,
    new THREE.LineBasicMaterial({
      color,
      transparent: true,
      opacity,
      depthTest: true,
    }),
  );
  l.renderOrder = 10;
  return l;
}
function ball(p, color, r, opacity = 1) {
  const m = new THREE.Mesh(
    new THREE.SphereGeometry(r, 20, 14),
    new THREE.MeshBasicMaterial({
      color,
      transparent: opacity < 1,
      opacity,
      depthTest: true,
    }),
  );
  m.position.copy(p);
  m.renderOrder = 30;
  return m;
}
function setPose(o, T) {
  o.position.copy(vec(T));
  o.setRotationFromMatrix(
    new THREE.Matrix4().makeBasis(
      new THREE.Vector3(T[0][0], T[1][0], T[2][0]),
      new THREE.Vector3(T[0][1], T[1][1], T[2][1]),
      new THREE.Vector3(T[0][2], T[1][2], T[2][2]),
    ),
  );
}
// Imaging fan in the probe frame (x lateral, z depth), matching the rendered CT
// slice: pixel (u, v) maps linearly to (x, z), see SliceSampler.build_probe_grid.
function imaging() {
  const m = sceneData?.imaging || {
    sector_deg: 70,
    radius_mm: 46,
    depth_mm: 180,
    image_size: [522, 393],
  };
  const half = (m.sector_deg * Math.PI) / 360,
    near = m.radius_mm,
    far = m.depth_mm + m.radius_mm;
  return { half, near, far, W: m.image_size[0], H: m.image_size[1] };
}
function makeFan(color, fillOpacity, lineOpacity) {
  const { half, near, far } = imaging(),
    n = 40,
    v = [],
    q = [],
    edge = [];
  for (let i = 0; i <= n; i++) {
    const a = -half + (2 * half * i) / n;
    for (const r of [near, far])
      v.push(r * Math.sin(a), 0, r * Math.cos(a) - near);
  }
  for (let i = 0; i < n; i++) {
    const k = 2 * i;
    q.push(k, k + 1, k + 3, k, k + 3, k + 2);
  }
  for (let i = 0; i <= n; i++)
    edge.push(new THREE.Vector3(v[6 * i], 0, v[6 * i + 2]));
  for (let i = n; i >= 0; i--)
    edge.push(new THREE.Vector3(v[6 * i + 3], 0, v[6 * i + 5]));
  const group = new THREE.Group();
  if (fillOpacity > 0) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(v, 3));
    g.setIndex(q);
    const fill = new THREE.Mesh(
      g,
      new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity: fillOpacity,
        side: THREE.DoubleSide,
        depthWrite: false,
        depthTest: true,
      }),
    );
    fill.renderOrder = 33;
    group.add(fill);
  }
  const outline = new THREE.LineLoop(
    new THREE.BufferGeometry().setFromPoints(edge),
    new THREE.LineBasicMaterial({
      color,
      transparent: true,
      opacity: lineOpacity,
      depthTest: true,
    }),
  );
  outline.renderOrder = 36;
  group.add(outline);
  return group;
}
function slicePlane(texture) {
  const { half, near, far } = imaging(),
    xm = far * Math.sin(half),
    z0 = Math.cos(half) * near - near,
    z1 = far - near,
    g = new THREE.BufferGeometry();
  g.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(
      [-xm, 0, z0, xm, 0, z0, -xm, 0, z1, xm, 0, z1],
      3,
    ),
  );
  g.setAttribute(
    "uv",
    new THREE.Float32BufferAttribute([0, 1, 1, 1, 0, 0, 1, 0], 2),
  );
  g.setIndex([0, 2, 1, 1, 2, 3]);
  const m = new THREE.Mesh(
    g,
    new THREE.MeshBasicMaterial({
      map: texture,
      alphaTest: 0.5,
      side: THREE.DoubleSide,
      depthWrite: true,
      depthTest: true,
    }),
  );
  m.renderOrder = 34;
  return m;
}
function probeAt(T, color, fanOpacity, texture = null, imagined = false) {
  const carrier = new THREE.Group();
  setPose(carrier, T);
  if (!imagined && probeModel) carrier.add(probeModel.clone(true));
  else carrier.add(ball(new THREE.Vector3(0, 0, -3), color, 2.2));
  carrier.add(makeFan(color, texture ? 0 : fanOpacity, 0.65));
  if (texture) carrier.add(slicePlane(texture));
  return carrier;
}
/* The current CT slice, pasted onto the 3D imaging fan (outside the sector is transparent). */
const slice = {
  canvas: document.createElement("canvas"),
  texture: null,
  mask: null,
  images: null,
  state: null,
};
function sectorMask() {
  const { half, near, far, W, H } = imaging(),
    maxX = Math.sin(half),
    minZ = (Math.cos(half) * near) / far,
    mask = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    const cy = (y / H) * (1 - minZ) + minZ;
    for (let x = 0; x < W; x++) {
      const cx = ((x / W) * 2 - 1) * maxX,
        d = Math.hypot(cx, cy);
      mask[y * W + x] =
        d >= near / far && d <= 1 && Math.abs(Math.atan2(cx, cy)) <= half
          ? 1
          : 0;
    }
  }
  return mask;
}
function composeSlice() {
  if (!slice.images) return;
  const { W, H } = imaging(),
    c = slice.canvas;
  if (c.width !== W || c.height !== H || !slice.mask) {
    c.width = W;
    c.height = H;
    slice.mask = sectorMask();
  }
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;
  ctx.drawImage(slice.images[0], 0, 0, W, H);
  if ($("view").classList.contains("labels")) {
    ctx.globalCompositeOperation = "screen";
    ctx.globalAlpha = 0.55;
    ctx.drawImage(slice.images[1], 0, 0, W, H);
    ctx.globalCompositeOperation = "source-over";
    ctx.globalAlpha = 1;
  }
  const px = ctx.getImageData(0, 0, W, H);
  for (let i = 0; i < W * H; i++) px.data[4 * i + 3] = slice.mask[i] ? 255 : 0;
  ctx.putImageData(px, 0, 0);
  if (!slice.texture) {
    slice.texture = new THREE.CanvasTexture(c);
    slice.texture.colorSpace = THREE.SRGBColorSpace;
  } else slice.texture.needsUpdate = true;
}
async function updateSlice(images, stateId) {
  const load = (src) =>
    new Promise((ok, fail) => {
      const im = new Image();
      im.onload = () => ok(im);
      im.onerror = fail;
      im.src = src;
    });
  const token = ++sliceToken,
    loaded = await Promise.all([load(images.ct), load(images.labels)]);
  if (
    token !== sliceToken ||
    episode?.states[stateIndex]?.state_index !== stateId
  )
    return;
  slice.images = loaded;
  slice.state = stateId;
  composeSlice();
  drawProbe();
}
function makeControls() {
  const target = controls ? controls.target.clone() : null;
  controls?.dispose();
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.addEventListener("change", () => (dirty = true));
  if (target) controls.target.copy(target);
}
function initStage() {
  const box = $("stage");
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  } catch (e) {
    box.insertAdjacentHTML(
      "beforeend",
      '<div class="empty">3D view needs WebGL</div>',
    );
    return;
  }
  renderer.localClippingEnabled = true;
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(box.clientWidth, box.clientHeight);
  box.prepend(renderer.domElement);
  scene3 = new THREE.Scene();
  scene3.background = new THREE.Color("#f5f7f8");
  scene3.add(new THREE.HemisphereLight(0xffffff, 0xaeb9c1, 1.3));
  const key = new THREE.DirectionalLight(0xffffff, 1.8);
  key.position.set(300, 450, 550);
  scene3.add(key);
  const fill = new THREE.DirectionalLight(0xe1e9ef, 0.7);
  fill.position.set(-400, -100, 100);
  scene3.add(fill);
  camera = new THREE.PerspectiveCamera(
    40,
    box.clientWidth / box.clientHeight,
    1,
    6000,
  );
  camera.up.set(0, 0, 1);
  makeControls();
  for (const k of ["body", "goals", "goalFans", "path", "plans", "probe"])
    scene3.add((groups[k] = new THREE.Group()));
  groups.goals.visible = false;
  groups.goalFans.visible = false;
  groups.plans.visible = $("togglePlans").classList.contains("on");
  loadProbeModel();
  new ResizeObserver(() => {
    if (!box.clientWidth) return;
    camera.aspect = box.clientWidth / box.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(box.clientWidth, box.clientHeight);
    if (episode) applyView(viewMode);
    dirty = true;
  }).observe(box);
  const loop = () => {
    requestAnimationFrame(loop);
    if (controls.update()) dirty = true;
    if (dirty) {
      updateCutaway();
      renderer.render(scene3, camera);
      dirty = false;
    }
  };
  loop();
}
function pointAnatomy(data, excluded = new Set()) {
  const by = {};
  data.labels.forEach((l, i) => {
    if (!excluded.has(l))
      (by[l] ??= []).push(...data.points.slice(3 * i, 3 * i + 3));
  });
  for (const [label, raw] of Object.entries(by)) {
    const n = +label;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(raw, 3));
    const cloud = new THREE.Points(
      g,
      new THREE.PointsMaterial({
        color: surfaceColors[n] || "#a5afb5",
        size: n === data.target_label ? 1.8 : 1,
        sizeAttenuation: false,
        transparent: true,
        opacity: n === data.target_label ? 0.8 : 0.18,
        depthWrite: false,
        clippingPlanes: cutawayEnabled() ? [cutPlane] : [],
      }),
    );
    cloud.userData.label = n;
    cloud.visible = n !== 13 || $("toggleSkin").classList.contains("on");
    groups.body.add(cloud);
  }
}
async function drawBody() {
  if (!scene3) return;
  clear(groups.body);
  clear(groups.goals);
  if (!sceneData) return;
  const data = sceneData;
  delete $("stage").dataset.anatomy;
  $("targetLabel").textContent =
    data.target_label === 3 ? "Gallbladder" : "Pancreas";
  $("targetSwatch").style.background = surfaceColors[data.target_label];
  pointAnatomy(data);
  data.goal_views.forEach((g) => {
    groups.goals.add(
      ball(new THREE.Vector3(...g.position_world), "#7a7a8d", 2),
    );
  });
  $("anatomyStatus").textContent = "Loading anatomy surfaces…";
  dirty = true;
  const loaded = await Promise.all(
    (data.surfaces || []).map(async (row) => {
      try {
        const obj = await new OBJLoader().loadAsync(row.url);
        obj.userData.label = row.label;
        const target = row.label === data.target_label;
        const skin = row.label === 13;
        const material = new THREE.MeshStandardMaterial({
          color: surfaceColors[row.label] || "#a5afb5",
          roughness: 0.8,
          metalness: 0,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: skin ? 0.08 : target ? 1 : row.label === 14 ? 0.55 : 0.44,
          depthWrite: target,
          clippingPlanes: cutawayEnabled() ? [cutPlane] : [],
        });
        obj.traverse((o) => {
          if (!o.isMesh) return;
          const old = Array.isArray(o.material) ? o.material : [o.material];
          old.forEach((m) => m.dispose());
          o.material = material;
          o.renderOrder = skin ? 4 : target ? 1 : 2;
        });
        obj.visible = !skin || $("toggleSkin").classList.contains("on");
        return obj;
      } catch (error) {
        console.warn(
          "Surface unavailable; retaining its point cloud.",
          row.label,
          error,
        );
        return null;
      }
    }),
  );
  const objects = loaded.filter(Boolean);
  if (data !== sceneData) {
    const discarded = new THREE.Group();
    discarded.add(...objects);
    clear(discarded);
    return;
  }
  clear(groups.body);
  pointAnatomy(data, new Set(objects.map((o) => o.userData.label)));
  groups.body.add(...objects);
  // Apply the current controls, which may have changed while meshes loaded.
  groups.body.children.forEach((o) => {
    if (o.userData.label === 13)
      o.visible = $("toggleSkin").classList.contains("on");
  });
  setCutaway();
  $("anatomyStatus").textContent = objects.length
    ? "CT anatomy · probe-aligned section"
    : "CT point cloud · probe-aligned section";
  $("stage").dataset.anatomy = objects.length ? "surfaces" : "points";
  dirty = true;
}
let viewMode = "3d";
function sceneCenter() {
  const pts = episode.states.map((s) => vec(s.pose_world_T));
  if (sceneData) {
    sceneData.goal_views.forEach((g) =>
      pts.push(new THREE.Vector3(...g.position_world)),
    );
    sceneData.labels.forEach((l, i) => {
      if (l === sceneData.target_label && i % 5 === 0)
        pts.push(
          new THREE.Vector3(
            sceneData.points[3 * i],
            sceneData.points[3 * i + 1],
            sceneData.points[3 * i + 2],
          ),
        );
    });
  }
  const box = new THREE.Box3().setFromPoints(pts);
  return [
    box.getCenter(new THREE.Vector3()),
    Math.max(box.getSize(new THREE.Vector3()).length(), 260),
  ];
}
function placeCamera(center, direction, up, distance) {
  camera.up.copy(up);
  makeControls();
  controls.target.copy(center);
  camera.position
    .copy(center)
    .addScaledVector(
      direction.normalize(),
      distance * Math.max(1, 1 / camera.aspect),
    );
  camera.lookAt(center);
  controls.update();
  dirty = true;
}
function applyView(mode = viewMode) {
  if (!camera || !episode) return;
  viewMode = mode;
  document
    .querySelectorAll("#views button")
    .forEach((b) => b.classList.toggle("on", b.dataset.view === mode));
  const cranial = new THREE.Vector3(0, 0, 1);
  if (mode === "plane") {
    // face-on to the imaging plane: probe at the top, lateral axis to the right, as in the CT image
    const T = episode.states[stateIndex].pose_world_T,
      { near, far } = imaging(),
      y = new THREE.Vector3(T[0][1], T[1][1], T[2][1]),
      z = new THREE.Vector3(T[0][2], T[1][2], T[2][2]);
    placeCamera(
      vec(T).addScaledVector(z, 20),
      y,
      z.clone().negate(),
      far * 2.5,
    );
    return;
  }
  const [center, size] = sceneCenter();
  // World axes: +x patient right, +y anterior (skin normal), +z cranial.
  if (mode === "front")
    placeCamera(center, new THREE.Vector3(0, 1, 0), cranial, size * 1.4);
  else if (mode === "side")
    placeCamera(center, new THREE.Vector3(1, 0, 0), cranial, size * 1.4);
  else {
    const T = episode.states[stateIndex].pose_world_T;
    const lateral = new THREE.Vector3(T[0][0], T[1][0], T[2][0]);
    const normal = new THREE.Vector3(T[0][1], T[1][1], T[2][1]);
    const depth = new THREE.Vector3(T[0][2], T[1][2], T[2][2]);
    const focus = vec(T).addScaledVector(depth, 20);
    const direction = normal
      .addScaledVector(lateral, 1.25)
      .addScaledVector(depth, -0.25);
    placeCamera(
      focus,
      direction,
      depth.clone().negate(),
      Math.max(size * 1.8, 620),
    );
  }
}
function frameCamera() {
  applyView(viewMode);
}
function drawPath() {
  if (!scene3 || !episode) return;
  clear(groups.path);
  const poses = episode.states.map((s) => s.pose_world_T),
    i = stateIndex;
  groups.path.add(thin(poses, "#557780", 0.22));
  if (i > 0) groups.path.add(tube(poses.slice(0, i + 1), "#356575", 0.7));
  groups.path.add(ball(vec(poses[0]), "#356575", 2, 0.8));
  const end = arrivalStep(episode);
  if (end != null) {
    const k = episode.states.findIndex((s) => s.state_index === end);
    if (k >= 0) groups.path.add(ball(vec(poses[k]), "#387957", 2.8));
  }
  drawProbe();
}
function drawGoalFans() {
  if (!scene3 || !sceneData || !episode) return;
  clear(groups.goalFans);
  const near = episode.states[stateIndex].goal_offset?.goal_id;
  sceneData.goal_views.forEach((g) => {
    if (!g.pose_world_T) return;
    if (g.goal_id !== near) return;
    const carrier = new THREE.Group();
    setPose(carrier, g.pose_world_T);
    carrier.add(makeFan("#7a7a8d", 0, 0.55));
    groups.goalFans.add(carrier);
  });
}
function drawProbe() {
  if (!scene3 || !episode) return;
  clear(groups.probe);
  drawGoalFans();
  const st = episode.states[stateIndex];
  groups.probe.add(
    probeAt(
      st.pose_world_T,
      "#496b78",
      0.04,
      slice.state === st.state_index ? slice.texture : null,
    ),
  );
  if (
    predicted &&
    detailsOpen() &&
    groups.plans.visible &&
    predicted.pose_world_T
  )
    groups.probe.add(
      probeAt(predicted.pose_world_T, "#a47942", 0.025, null, true),
    );
  dirty = true;
}
function drawPlans() {
  updateForecastStatus();
  if (!scene3) return;
  clear(groups.plans);
  $("stage").dataset.predictionBranches = "0";
  if (!plan || !episode) {
    dirty = true;
    return;
  }
  const origin = episode.states.find((s) => s.state_index === plan.state_index);
  if (!origin) {
    dirty = true;
    return;
  }
  const chosen = plan.selected_index,
    inspect = detailsOpen() ? branch - 1 : null,
    limit = Number($("forecastHorizon").value);
  let count = 0;
  traces.forEach((row, i) => {
    const saved = row.pose_world_T || [],
      poses = limit ? saved.slice(0, limit) : saved;
    if (!poses.length) return;
    const path = [origin.pose_world_T, ...poses],
      color = i === chosen ? C.plan : i === inspect ? "#426f89" : "#7f98a8";
    if (i === chosen) groups.plans.add(tube(path, color, 0.55));
    else if (i === inspect) groups.plans.add(tube(path, color, 0.4, 0.85));
    else groups.plans.add(thin(path, color, 0.65));
    groups.plans.add(
      ball(vec(poses[poses.length - 1]), color, i === chosen ? 1.6 : 1.1, 0.85),
    );
    count++;
  });
  $("stage").dataset.predictionBranches = String(count);
  dirty = true;
}
function updateForecastStatus() {
  const show = $("togglePlans").classList.contains("on"),
    count = traces.filter((row) => row.pose_world_T?.length).length,
    total = plan?.candidates.length || 0;
  $("forecastControls").hidden = !show;
  $("forecastStatus").hidden = !show;
  $("legendPlan").hidden = !show || !count;
  $("legendCandidates").hidden = !show || !count;
  $("inspectForecast").disabled = !plan || tracesLoading;
  $("forecastHorizon").disabled = !count;
  $("stage").dataset.predictionState = String(plan?.state_index ?? "");
  let text;
  if (!plan)
    text = episode?.placeholder
      ? "Predictions appear after planning"
      : "No predictions at this step";
  else if (tracesLoading)
    text = "Loading predictions from step " + plan.state_index + "…";
  else if (!nav().save_traces || (traces.length && traces.every((r) => r.error)))
    text = "Predictions unavailable · no saved trajectories";
  else {
    text =
      "Prediction from step " + plan.state_index +
      " · " + count + "/" + total + " trajectories";
    if (plan.selected_index != null)
      text += " · B" + (plan.selected_index + 1) + " selected";
    if (traces.some((r) => r.error)) text += " · some traces unavailable";
  }
  $("forecastStatus").textContent = text;
}

/* ---------- data flow ---------- */
function updateRunInfo() {
  const n = nav(),
    rows = run.episodes.filter(
      (r) => !["RUNNING", "STOPPED", "INTERRUPTED"].includes(r.terminal_status),
    ),
    arrived = rows.filter((r) => r.success).length;
  $("runInfo").innerHTML = "";
  const b = document.createElement("b");
  b.textContent = arrived + " / " + rows.length;
  $("runInfo").append(
    b,
    " arrived · by " + (n.arrival === "stop" ? "STOP rule" : "full SG"),
  );
}
async function loadRun() {
  [run, live] = await Promise.all([
    api("/api/run"),
    api("/api/live").catch(() => null),
  ]);
  const n = nav(),
    strict =
      !legacy() && n.no_match_fallback === "none" && n.arrival === "full_sg";
  const organ = run.organ[0].toUpperCase() + run.organ.slice(1);
  $("pageTitle").textContent =
    organ +
    " · " +
    (n.mode === "legacy" ? "Legacy" : "Hybrid") +
    (strict ? " (paper-strict)" : "") +
    (live ? " · Live" : "");
  $("liveBar").hidden = !live;
  $("catalogScope").textContent = live
    ? live.start_catalog === "curated" ? "Curated demos · " : "All test starts · "
    : "Recorded run · ";
  if (live) {
    liveStatus = live;
    liveVersion = live.version;
    renderLive();
    setInterval(handle(pollLive), 400);
  }
  const rows = run.episodes;
  updateRunInfo();
  const th = document.querySelectorAll("thead th");
  th[2].textContent = legacy() ? "Pred. STOP (diag.)" : "First match";
  th[3].textContent = legacy() ? "Path length (mm)" : "Travel to match (mm)";
  th[4].textContent = legacy()
    ? "Consensus score (mm)"
    : "Min SG distance (× τ)";
  $("selectionNote").textContent = legacy()
    ? "The legacy consensus planner picks the branch whose first 60 predicted positions agree most with the others."
    : "Branches with an imagined goal match are ranked by predicted travel to the match. " +
      (n.no_match_fallback === "closest_graph"
        ? "If none matches, the branch with the closest imagined SG is taken."
        : "If none matches, no action is taken.");
  $("ruleNote").textContent =
    "Arrival: " +
    (n.arrival === "stop"
      ? "STOP rule, " +
        persistence() +
        " consecutive observed frames (target organ only)."
      : "full-SG criterion, one observed frame (all organs).") +
    (tau() ? " τ = " + fmt(tau(), 5) + "." : "") +
    " Goal-view markers are for display; planning does not use goal poses.";
  const cases = live
      ? Object.keys(live.starts)
      : [...new Set(rows.map((r) => r.case))],
    previous = $("caseSelect").value;
  $("caseSelect").replaceChildren(...cases.map((c) => option(c, c)));
  for (const c of [previous, pending.case])
    if (cases.includes(c)) $("caseSelect").value = c;
  delete pending.case;
  if (cases.length) await loadCase();
  else
    message("No completed episode yet. Reload after the experiment saves one.");
}
function fillStarts() {
  const caseId = $("caseSelect").value,
    previous = $("startSelect").value,
    done = new Map(
      run.episodes.filter((r) => r.case === caseId).map((r) => [r.start_id, r]),
    );
  const mark = (r) =>
    r.terminal_status === "RUNNING"
      ? "  …"
      : arrivalStep(r) != null
        ? "  ✓ " + arrivalStep(r)
        : "  —";
  const rows = live
    ? (live.starts[caseId] || []).map((s) => {
        const r = done.get(s.start_id),
          j = liveStatus?.job || {},
          now =
            liveStatus?.busy && j.case === caseId && j.start_id === s.start_id;
        return option(
          s.start_id,
          String(s.ordinal).padStart(3, "0") +
            (now ? "  ● running" : r ? mark(r) : ""),
        );
      })
    : [...done.values()].map((r) =>
        option(r.start_id, r.start_id.split("_").slice(-1)[0] + mark(r)),
      );
  $("startSelect").replaceChildren(...rows);
  for (const s of [previous, pending.start])
    if (rows.some((o) => o.value === s)) $("startSelect").value = s;
  delete pending.start;
}
async function loadCase() {
  const token = ++caseToken;
  episodeToken++;
  observeToken++;
  planToken++;
  frameToken++;
  sliceToken++;
  stopPlay();
  const caseId = $("caseSelect").value;
  fillStarts();
  const [goals, sceneJson] = await Promise.all([
    api("/api/goals/" + encodeURIComponent(caseId)),
    api("/api/scene/" + encodeURIComponent(caseId)).catch((e) => {
      console.warn(e);
      return null;
    }),
  ]);
  if (token !== caseToken) return;
  goalRows = goals.goals;
  $("goalSelect").replaceChildren(
    ...goalRows.map((g) =>
      option(
        g.goal_id,
        g.goal_id.replace(/^manual_/, "") +
          (g.matching_goal === false ? " (cond.)" : ""),
      ),
    ),
  );
  showGoal();
  sceneData = sceneJson;
  if (!sceneData)
    message(
      "3D anatomy is unavailable for this case. The timeline and scene graphs are still available.",
    );
  void drawBody();
  traceCache.clear();
  await loadEpisode(true);
}
/* A start that has not been run yet (live mode): its pose only, without observations. */
function placeholder() {
  const s = (live?.starts[$("caseSelect").value] || []).find(
    (r) => r.start_id === $("startSelect").value,
  );
  if (!s) throw Error("Unknown start");
  return {
    placeholder: true,
    case: $("caseSelect").value,
    start_id: s.start_id,
    executed_steps: 0,
    planning_steps: 0,
    actual_path_length_mm: 0,
    terminal_status: "NOT_RUN",
    planning: [],
    states: [
      {
        state_index: 0,
        pose_world_T: s.pose_world_T,
        graph: null,
        goal_match: { matched: false },
        criteria: null,
        goal_offset: null,
      },
    ],
    timeline: {
      state_index: [0],
      full_sg_ratio: [null],
      full_sg_pass: [null],
      stop_count: [null],
      stop_frame_pass: [null],
      goal_distance_mm: [null],
    },
  };
}
function updateOverlay() {
  const data = episode,
    status = $("episodeStatus");
  if (data.placeholder) {
    status.textContent = "Ready";
    status.className = "big";
    $("episodeInfo").textContent =
      "Start " + data.start_id.split("_").pop() + " · press Run";
    $("stepMax").textContent = "0";
    return;
  }
  const running = data.terminal_status === "RUNNING",
    step = arrivalStep(data);
  status.textContent = running
    ? "Navigating · step " + data.executed_steps
    : step != null
      ? "Episode arrived · step " + step
      : "Episode not arrived";
  status.className = "big" + (running ? " live" : step != null ? " ok" : "");
  const gd = data.timeline.goal_distance_mm || [],
    endIndex =
      step != null
        ? Math.max(
            0,
            data.states.findIndex((s) => s.state_index === step),
          )
        : gd.length - 1;
  const approach =
    Number.isFinite(gd[0]) && Number.isFinite(gd[endIndex])
      ? " · goal " + fmt(gd[0], 0) + " → " + fmt(gd[endIndex], 0) + " mm"
      : "";
  $("episodeInfo").textContent =
    data.executed_steps +
    " steps · " +
    fmt(data.actual_path_length_mm, 0) +
    " mm travelled" +
    approach +
    (step == null && !running
      ? " · " + data.terminal_status.toLowerCase().replaceAll("_", " ")
      : "");
  $("stepMax").textContent = data.states[data.states.length - 1].state_index;
}
async function loadEpisode(recenter = false) {
  const token = ++episodeToken;
  observeToken++;
  planToken++;
  frameToken++;
  sliceToken++;
  stopPlay();
  message("");
  let data;
  try {
    data = await api(endpoint("episode"));
  } catch (e) {
    if (token !== episodeToken) return;
    if (!live) throw e;
    data = placeholder();
  }
  if (token !== episodeToken) return;
  episode = data;
  plan = null;
  traces = [];
  predicted = null;
  updateOverlay();
  renderLive();
  // A navigation in progress opens at its newest state, so the view follows it.
  const wanted =
    pending.state === undefined
      ? data.terminal_status === "RUNNING"
        ? data.states.length - 1
        : 0
      : Math.max(
          0,
          data.states.findIndex((s) => s.state_index === Number(pending.state)),
        );
  delete pending.state;
  if (["3d", "front", "side", "plane"].includes(pending.view))
    viewMode = pending.view;
  delete pending.view;
  // Camera framing reads the active state, which may exceed the new episode's length.
  stateIndex = wanted;
  if (recenter || !controls?.target.lengthSq()) frameCamera();
  await setState(wanted, true);
}
async function setState(index, immediate = false) {
  if (!episode) return;
  stateIndex = Math.max(0, Math.min(episode.states.length - 1, index));
  const state = episode.states[stateIndex],
    token = ++observeToken;
  const observedURL = endpoint("observed", "/" + state.state_index);
  frameToken++;
  const crit = state.criteria || {
      matched: state.goal_match.matched,
      full_sg: null,
      stop_rule: null,
    },
    parts = [];
  if (crit.stop_rule)
    parts.push(
      "STOP " +
        crit.stop_rule.persistence_count +
        "/" +
        crit.stop_rule.persistence,
    );
  if (crit.full_sg)
    parts.push(
      "d/τ " +
        fmt(crit.full_sg.ratio, 2) +
        (crit.full_sg.target_visible === false ? " · target hidden" : ""),
    );
  const off = state.goal_offset;
  $("goalOffset").replaceChildren(
    off ? fmt(off.translation_mm, 1) + " mm" : "—",
  );
  if (off) {
    const s = document.createElement("small");
    s.textContent = fmt(off.rotation_deg, 0) + "°";
    $("goalOffset").append(s);
  }
  $("criteria").textContent = parts.join("  ·  ") || "—";
  $("arrivedTag").textContent = crit.matched ? "Arrived" : "";
  $("arrivedTag").className = crit.matched ? "ok" : "";
  renderMetrics(state, crit);
  $("stateRange").max = episode.states.length - 1;
  $("stateRange").value = stateIndex;
  $("jumpArrival").disabled = arrivalStep(episode) == null;
  $("stepNow").textContent = state.state_index;
  drawGraph("observed", state.graph);
  drawTimeline();
  drawPath();
  if (viewMode === "plane") applyView("plane");
  history.replaceState(
    null,
    "",
    "#" +
      new URLSearchParams({
        case: $("caseSelect").value,
        start: $("startSelect").value,
        state: String(state.state_index),
        view: viewMode,
      }),
  );
  if (episode.placeholder) {
    $("imageEmpty").hidden = false;
    $("imageEmpty").textContent = "Run navigation to see the CT observation";
    clearTimeout(imageTimer);
    $("ctImage").removeAttribute("src");
    $("labelImage").removeAttribute("src");
    slice.state = null;
    plan = null;
    traces = [];
    tracesLoading = false;
    planToken++;
    drawPlans();
    renderPlanning();
    drawProbe();
    return;
  }
  $("criteria").classList.add("loading");
  $("imageState").textContent = "Loading step " + state.state_index + "…";
  $("ctImage").style.opacity = ".35";
  $("labelImage").style.visibility = "hidden";
  slice.state = null;
  drawProbe();
  // Never leave an earlier state's futures on screen while the slider is moving.
  const planPromise = syncPlan(state.state_index, immediate ? 0 : 120).catch((e) => {
    if (token === observeToken) message("Prediction loading: " + e.message);
  });
  // Debounce expensive CT rendering while scrubbing.
  await new Promise((r) => setTimeout(r, immediate ? 0 : 120));
  if (token !== observeToken) return;
  try {
    const data = await api(observedURL);
    if (token !== observeToken) return;
    $("imageEmpty").hidden = true;
    $("imageState").textContent = "Executed step " + state.state_index;
    $("ctImage").style.opacity = "1";
    $("labelImage").style.visibility = "";
    $("ctImage").src = data.images.ct;
    $("labelImage").src = data.images.labels;
    updateSlice(data.images, state.state_index).catch(console.warn);
  } catch (e) {
    if (token === observeToken) message("CT rendering: " + e.message);
  } finally {
    if (token === observeToken) $("criteria").classList.remove("loading");
  }
  await planPromise;
}
async function syncPlan(stateId, delay = 0) {
  // Use the latest plan at or before this observation, including intermediate
  // Execute-5/10 states and the terminal state. The overlay states its origin.
  const row = episode.planning.reduce(
    (latest, p) =>
      p.state_index <= stateId && (!latest || p.state_index > latest.state_index)
        ? p
        : latest,
    null,
  );
  if (row === plan && traces.length && !traces.some((r) => r.error)) {
    if (detailsOpen() && !predicted) await loadBranch();
    return;
  }
  plan = row;
  traces = [];
  tracesLoading = !!plan && nav().save_traces;
  predicted = null;
  frameToken++;
  const token = ++planToken;
  drawPlans();
  renderPlanning();
  showNoPrediction(plan ? "Loading branch predictions…" : "No plan at this step.");
  if (!plan) {
    return;
  }
  branch = plan.selected_index === null ? 1 : plan.selected_index + 1;
  if (!nav().save_traces) {
    traces = plan.candidates.map((s, i) => ({
      branch_id: i + 1,
      frame_count: 0,
      summary: s,
      error: "Candidate traces were not saved for this run (--no-traces).",
    }));
  } else {
    if (delay) await new Promise((resolve) => setTimeout(resolve, delay));
    if (token !== planToken) return;
    const key =
      episode.case + "/" + episode.start_id + "/" + plan.planning_step;
    if (!traceCache.has(key))
      traceCache.set(
        key,
        api(endpoint("trajectories", "/" + plan.planning_step))
          .then((data) => data.candidates)
          .catch((error) => {
            traceCache.delete(key);
            throw error;
          }),
      );
    const rows = await traceCache.get(key);
    if (token !== planToken) return;
    traces = rows;
    if (live && rows.some((r) => r.error)) traceCache.delete(key);
  }
  tracesLoading = false;
  if (traceCache.size > 40) traceCache.delete(traceCache.keys().next().value);
  drawPlans();
  renderPlanning();
  if (detailsOpen()) await loadBranch();
  else predicted = null;
}

function renderMetrics(state, criteria) {
  const stop = criteria.stop_rule,
    full = criteria.full_sg,
    off = state.goal_offset,
    n = nav();
  $("stopMetricLabel").textContent =
    "OBSERVED STOP · " +
    (n.arrival === "stop" ? "ARRIVAL CRITERION" : "REFERENCE");
  $("sgMetricLabel").textContent =
    "FULL SCENE GRAPH · " +
    (n.arrival === "full_sg" ? "ARRIVAL CRITERION" : "REFERENCE");
  $("stopValue").textContent = stop
    ? Math.min(stop.persistence_count, stop.persistence) +
      " / " +
      stop.persistence
    : "—";
  $("stopHint").textContent = stop
    ? stop.matched
      ? "Target appearance sustained · STOP reached"
      : stop.single_frame_condition
        ? "Current frame passes · building streak"
        : "Current frame does not pass"
    : "Three consecutive observed frames";
  $("stopDots").replaceChildren(
    ...Array.from({ length: persistence() }, (_, i) => {
      const dot = document.createElement("i");
      dot.className = stop && i < stop.persistence_count ? "on" : "";
      return dot;
    }),
  );
  $("stopValue")
    .closest(".metric-card")
    .classList.toggle("passed", !!stop?.matched);
  $("sgValue").textContent = fmt(full?.ratio, 2);
  $("sgHint").textContent = full
    ? full.matched
      ? "Full graph matches the goal"
      : full.target_visible === false
        ? "Target organ is not visible"
        : "Full graph has not matched"
    : "Waiting for an observed SG";
  $("sgValue")
    .closest(".metric-card")
    .classList.toggle("passed", !!full?.matched);
  $("distanceValue").textContent = fmt(off?.translation_mm, 1);
  $("angleValue").textContent = off
    ? fmt(off.rotation_deg, 1) + "° orientation difference"
    : "Pose distance is not the STOP rule";
  $("executedValue").textContent = state.state_index;
  $("executedUnit").textContent = "/ " + episode.executed_steps + " steps";
  const row = episode.planning.find((p) => p.state_index === state.state_index);
  $("selectionValue").textContent = row
    ? REASONS[row.selection_reason] || "Consensus branch selection"
    : episode.placeholder
      ? "Ready to run"
      : state.state_index === episode.executed_steps
        ? "End of saved trajectory"
        : "Actual CT feedback";
}

/* ---------- planning details ---------- */
function renderPlanning() {
  $("branches").replaceChildren();
  $("candidateRows").replaceChildren();
  if (!plan) {
    $("planInfo").textContent = "No plan at this step";
    return;
  }
  $("planInfo").textContent =
    "Plan at step " +
    plan.state_index +
    " · " +
    (REASONS[plan.selection_reason] || plan.selection_reason);
  plan.candidates.forEach((row, i) => {
    const pick = handle(async () => {
      branch = i + 1;
      renderPlanning();
      drawPlans();
      await loadBranch();
    });
    const b = document.createElement("button");
    b.textContent = "B" + (i + 1);
    b.className =
      (i + 1 === branch ? "active " : "") + (row.selected ? "selected" : "");
    b.onclick = pick;
    $("branches").append(b);
    const hit = legacy() ? row.diagnostic_stop_frame : row.first_match_frame,
      path = legacy()
        ? row.predicted_translation_path_length_mm
        : row.path_length_to_goal_mm,
      score = legacy() ? row.selection_score_mm : row.best_graph_distance;
    const scoreText = legacy()
      ? fmt(score, 5)
      : Number.isFinite(score)
        ? fmt(score, 4) + (tau() ? " (" + fmt(score / tau(), 2) + "×)" : "")
        : "—";
    const hitText =
      hit != null
        ? String(hit)
        : !legacy() && row.best_graph_frame != null
          ? "— (closest @" + row.best_graph_frame + ")"
          : "—";
    const tr = document.createElement("tr");
    tr.tabIndex = 0;
    tr.onkeydown = (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        pick();
      }
    };
    tr.className =
      (row.selected ? "selected " : "") + (i + 1 === branch ? "focused" : "");
    tr.onclick = pick;
    for (const v of [
      "B" + (i + 1) + (row.selected ? " · selected" : ""),
      row.candidate_execution_valid ? "yes" : "no",
      hitText,
      fmt(path, 2),
      scoreText,
      row.imagination_status || "—",
    ]) {
      const td = document.createElement("td");
      td.textContent = v;
      tr.append(td);
    }
    $("candidateRows").append(tr);
  });
}
function showNoPrediction(reason) {
  $("frameRange").disabled = true;
  $("frameLabel").textContent = "—";
  $("predictionMeta").textContent = reason;
  predicted = null;
  drawGraph("predicted", null);
  $("predictedMetric").textContent = "—";
  values("predictionComponents", null);
  drawDistance();
  drawProbe();
}
async function loadBranch() {
  let row = traces[branch - 1];
  if (!row || !row.frame_count) {
    showNoPrediction(
      row && row.error
        ? row.error
        : "This branch has no valid predicted states.",
    );
    return;
  }
  if (!row.distance) {
    const token = ++frameToken;
    showNoPrediction("Loading branch details…");
    try {
      const details = await api(
        endpoint("candidate", "/" + plan.planning_step + "/" + branch),
      );
      if (token !== frameToken) return;
      row = traces[branch - 1] = details;
    } catch (error) {
      if (token === frameToken) showNoPrediction(error.message);
      return;
    }
  }
  $("frameRange").disabled = false;
  $("frameRange").max = row.frame_count;
  $("frameRange").value = legacy()
    ? row.diagnostic_stop_frame || 1
    : row.first_match_frame || row.summary.best_graph_frame || 1;
  await loadPredicted();
}
async function loadPredicted() {
  const row = traces[branch - 1];
  if (!row || !row.frame_count || !plan) return;
  const token = ++frameToken,
    frame = Number($("frameRange").value);
  $("frameLabel").textContent = frame + " / " + row.frame_count;
  const result = await api(
    endpoint(
      "predicted",
      "/" + plan.planning_step + "/" + branch + "/" + frame,
    ),
  );
  if (token !== frameToken) return;
  predicted = { ...result, pose_world_T: (row.pose_world_T || [])[frame - 1] };
  // Inspecting a later predicted frame expands the visible horizon to include it.
  const limit = Number($("forecastHorizon").value);
  if (limit && frame > limit) {
    $("forecastHorizon").value = "0";
    drawPlans();
  }
  drawGraph("predicted", result.graph);
  if (legacy()) {
    const info = result.target_diagnostics || {};
    $("predictedMetric").className = "metric num";
    $("predictedMetric").textContent =
      "p(target) " + fmt(info.presence_probability, 3) + " · diagnostic";
    $("predictionMeta").textContent =
      "Branch " +
      branch +
      (row.summary.selected ? " · selected by consensus" : "");
    values("predictionComponents", {
      "target probability": fmt(info.presence_probability, 4),
      "area ratio": fmt(info.area_ratio, 4),
    });
  } else {
    const m = result.goal_match;
    $("predictedMetric").className = "metric num" + (m.matched ? " good" : "");
    $("predictedMetric").textContent =
      "d " +
      fmt(m.best_distance, 4) +
      (tau() ? " · " + fmt(m.best_distance / tau(), 2) + "× τ" : "") +
      (m.matched ? " · matched" : "");
    $("predictionMeta").textContent =
      "Branch " +
      branch +
      (row.summary.selected ? " · selected" : "") +
      " · closest goal " +
      (m.closest_goal_id || "—");
    const chosen = (m.goal_diagnostics || []).find(
      (g) => g.goal_id === m.closest_goal_id,
    );
    values(
      "predictionComponents",
      chosen
        ? Object.fromEntries(
            Object.entries(chosen.components || {}).map(([k, v]) => [
              k,
              fmt(v, 3),
            ]),
          )
        : null,
    );
  }
  drawDistance();
  drawProbe();
}

/* ---------- 2D drawings ---------- */
function canvasContext(id) {
  const c = $(id),
    r = devicePixelRatio || 1,
    w = c.clientWidth,
    h = c.clientHeight;
  c.width = Math.round(w * r);
  c.height = Math.round(h * r);
  const ctx = c.getContext("2d");
  ctx.scale(r, r);
  return [ctx, w, h];
}
const timelineX = (i, n, w) => 8 + ((w - 16) * i) / Math.max(1, n - 1);
function drawTimeline() {
  const [ctx, w, h] = canvasContext("arrivalPlot");
  if (!episode?.timeline || !w) return;
  const t = episode.timeline,
    n = t.state_index.length,
    mode = $("timelineMetric").value,
    p = persistence(),
    top = 12,
    bottom = h - 16,
    x = (i) => timelineX(i, n, w);
  const raw =
    mode === "stop"
      ? t.stop_count
      : mode === "sg"
        ? t.full_sg_ratio
        : t.goal_distance_mm || [];
  const series = raw.map((v) => (v == null ? NaN : +v)),
    finite = series.filter(Number.isFinite),
    ref = mode === "stop" ? p : mode === "sg" ? 1 : 10,
    max = Math.max(ref * 1.5, ...finite),
    y = (v) => bottom - ((bottom - top) * Math.min(v, max)) / max;
  $("chartCaption").textContent =
    mode === "distance"
      ? "Dashed line: 10 mm reference · evaluation only"
      : mode === "sg"
        ? "Dashed line: match threshold · target must be visible"
        : "Dashed line: " + p + " consecutive observed frames";
  ctx.fillStyle = C.band;
  ctx.fillRect(
    8,
    mode === "stop" ? top : y(ref),
    w - 16,
    mode === "stop" ? y(ref) - top : bottom - y(ref),
  );
  ctx.strokeStyle = "#b3c6cf";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(8, y(ref));
  ctx.lineTo(w - 8, y(ref));
  ctx.stroke();
  ctx.setLineDash([]);
  if (finite.length) {
    ctx.strokeStyle = mode === "stop" ? C.ok : C.accent;
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.beginPath();
    let open = false;
    series.forEach((v, i) => {
      if (!Number.isFinite(v)) {
        open = false;
        return;
      }
      open ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v));
      open = true;
    });
    ctx.stroke();
  } else {
    ctx.fillStyle = C.muted;
    ctx.font = "11px system-ui";
    ctx.fillText(
      "This metric is not available for this state sequence.",
      12,
      h / 2,
    );
  }
  ctx.fillStyle = C.muted;
  ctx.font = "10px system-ui";
  ctx.textAlign = "right";
  ctx.fillText(
    fmt(max, mode === "stop" ? 0 : 1) +
      (mode === "distance" ? " mm" : mode === "sg" ? "×" : ""),
    w - 10,
    10,
  );
  ctx.textAlign = "left";
  if (mode !== "stop") {
    const bw = Math.max(2, ((w - 16) / Math.max(1, n)) * 0.6);
    t.stop_count.forEach((c, i) => {
      if (!c) return;
      ctx.fillStyle = c >= p ? C.ok : "#bdd1cd";
      const hh = (7 * Math.min(c, p)) / p;
      ctx.fillRect(x(i) - bw / 2, h - 1 - hh, bw, hh);
    });
  }
  const end = arrivalStep(episode),
    endIndex = t.state_index.indexOf(end);
  if (end != null && endIndex >= 0) {
    ctx.fillStyle = C.ok;
    ctx.beginPath();
    ctx.arc(
      x(endIndex),
      Number.isFinite(series[endIndex]) ? y(series[endIndex]) : top,
      4,
      0,
      Math.PI * 2,
    );
    ctx.fill();
  }
  ctx.strokeStyle = C.cursor;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x(stateIndex), top - 5);
  ctx.lineTo(x(stateIndex), h - 1);
  ctx.stroke();
  const value = series[stateIndex];
  if (Number.isFinite(value)) {
    ctx.fillStyle = C.accent;
    ctx.beginPath();
    ctx.arc(x(stateIndex), y(value), 3, 0, Math.PI * 2);
    ctx.fill();
  }
}
function drawDistance() {
  const [ctx, w, h] = canvasContext("distancePlot"),
    row = traces[branch - 1];
  if (!row || !row.frame_count || !w) return;
  const series = legacy() ? row.target_probability : row.distance;
  if (!series || !series.length) return;
  const limit = legacy() ? 0.5 : run.calibration.threshold,
    max = legacy()
      ? 1
      : Math.max(limit * 1.5, ...series.filter(Number.isFinite)),
    left = 34,
    right = w - 8,
    top = 8,
    bottom = h - 16,
    x = (i) => left + ((right - left) * i) / Math.max(1, series.length - 1),
    y = (v) => bottom - ((bottom - top) * v) / Math.max(max, 1e-8);
  ctx.fillStyle = C.band;
  ctx.fillRect(left, y(limit), right - left, bottom - y(limit));
  ctx.strokeStyle = C.accent;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  let open = false;
  series.forEach((v, i) => {
    if (!Number.isFinite(v)) {
      open = false;
      return;
    }
    open ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v));
    open = true;
  });
  ctx.stroke();
  const f = Number($("frameRange").value) - 1;
  ctx.strokeStyle = C.cursor;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x(f), top);
  ctx.lineTo(x(f), bottom);
  ctx.stroke();
  ctx.fillStyle = C.muted;
  ctx.font = "10px system-ui";
  ctx.fillText(fmt(max, 2), 2, top + 6);
  ctx.fillText(legacy() ? "p 0.5" : "τ", left - 14, y(limit) + 3);
  ctx.fillText("1", left, h - 3);
  ctx.fillText(String(series.length), right - 18, h - 3);
}
function svg(tag, attrs, text) {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
}
function drawGraph(prefix, graph) {
  const el = $(prefix + "Graph");
  el.replaceChildren();
  if (!graph || !graph.nodes.length) {
    {
      const vb = el.viewBox.baseVal;
      el.append(
        svg(
          "text",
          {
            x: vb.width / 2,
            y: vb.height / 2,
            "text-anchor": "middle",
            fill: "#aaa",
            "font-size": 12,
          },
          "No scene graph",
        ),
      );
    }
    return;
  }
  const vb = el.viewBox.baseVal,
    W = vb.width,
    H = vb.height,
    small = W < 300,
    pad = small ? 22 : 40,
    fs = small ? 11 : 14,
    r = small ? 6 : 8;
  const pos = {};
  for (const n of graph.nodes) {
    const p = n.centroid_norm;
    pos[n.node_id] = [
      pad + (W - 2 * pad) * Math.max(0, Math.min(1, p[0])),
      pad + 8 + (H - 2 * pad - 8) * Math.max(0, Math.min(1, p[1])),
    ];
  }
  // Spread crowded nodes for readable labels; SG values remain unchanged.
  const ids = Object.keys(pos);
  for (let round = 0; round < 35; round++) {
    for (let i = 0; i < ids.length; i++)
      for (let j = i + 1; j < ids.length; j++) {
        const a = pos[ids[i]],
          b = pos[ids[j]];
        let dx = b[0] - a[0],
          dy = b[1] - a[1];
        if (Math.hypot(dx, dy) < 0.01) {
          dx = i % 2 ? 1 : -1;
          dy = 1;
        }
        const d = Math.hypot(dx, dy),
          gap = 39;
        if (d < gap) {
          const shift = ((gap - d) * 0.35) / d;
          a[0] -= dx * shift;
          a[1] -= dy * shift;
          b[0] += dx * shift;
          b[1] += dy * shift;
        }
      }
    for (const point of Object.values(pos)) {
      point[0] = Math.max(32, Math.min(W - 32, point[0]));
      point[1] = Math.max(30, Math.min(H - 16, point[1]));
    }
  }
  const defs = svg("defs", {}),
    marker = svg("marker", {
      id: prefix + "-arrow",
      viewBox: "0 0 10 10",
      refX: 9,
      refY: 5,
      markerWidth: 5,
      markerHeight: 5,
      orient: "auto-start-reverse",
    });
  marker.append(svg("path", { d: "M 0 0 L 10 5 L 0 10 z", fill: "#8ea5b2" }));
  defs.append(marker);
  el.append(defs);
  for (const e of graph.triplets) {
    if (!pos[e.subject] || !pos[e.object]) continue;
    const a = pos[e.subject],
      b = pos[e.object],
      dx = b[0] - a[0],
      dy = b[1] - a[1],
      length = Math.hypot(dx, dy) || 1,
      attrs = {
        x1: a[0] + (dx * r) / length,
        y1: a[1] + (dy * r) / length,
        x2: b[0] - (dx * (r + 2)) / length,
        y2: b[1] - (dy * (r + 2)) / length,
        stroke: "#9fb4bf",
        "stroke-width": 1.1,
      };
    if (e.predicate === "is left of")
      attrs["marker-end"] = "url(#" + prefix + "-arrow)";
    if (e.predicate === "is superficial to") attrs["stroke-dasharray"] = "2 3";
    const line = svg("line", attrs);
    line.append(
      svg("title", {}, e.subject + " " + e.predicate + " " + e.object),
    );
    el.append(line);
  }
  for (const n of graph.nodes) {
    const [px, py] = pos[n.node_id];
    el.append(
      svg("circle", {
        cx: px,
        cy: py,
        r,
        fill: SG_COLORS[n.label] || "#8e96a6",
      }),
    );
    const t = svg(
      "text",
      {
        x: px,
        y: py - r - 4,
        "text-anchor": "middle",
        fill: "#3a3936",
        "font-size": fs,
      },
      n.label_name || n.node_id,
    );
    t.append(svg("title", {}, "area " + fmt(n.area_ratio, 4)));
    el.append(t);
  }
}
function showGoal() {
  const g = goalRows.find((r) => r.goal_id === $("goalSelect").value);
  drawGraph("goal", g ? g.graph : null);
  $("goalRole").textContent = g?.goal_role || "";
}

/* ---------- live navigation ---------- */
const selected = (j) =>
  j &&
  j.case === $("caseSelect").value &&
  j.start_id === $("startSelect").value;
function renderLive() {
  if (!live || !liveStatus) return;
  const s = liveStatus,
    j = s.job || {},
    btn = $("runButton"),
    ord = String(j.start_id || "")
      .split("_")
      .pop();
  btn.textContent = s.busy
    ? "Stop"
    : episode && !episode.placeholder
      ? "Run again"
      : "Run";
  btn.className = "run" + (s.busy ? " stop" : "");
  let text = "";
  if (s.busy)
    text =
      (j.phase === "loading CT"
        ? "Loading CT"
        : j.phase === "running"
          ? "Step " + (j.executed || 0)
          : "Starting") +
      " · " +
      j.case +
      " / " +
      ord;
  else if (j.phase === "done")
    text =
      j.case +
      " / " +
      ord +
      " · " +
      (j.success
        ? "arrived"
        : String(j.terminal_status).toLowerCase().replaceAll("_", " ")) +
      " in " +
      j.executed +
      " steps · " +
      j.seconds +
      " s";
  else if (j.phase === "error") text = "Error · " + j.error;
  const el = $("liveState");
  el.textContent = text;
  el.title = text + (s.busy && !selected(j) ? " — click to show" : "");
  el.className = "live-state num" + (s.busy ? " on" : "");
}
async function refreshEpisode() {
  let data;
  try {
    data = await api(endpoint("episode"));
  } catch (e) {
    return;
  }
  const fresh = !episode || episode.placeholder,
    follow = fresh || stateIndex >= episode.states.length - 1;
  episode = data;
  if (fresh) {
    plan = null;
    traces = [];
  }
  updateOverlay();
  renderLive();
  if (follow) await setState(episode.states.length - 1, true);
  else {
    drawTimeline();
    drawPath();
  }
}
async function pollLive() {
  if (polling) return;
  polling = true;
  try {
    const s = await api("/api/live"),
      wasBusy = !!liveStatus?.busy;
    if (s.version === liveVersion) return;
    liveStatus = s;
    liveVersion = s.version;
    renderLive();
    const j = s.job || {};
    if (selected(j) && j.phase !== "starting" && j.phase !== "loading CT")
      await refreshEpisode();
    if (wasBusy !== s.busy) {
      run = await api("/api/run");
      updateRunInfo();
      fillStarts();
    }
  } finally {
    polling = false;
  }
}
async function startRun() {
  if (liveStatus?.busy) {
    await fetch("/api/live/stop", { method: "POST" });
    return;
  }
  stopPlay();
  traceCache.clear();
  const r = await fetch("/api/live/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      case: $("caseSelect").value,
      start_id: $("startSelect").value,
    }),
  });
  const d = await r.json();
  if (!r.ok) throw Error(d.error || "Could not start");
  message("");
  episode = placeholder();
  plan = null;
  traces = [];
  predicted = null;
  updateOverlay();
  await setState(0, true);
  await pollLive();
}
async function showRunning() {
  const j = liveStatus?.job;
  if (!liveStatus?.busy || selected(j)) return;
  pending.start = j.start_id;
  if ($("caseSelect").value !== j.case) {
    $("caseSelect").value = j.case;
    await loadCase();
  } else {
    fillStarts();
    await loadEpisode();
  }
}

/* ---------- interaction ---------- */
function stopPlay() {
  if (playing) {
    clearInterval(playing);
    playing = null;
  }
  $("playIcon").setAttribute("d", "M0 0l10 6-10 6z");
  $("play").setAttribute("aria-label", "Play");
}
function togglePlay() {
  if (playing) {
    stopPlay();
    return;
  }
  if (!episode) return;
  // Live mode: on a start that has not been run, play starts the navigation.
  if (live && episode.placeholder) {
    if (!liveStatus?.busy) handle(startRun)();
    else message("Another navigation is running; stop it first (top right).");
    return;
  }
  if (stateIndex >= episode.states.length - 1) setState(0);
  $("playIcon").setAttribute("d", "M0 0h3.5v12H0zM6.5 0H10v12H6.5z");
  $("play").setAttribute("aria-label", "Pause");
  playing = setInterval(
    () => {
      if (stateIndex >= episode.states.length - 1) {
        stopPlay();
        return;
      }
      handle(setState)(stateIndex + 1);
    },
    800 / Number($("playSpeed").value),
  );
}
function scrub(event) {
  if (!episode) return;
  const r = $("arrivalPlot").getBoundingClientRect(),
    n = episode.states.length,
    i = Math.round(
      ((event.clientX - r.left - 8) / Math.max(1, r.width - 16)) * (n - 1),
    );
  if (i !== stateIndex) handle(setState)(i);
}
$("arrivalPlot").addEventListener("pointerdown", (e) => {
  stopPlay();
  $("arrivalPlot").setPointerCapture(e.pointerId);
  scrub(e);
});
$("arrivalPlot").addEventListener("pointermove", (e) => {
  if (e.buttons) scrub(e);
});
document.addEventListener("keydown", (e) => {
  const tag = document.activeElement?.tagName || "";
  if (["INPUT", "SELECT", "TEXTAREA"].includes(tag)) return;
  if (e.key === " ") {
    e.preventDefault();
    togglePlay();
    return;
  }
  if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
  e.preventDefault();
  const d = e.key === "ArrowLeft" ? -1 : 1;
  if (e.shiftKey && detailsOpen() && !$("frameRange").disabled) {
    $("frameRange").value = Number($("frameRange").value) + d;
    handle(loadPredicted)();
  } else {
    stopPlay();
    handle(setState)(stateIndex + d);
  }
});
$("play").onclick = togglePlay;
$("playSpeed").onchange = () => {
  if (playing) {
    stopPlay();
    togglePlay();
  }
};
$("stateRange").oninput = handle(() => {
  stopPlay();
  return setState(Number($("stateRange").value));
});
for (const [id, index] of Object.entries({
  firstState: () => 0,
  prevState: () => stateIndex - 1,
  nextState: () => stateIndex + 1,
  lastState: () => episode.states.length - 1,
  jumpArrival: () =>
    episode.states.findIndex((s) => s.state_index === arrivalStep(episode)),
}))
  $(id).onclick = handle(() => {
    if (episode) {
      stopPlay();
      return setState(index(), true);
    }
  });
$("timelineMetric").onchange = drawTimeline;
$("resetView").onclick = frameCamera;
for (const [id, names] of Object.entries({
  togglePlans: ["plans"],
  toggleGoals: ["goals", "goalFans"],
}))
  $(id).onclick = () => {
    const show = !$(id).classList.contains("on");
    $(id).classList.toggle("on", show);
    $(id).setAttribute("aria-pressed", String(show));
    for (const name of names) if (groups[name]) groups[name].visible = show;
    if (id === "togglePlans") {
      updateForecastStatus();
      drawProbe();
    }
    if (id === "toggleGoals") $("legendGoal").hidden = !show;
    dirty = true;
  };
$("forecastHorizon").onchange = () => {
  // Return to trajectories when choosing a horizon shorter than the inspected frame.
  const limit = Number($("forecastHorizon").value);
  if (limit && Number($("frameRange").value) > limit) {
    predicted = null;
    drawProbe();
  }
  drawPlans();
};
$("inspectForecast").onclick = () => {
  $("more").open = true;
  $("more").scrollIntoView({ behavior: "smooth", block: "start" });
};
$("runButton").onclick = handle(startRun);
$("liveState").onclick = handle(showRunning);
document.addEventListener("keydown", (e) => {
  if (
    live &&
    (e.key === "r" || e.key === "R") &&
    !e.ctrlKey &&
    !e.metaKey &&
    !["INPUT", "SELECT", "TEXTAREA"].includes(
      document.activeElement?.tagName || "",
    )
  ) {
    e.preventDefault();
    handle(startRun)();
  }
});
$("caseSelect").onchange = handle(loadCase);
$("startSelect").onchange = handle(() => loadEpisode(true));
$("goalSelect").onchange = showGoal;
$("frameRange").oninput = handle(loadPredicted);
$("toggleLabels").onclick = () => {
  $("view").classList.toggle("labels");
  $("toggleLabels").classList.toggle("on");
  $("toggleLabels").setAttribute(
    "aria-pressed",
    String($("view").classList.contains("labels")),
  );
  composeSlice();
  dirty = true;
};
$("toggleCutaway").onclick = () => {
  const on = !cutawayEnabled();
  $("toggleCutaway").classList.toggle("on", on);
  $("toggleCutaway").setAttribute("aria-pressed", String(on));
  setCutaway();
};
$("toggleSkin").onclick = () => {
  const on = !$("toggleSkin").classList.contains("on");
  $("toggleSkin").classList.toggle("on", on);
  $("toggleSkin").setAttribute("aria-pressed", String(on));
  groups.body?.children.forEach((o) => {
    if (o.userData.label === 13) o.visible = on;
  });
  dirty = true;
};
$("toggleBody").onclick = () => {
  if (!groups.body) return;
  groups.body.visible = !groups.body.visible;
  $("toggleBody").classList.toggle("on", groups.body.visible);
  $("toggleBody").setAttribute("aria-pressed", String(groups.body.visible));
  dirty = true;
};
document.querySelectorAll("#views button").forEach(
  (b) =>
    (b.onclick = () => {
      applyView(b.dataset.view);
      if (episode)
        history.replaceState(
          null,
          "",
          location.hash.replace(/view=[a-z0-9]+/, "view=" + viewMode),
        );
    }),
);
$("more").addEventListener(
  "toggle",
  handle(async () => {
    drawPlans();
    if (detailsOpen()) {
      renderPlanning();
      await loadBranch();
    } else {
      predicted = null;
      drawProbe();
    }
  }),
);
window.addEventListener("resize", () => {
  drawTimeline();
  drawDistance();
});
initStage();
handle(loadRun)();
