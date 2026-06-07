import * as THREE from 'three';
import { HandLandmarker, FilesetResolver } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs';
import { WS_SERVER } from './config.js';

const TARGET_FRAMES = 50;
const RECORD_HZ     = 10;

const ANGLES = [0, 45, 90, 135, 180, 225, 270, 315];

function generatePresets(angles) {
  const map  = new Map();
  const pool = [];
  for (const yaw of angles)
    for (const pitch of angles)
      for (const roll of angles) {
        const p = { yaw, pitch, roll, frames: [] };
        pool.push(p);
        map.set(`${yaw},${pitch},${roll}`, p);
      }

  const out  = [];
  const done = new Set();
  function take(yaw, pitch, roll) {
    const key = `${yaw},${pitch},${roll}`;
    if (done.has(key)) return;
    done.add(key);
    const p = map.get(key);
    if (p) out.push(p);
  }

  const a0 = angles.includes(0) ? 0 : angles[Math.floor(angles.length / 2)];

  for (const a of angles) take(a,  a0, a0);
  for (const a of angles) take(a0, a,  a0);
  for (const a of angles) take(a0, a0, a);
  for (const p of pool)   take(p.yaw, p.pitch, p.roll);

  return out;
}

const PRESETS     = generatePresets(ANGLES);
const TOTAL       = PRESETS.length;
const PRESET_MAP  = new Map(PRESETS.map(p => [`${p.yaw},${p.pitch},${p.roll}`, p]));

const PRESET_QUATS = PRESETS.map(p =>
  new THREE.Quaternion().setFromEuler(
    new THREE.Euler(
      THREE.MathUtils.degToRad(p.pitch),
      THREE.MathUtils.degToRad(p.yaw),
      THREE.MathUtils.degToRad(p.roll),
      'YXZ'
    )
  )
);

const threeCanvas = document.getElementById('three-canvas');
const renderer    = new THREE.WebGLRenderer({ canvas: threeCanvas, alpha: true, antialias: true });
const scene       = new THREE.Scene();
const cam3d       = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
cam3d.position.set(0, 0.6, 4.5);
cam3d.lookAt(0, 0, 0);

function makeFaceTex(hex, label) {
  const cv = document.createElement('canvas');
  cv.width = cv.height = 256;
  const c = cv.getContext('2d');
  c.fillStyle = `rgba(${(hex >> 16) & 0xff},${(hex >> 8) & 0xff},${hex & 0xff},0.4)`;
  c.fillRect(0, 0, 256, 256);
  c.fillStyle = 'rgba(255,255,255,0.9)';
  c.font = 'bold 52px monospace';
  c.textAlign = 'center';
  c.textBaseline = 'middle';
  c.fillText(label, 128, 128);
  return new THREE.CanvasTexture(cv);
}

const geo       = new THREE.BoxGeometry(1.5, 1.5, 1.5);
const solidMesh = new THREE.Mesh(geo, [
  new THREE.MeshBasicMaterial({ map: makeFaceTex(0xff4444, 'RIGHT'),  transparent: true, depthWrite: false, side: THREE.DoubleSide }),
  new THREE.MeshBasicMaterial({ map: makeFaceTex(0xff8800, 'LEFT'),   transparent: true, depthWrite: false, side: THREE.DoubleSide }),
  new THREE.MeshBasicMaterial({ map: makeFaceTex(0x00ff88, 'TOP'),    transparent: true, depthWrite: false, side: THREE.DoubleSide }),
  new THREE.MeshBasicMaterial({ map: makeFaceTex(0x00ccff, 'BOTTOM'), transparent: true, depthWrite: false, side: THREE.DoubleSide }),
  new THREE.MeshBasicMaterial({ map: makeFaceTex(0x4488ff, 'FRONT'),  transparent: true, depthWrite: false, side: THREE.DoubleSide }),
  new THREE.MeshBasicMaterial({ map: makeFaceTex(0xaa44ff, 'BACK'),   transparent: true, depthWrite: false, side: THREE.DoubleSide }),
]);
solidMesh.add(new THREE.LineSegments(
  new THREE.EdgesGeometry(geo),
  new THREE.LineBasicMaterial({ color: 0x00ff88 })
));
scene.add(solidMesh);

const cubePanel     = document.getElementById('cube-panel');
const displayYaw    = document.getElementById('display-yaw');
const displayPitch  = document.getElementById('display-pitch');
const displayRoll   = document.getElementById('display-roll');
const frameBarInner = document.getElementById('frame-bar-inner');
const frameCountLbl = document.getElementById('frame-count-label');
const recordBtn     = document.getElementById('record-btn');
const undoBtn       = document.getElementById('undo-btn');
const exportBtn     = document.getElementById('export-btn');
const videoFront    = document.getElementById('video-front');
const videoSide     = document.getElementById('video-side');
const canvasFront   = document.getElementById('canvas-front');
const canvasSide    = document.getElementById('canvas-side');
const sidePlaceholder = document.getElementById('side-placeholder');
const phoneUrlLink  = document.getElementById('phone-url-link');
const gridCanvas    = document.getElementById('coverage-grid');
const gridHoverInfo = document.getElementById('grid-hover-info');
const coverageCount = document.getElementById('coverage-count');
const clearBtn      = document.getElementById('clear-storage-btn');

function resizeThree() {
  renderer.setSize(cubePanel.clientWidth, cubePanel.clientHeight);
  renderer.setPixelRatio(window.devicePixelRatio);
  cam3d.aspect = cubePanel.clientWidth / cubePanel.clientHeight;
  cam3d.updateProjectionMatrix();
}

let isRecording    = false;
let lastRecordTime = 0;
let frontLandmarks = null;
let sideLandmarks  = null;

let isDragging = false;
let prevMouseX = 0, prevMouseY = 0;
let dragYaw    = 0;
let dragPitch  = 0;
let dragRoll   = 0;

let freeNearestIdx = 0;

const GRID_CELL    = 8;
const GRID_CGAP    = 2;
const GRID_GGAP    = 8;
const GRID_ROLL_H  = 12;
const GRID_PITCH_W = 22;
const GROUP_W      = ANGLES.length * (GRID_CELL + GRID_CGAP) - GRID_CGAP;
const GROUP_H      = ANGLES.length * (GRID_CELL + GRID_CGAP) - GRID_CGAP;
const CVWIDTH      = GRID_PITCH_W + 2 * GROUP_W + GRID_GGAP;
const CVHEIGHT     = Math.ceil(ANGLES.length / 2) * (GRID_ROLL_H + GROUP_H + GRID_GGAP) - GRID_GGAP;

const STORAGE_KEY = `rtt_presets_${TOTAL}`;

(function loop() {
  requestAnimationFrame(loop);

  displayYaw.textContent   = Math.round(dragYaw);
  displayPitch.textContent = Math.round(dragPitch);
  displayRoll.textContent  = Math.round(dragRoll);

  const nearest = nearestPresetIdx(solidMesh.quaternion);
  if (nearest !== freeNearestIdx) {
    freeNearestIdx = nearest;
    updateFrameUI();
    drawCoverageGrid();
  }

  renderer.render(scene, cam3d);

  if (!isRecording) return;
  const now = performance.now();
  if (now - lastRecordTime < 1000 / RECORD_HZ) return;
  if (!frontLandmarks && !sideLandmarks) return;
  lastRecordTime = now;
  PRESETS[freeNearestIdx].frames.push({
    front: frontLandmarks ? [...frontLandmarks] : null,
    side:  sideLandmarks  ? [...sideLandmarks]  : null,
  });
  updateFrameUI();
})();

function applyDragEuler() {
  solidMesh.quaternion.setFromEuler(new THREE.Euler(
    THREE.MathUtils.degToRad(dragPitch),
    THREE.MathUtils.degToRad(dragYaw),
    THREE.MathUtils.degToRad(dragRoll),
    'YXZ'
  ));
}

function normalizeLandmarks(wlm) {
  const wrist = wlm[0], ref = wlm[9];
  const scale = Math.hypot(ref.x - wrist.x, ref.y - wrist.y, ref.z - wrist.z) || 1;
  const out = [];
  for (const lm of wlm)
    out.push((lm.x - wrist.x) / scale, (lm.y - wrist.y) / scale, (lm.z - wrist.z) / scale);
  return out;
}

function nearestPresetIdx(q) {
  let best = 0, bestDot = -1;
  for (let i = 0; i < PRESETS.length; i++) {
    const dot = Math.abs(q.dot(PRESET_QUATS[i]));
    if (dot > bestDot) { bestDot = dot; best = i; }
  }
  return best;
}

function drawCoverageGrid() {
  gridCanvas.width  = CVWIDTH;
  gridCanvas.height = CVHEIGHT;
  const ctx = gridCanvas.getContext('2d');
  ctx.clearRect(0, 0, CVWIDTH, CVHEIGHT);

  let covered = 0;
  for (let i = 0; i < PRESETS.length; i++) {
    const p  = PRESETS[i];
    const ri = ANGLES.indexOf(p.roll);
    const yi = ANGLES.indexOf(p.yaw);
    const pi = ANGLES.indexOf(p.pitch);
    const gc = ri % 2, gr = Math.floor(ri / 2);
    const x  = GRID_PITCH_W + gc * (GROUP_W + GRID_GGAP) + yi * (GRID_CELL + GRID_CGAP);
    const y  = gr * (GRID_ROLL_H + GROUP_H + GRID_GGAP) + GRID_ROLL_H + pi * (GRID_CELL + GRID_CGAP);

    const hasCoverage = p.frames.length > 0;
    const isCurrent   = i === freeNearestIdx;

    if (isCurrent && hasCoverage)  ctx.fillStyle = '#00cc55';
    else if (isCurrent)            ctx.fillStyle = '#aaa';
    else if (hasCoverage)          ctx.fillStyle = '#33aa66';
    else                           ctx.fillStyle = '#ddd';

    ctx.fillRect(x, y, GRID_CELL, GRID_CELL);
    if (hasCoverage) covered++;
  }

  ctx.font = 'bold 10px monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#333';
  for (let ri = 0; ri < ANGLES.length; ri++) {
    const gc      = ri % 2, gr = Math.floor(ri / 2);
    const rowTop  = gr * (GRID_ROLL_H + GROUP_H + GRID_GGAP);
    const groupCx = GRID_PITCH_W + gc * (GROUP_W + GRID_GGAP) + GROUP_W / 2;
    ctx.fillText(`R:${ANGLES[ri]}`, groupCx, rowTop + GRID_ROLL_H / 2);
  }

  ctx.font = '10px monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#444';
  for (let gr = 0; gr < Math.ceil(ANGLES.length / 2); gr++) {
    const rowTop = gr * (GRID_ROLL_H + GROUP_H + GRID_GGAP) + GRID_ROLL_H;
    for (let pi = 0; pi < ANGLES.length; pi++) {
      const cy = rowTop + pi * (GRID_CELL + GRID_CGAP) + GRID_CELL / 2;
      ctx.fillText(`${ANGLES[pi]}`, GRID_PITCH_W - 3, cy);
    }
  }

  coverageCount.textContent = `${covered} / ${TOTAL}`;
}

function cellFromCanvasPos(mx, my) {
  const rowH   = GRID_ROLL_H + GROUP_H + GRID_GGAP;
  const gr     = Math.floor(my / rowH);
  const inRowY = my - gr * rowH - GRID_ROLL_H;
  if (inRowY < 0 || gr < 0 || gr >= Math.ceil(ANGLES.length / 2)) return null;

  const inX = mx - GRID_PITCH_W;
  if (inX < 0) return null;

  let gc, inGroupX;
  if (inX < GROUP_W)                  { gc = 0; inGroupX = inX; }
  else if (inX < GROUP_W + GRID_GGAP) return null;
  else                                { gc = 1; inGroupX = inX - GROUP_W - GRID_GGAP; }

  const ri = gr * 2 + gc;
  if (ri >= ANGLES.length) return null;

  const yi = Math.floor(inGroupX / (GRID_CELL + GRID_CGAP));
  const pi = Math.floor(inRowY   / (GRID_CELL + GRID_CGAP));
  if (yi < 0 || yi >= ANGLES.length || pi < 0 || pi >= ANGLES.length) return null;
  if (inGroupX % (GRID_CELL + GRID_CGAP) >= GRID_CELL) return null;
  if (inRowY   % (GRID_CELL + GRID_CGAP) >= GRID_CELL) return null;

  return { yaw: ANGLES[yi], pitch: ANGLES[pi], roll: ANGLES[ri] };
}

function gridCanvasCell(e) {
  const rect   = gridCanvas.getBoundingClientRect();
  const scaleX = gridCanvas.width  / rect.width;
  const scaleY = gridCanvas.height / rect.height;
  return cellFromCanvasPos((e.clientX - rect.left) * scaleX, (e.clientY - rect.top) * scaleY);
}

gridCanvas.addEventListener('mousemove', (e) => {
  const cell = gridCanvasCell(e);
  if (cell) {
    const p = PRESET_MAP.get(`${cell.yaw},${cell.pitch},${cell.roll}`);
    gridHoverInfo.textContent = `Y:${cell.yaw} P:${cell.pitch} R:${cell.roll} - ${p ? p.frames.length : 0} frames`;
  } else {
    gridHoverInfo.textContent = '';
  }
});

gridCanvas.addEventListener('mouseleave', () => { gridHoverInfo.textContent = ''; });

gridCanvas.addEventListener('click', (e) => {
  const cell = gridCanvasCell(e);
  if (!cell) return;
  dragYaw   = cell.yaw;
  dragPitch = cell.pitch;
  dragRoll  = cell.roll;
  applyDragEuler();
  freeNearestIdx = nearestPresetIdx(solidMesh.quaternion);
  updateFrameUI();
});

function updateFrameUI() {
  const count = PRESETS[freeNearestIdx].frames.length;
  frameBarInner.style.width = `${Math.min(count / TARGET_FRAMES, 1) * 100}%`;
  frameCountLbl.textContent = `${count} frames (target ~${TARGET_FRAMES})`;
  drawCoverageGrid();
}

function undo() {
  PRESETS[freeNearestIdx].frames = [];
  updateFrameUI();
  saveToStorage();
}

function saveToStorage() {
  const data = {};
  for (const p of PRESETS) {
    if (p.frames.length > 0)
      data[`${p.yaw},${p.pitch},${p.roll}`] = { frames: p.frames };
  }
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
  } catch {
    alert('Storage full, export your data now');
  }
}

function loadFromStorage() {
  const raw = localStorage.getItem(STORAGE_KEY);
  if (!raw) return;
  let data;
  try { data = JSON.parse(raw); } catch { return; }
  for (const p of PRESETS) {
    const entry = data[`${p.yaw},${p.pitch},${p.roll}`];
    if (entry) p.frames = entry.frames || [];
  }
}

function clearStorage() {
  if (!confirm('Clear all saved measurements?')) return;
  localStorage.removeItem(STORAGE_KEY);
  for (const p of PRESETS) p.frames = [];
  updateFrameUI();
}

window.addEventListener('beforeunload', saveToStorage);

function startRecording() { isRecording = true;  recordBtn.classList.add('recording'); }
function stopRecording()  { isRecording = false; recordBtn.classList.remove('recording'); saveToStorage(); }

recordBtn.addEventListener('mousedown',  startRecording);
recordBtn.addEventListener('mouseup',    stopRecording);
recordBtn.addEventListener('mouseleave', stopRecording);

window.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && !e.repeat) { e.preventDefault(); startRecording(); }
});
window.addEventListener('keyup', (e) => {
  if (e.code === 'Space') { e.preventDefault(); stopRecording(); }
});

undoBtn.addEventListener('click', undo);
exportBtn.addEventListener('click', exportData);
clearBtn.addEventListener('click', clearStorage);

threeCanvas.addEventListener('mousedown', (e) => {
  isDragging = true;
  prevMouseX = e.clientX;
  prevMouseY = e.clientY;
  threeCanvas.classList.add('dragging');
  e.preventDefault();
});

window.addEventListener('mousemove', (e) => {
  if (!isDragging) return;
  dragYaw   += (e.clientX - prevMouseX) * 0.35;
  dragPitch += (e.clientY - prevMouseY) * 0.35;
  dragPitch  = Math.max(-90, Math.min(90, dragPitch));
  prevMouseX = e.clientX;
  prevMouseY = e.clientY;
  applyDragEuler();
});

window.addEventListener('mouseup', () => {
  if (!isDragging) return;
  isDragging = false;
  threeCanvas.classList.remove('dragging');
});

function exportData() {
  const out = {
    generated:    new Date().toISOString(),
    totalPresets: TOTAL,
    recordHz:     RECORD_HZ,
    presets: PRESETS.map((p, i) => ({
      euler:      { yaw: p.yaw, pitch: p.pitch, roll: p.roll },
      quaternion: [PRESET_QUATS[i].w, PRESET_QUATS[i].x, PRESET_QUATS[i].y, PRESET_QUATS[i].z],
      frameCount: p.frames.length,
      frames:     p.frames,
    })),
  };
  const blob = new Blob([JSON.stringify(out)], { type: 'application/json' });
  const a    = document.createElement('a');
  a.href     = URL.createObjectURL(blob);
  a.download = `rotation_training_${Date.now()}.json`;
  a.click();
}

function drawLandmarks(landmarks, ctx, W, H) {
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = 'rgba(0,255,136,0.6)';
  ctx.lineWidth = 1.5;
  for (const conn of HandLandmarker.HAND_CONNECTIONS) {
    const a = landmarks[conn.start], b = landmarks[conn.end];
    ctx.beginPath();
    ctx.moveTo(a.x * W, a.y * H);
    ctx.lineTo(b.x * W, b.y * H);
    ctx.stroke();
  }
  ctx.fillStyle = '#00ff88';
  for (const lm of landmarks) {
    ctx.beginPath();
    ctx.arc(lm.x * W, lm.y * H, 3, 0, Math.PI * 2);
    ctx.fill();
  }
}

function makeDetectLoop(landmarker, videoEl, canvas, setLandmarks) {
  const ctx    = canvas.getContext('2d');
  let lastTime = -1;

  (function loop() {
    requestAnimationFrame(loop);
    if (videoEl.readyState < 2 || videoEl.currentTime === lastTime) return;
    lastTime = videoEl.currentTime;
    canvas.width  = videoEl.videoWidth;
    canvas.height = videoEl.videoHeight;

    const results = landmarker.detectForVideo(videoEl, performance.now());
    if (results.worldLandmarks?.length > 0) {
      setLandmarks(normalizeLandmarks(results.worldLandmarks[0]));
      drawLandmarks(results.landmarks[0], ctx, canvas.width, canvas.height);
    } else {
      setLandmarks(null);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
  })();
}

async function main() {
  loadFromStorage();

  const frontStream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 } }
  });
  videoFront.srcObject = frontStream;
  await new Promise(r => { videoFront.onloadedmetadata = r; });

  let pc = null, ws = null;
  function connectPhone() {
    const savedRoomId = sessionStorage.getItem('trainer-phone-room-id');
    const wsUrl = savedRoomId
      ? `${WS_SERVER}?room=${savedRoomId}`
      : WS_SERVER;

    if (savedRoomId) {
      const savedUrl = sessionStorage.getItem('trainer-phone-url');
      if (savedUrl) { phoneUrlLink.href = savedUrl; phoneUrlLink.textContent = savedUrl; phoneUrlLink.classList.remove('hidden'); }
    }

    ws = new WebSocket(wsUrl);
    pc = new RTCPeerConnection();

    pc.ontrack = (e) => {
      videoSide.srcObject = e.streams[0];
      sidePlaceholder.classList.add('hidden');
    };

    pc.onicecandidate = (e) => {
      if (e.candidate && ws.readyState === WebSocket.OPEN)
        ws.send(JSON.stringify({ type: 'ice', candidate: e.candidate, from: 'desktop' }));
    };

    pc.onconnectionstatechange = () => {
      if (pc.connectionState === 'disconnected' || pc.connectionState === 'failed') {
        sidePlaceholder.classList.remove('hidden'); sideLandmarks = null;
      }
    };

    ws.onopen = () => ws.send(JSON.stringify({ type: 'register', role: 'desktop' }));

    ws.onmessage = async (e) => {
      let msg;
      try { msg = JSON.parse(e.data); } catch { return; }

      if (msg.type === 'room-assigned') {
        const roomId = msg.roomId ?? msg.room;
        if (roomId) sessionStorage.setItem('trainer-phone-room-id', roomId);
        if (msg.phoneUrl) {
          sessionStorage.setItem('trainer-phone-url', msg.phoneUrl);
          phoneUrlLink.href = msg.phoneUrl; phoneUrlLink.textContent = msg.phoneUrl; phoneUrlLink.classList.remove('hidden');
        }
      }
      if (msg.type === 'offer') {
        await pc.setRemoteDescription(new RTCSessionDescription(msg.sdp));
        const answer = await pc.createAnswer();
        await pc.setLocalDescription(answer);
        ws.send(JSON.stringify({ type: 'answer', sdp: answer, from: 'desktop' }));
      }
      if (msg.type === 'ice' && msg.from === 'phone')
        pc.addIceCandidate(new RTCIceCandidate(msg.candidate)).catch(() => {});
      if (msg.type === 'phone-disconnected') {
        sidePlaceholder.classList.remove('hidden'); sideLandmarks = null;
      }
    };

    ws.onerror = () => {};
    ws.onclose = (ev) => {
      if (pc.connectionState === 'connected') return;
      sidePlaceholder.classList.remove('hidden'); sideLandmarks = null;
      if (ev.code === 4002 || ev.code === 4004) {
        sessionStorage.removeItem('trainer-phone-room-id');
        sessionStorage.removeItem('trainer-phone-url');
        phoneUrlLink.classList.add('hidden');
      }
      setTimeout(connectPhone, 3000);
    };
  }
  connectPhone();

  resizeThree();
  window.addEventListener('resize', resizeThree);

  const vision = await FilesetResolver.forVisionTasks(
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
  );
  const opts = {
    baseOptions: {
      modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
      delegate: 'GPU',
    },
    runningMode: 'VIDEO',
    numHands: 1,
    minHandDetectionConfidence: 0.7,
    minHandPresenceConfidence:  0.5,
    minTrackingConfidence:      0.4,
  };

  const frontLandmarker = await HandLandmarker.createFromOptions(vision, opts);
  const sideLandmarker  = await HandLandmarker.createFromOptions(vision, opts);

  makeDetectLoop(frontLandmarker, videoFront, canvasFront, v => frontLandmarks = v);
  makeDetectLoop(sideLandmarker,  videoSide,  canvasSide,  v => sideLandmarks  = v);

  drawCoverageGrid();
}

main().catch(console.error);
