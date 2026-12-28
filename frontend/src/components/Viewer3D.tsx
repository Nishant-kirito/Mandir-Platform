"use client";
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import type { ModelGeometry, PartLabel } from "@/lib/api";
import { centroid, pointInPolygon, type Pt } from "@/lib/geometry";
import { materialFor, useShop } from "@/lib/shop";
import { Button, Toggle } from "./ui";

type View = "front" | "angle" | "side" | "top";

const WOOD = 0x7b4a2b; // placeholder key: replaced by the selected wood finish
const LAMINATE = 0xf3f1ea;

export const FINISHES = {
  teak: { name: "Teak", base: "#a8713a", grain: "#7a4a22" },
  sheesham: { name: "Sheesham", base: "#8a5530", grain: "#5a3218" },
  rosewood: { name: "Rosewood", base: "#5e2a1c", grain: "#3a160d" },
  walnut: { name: "Walnut", base: "#6b4a33", grain: "#432c1c" },
  marble: { name: "White marble / Corian", base: "#f4f1ea", grain: "#cfc8bb" },
} as const;
export type Finish = keyof typeof FINISHES;

/** Procedural wood grain: wavy rings plus fine noise, tiled every ~500 mm on the boards. */
function woodTexture(finish: Finish): THREE.CanvasTexture {
  const { base, grain } = FINISHES[finish];
  const c = document.createElement("canvas");
  c.width = c.height = 512;
  const g = c.getContext("2d")!;
  g.fillStyle = base;
  g.fillRect(0, 0, 512, 512);
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < 70; i++) {
    const y0 = rand() * 512;
    const amp = 2 + rand() * 6;
    const freq = 0.004 + rand() * 0.01;
    g.strokeStyle = grain;
    g.globalAlpha = 0.12 + rand() * 0.25;
    g.lineWidth = 0.6 + rand() * 2.2;
    g.beginPath();
    for (let x = 0; x <= 512; x += 8) g.lineTo(x, y0 + Math.sin(x * freq + i) * amp + Math.sin(x * 0.05 + i * 3) * 0.8);
    g.stroke();
  }
  g.globalAlpha = 0.05;
  for (let i = 0; i < 4000; i++) {
    g.fillStyle = rand() > 0.5 ? "#000" : "#fff";
    g.fillRect(rand() * 512, rand() * 512, 1 + rand() * 2, 1);
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = 4;
  return t;
}

/** How each front part becomes a 3D board: front-face z (0 = front plane, negative = deeper) and thickness. */
function placement(label: PartLabel, D: number, T: number): { z: number; depth: number; color: number } {
  switch (label) {
    case "crown":
      return { z: 20, depth: D + 20, color: WOOD };
    case "pillar":
      return { z: 0, depth: D, color: WOOD };
    case "shelf":
      return { z: 0, depth: D * 0.6, color: WOOD };
    case "counter_top":
      return { z: 10, depth: D + 10, color: 0xe8e4da };
    case "drawer_front":
      return { z: 0, depth: T, color: WOOD };
    case "ornament": // separate carved figure fixed proud of the face
      return { z: T + 2, depth: T, color: WOOD };
    case "jaali_insert":
      return { z: jaaliFront(D, T), depth: T, color: 0xfafafa };
    case "back_panel":
    case "panel":
      return { z: -(D - T), depth: T, color: LAMINATE };
    default:
      return { z: -(D - T), depth: T, color: LAMINATE };
  }
}

/** The insert stands a little proud of the back panel so a backlight can sit between them. */
const JAALI_GAP = 12;
const jaaliFront = (D: number, T: number) => -(D - T) + JAALI_GAP + T;

function toShape(outline: Pt[], holes: Pt[][] = []): THREE.Shape {
  const shape = new THREE.Shape(outline.map(([x, y]) => new THREE.Vector2(x, y)));
  for (const h of holes) shape.holes.push(new THREE.Path(h.map(([x, y]) => new THREE.Vector2(x, y))));
  return shape;
}

function board(shape: THREE.Shape, depth: number, zFront: number, material: THREE.Material): THREE.Mesh {
  const geo = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false, curveSegments: 4 });
  const mesh = new THREE.Mesh(geo, material);
  mesh.position.z = zFront - depth;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

export function Viewer3D({ model }: { model: ModelGeometry }) {
  const { shop } = useShop();
  // Board thickness per part type comes from the material assigned in Sheets & quote.
  const thicknessKey = JSON.stringify(
    Object.fromEntries(model.front_parts.map((p) => [p.label, materialFor(shop, p.label)?.thickness_mm ?? model.parameters.material_thickness])),
  );
  const suggested = (model.finish && model.finish in FINISHES ? model.finish : "teak") as Finish;
  const [finish, setFinish] = useState<Finish>(suggested);
  useEffect(() => setFinish(suggested), [suggested]);
  const [showroom, setShowroom] = useState(false);
  const mountRef = useRef<HTMLDivElement>(null);
  const groups = useRef<{ body: THREE.Group; glowLight: THREE.Group; leds: THREE.Group; ambient: THREE.Light[]; scene: THREE.Scene } | null>(null);
  const api = useRef<{ setView: (v: View) => void; snapshot: () => string; setRotate: (on: boolean) => void; exportGlb: () => Promise<Blob> } | null>(null);
  const [carcass, setCarcass] = useState(true);
  const [glow, setGlow] = useState(true);
  const [rotate, setRotate] = useState(false);

  useEffect(() => {
    const mount = mountRef.current!;
    const { width_mm: W, height_mm: H, depth_mm: D, material_thickness: T } = model.parameters;
    const size = Math.max(W, H, D);

    const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    mount.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf8fafc);
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envMap = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envMap;
    const camera = new THREE.PerspectiveCamera(35, 1, size / 100, size * 20);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(W / 2, H / 2, -D / 2);

    const hemi = new THREE.HemisphereLight(0xffffff, 0xd6d3d1, 0.6);
    scene.add(hemi);
    const sun = new THREE.DirectionalLight(0xffffff, 1.4);
    sun.position.set(W * 0.2 - size, H + size, size * 1.5);
    sun.target.position.set(W / 2, H / 2, -D / 2);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    const sc = sun.shadow.camera as THREE.OrthographicCamera;
    sc.left = sc.bottom = -size * 1.5;
    sc.right = sc.top = size * 1.5;
    sc.far = size * 6;
    scene.add(sun, sun.target);

    const floor = new THREE.Mesh(new THREE.PlaneGeometry(size * 8, size * 8), new THREE.ShadowMaterial({ opacity: 0.15 }));
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    const grain = woodTexture(finish);
    grain.repeat.set(1 / 500, 1 / 500); // extrude UVs are in millimetres
    const materials = new Map<number, THREE.MeshStandardMaterial>();
    const mat = (color: number) => {
      if (!materials.has(color)) {
        materials.set(
          color,
          color === WOOD
            ? new THREE.MeshStandardMaterial({ map: grain, roughness: 0.55, metalness: 0 })
            : new THREE.MeshStandardMaterial({ color, roughness: 0.35, metalness: 0 }),
        );
      }
      return materials.get(color)!;
    };

    // Jaali: outermost contours become holes in the insert they sit in; the rest are drawn as engraving lines.
    // Parametric designs carry each board's apertures and carving; traced models share global lists.
    const isDesign = model.source === "design";
    const jaali = (isDesign ? [] : model.jaali_mm) as Pt[][];
    const centroids = jaali.map(centroid);
    const outermost = jaali.map((_, i) => !jaali.some((o, j) => j !== i && o.length > 2 && pointInPolygon(centroids[i], o) && Math.abs(area(o)) > Math.abs(area(jaali[i]))));
    const usedAsHole = new Set<number>();

    const carveLineMat = new THREE.LineBasicMaterial({ color: 0x3f2a1d });
    const front = new THREE.Group();
    for (const part of model.front_parts) {
      if (part.label === "opening") continue;
      const outline = part.outline_mm as Pt[];
      const thickness: Record<string, number> = JSON.parse(thicknessKey);
      const placed = placement(part.label, D, thickness[part.label] ?? T);
      const z = part.z_mm ?? placed.z;
      const depth = part.depth_mm ?? (isDesign ? thickness[part.label] ?? T : placed.depth);
      const color = placed.color;
      const holes: Pt[][] = isDesign ? ((part.holes_mm ?? []) as Pt[][]) : [];
      const holeIdx: number[] = [];
      if (part.label === "jaali_insert" && !isDesign) {
        // Triangulation fails on holes that cross the edge or each other, so only clean, disjoint holes are cut.
        jaali.forEach((j, i) => {
          if (!outermost[i] || j.length < 3 || !j.every((p) => pointInPolygon(p, outline))) return;
          const clash = holes.some((h) => j.some((p) => pointInPolygon(p, h)) || h.some((p) => pointInPolygon(p, j)));
          if (!clash) {
            holes.push(j);
            holeIdx.push(i);
          }
        });
      }
      let mesh = board(toShape(outline, holes), depth, z, mat(color));
      if (holes.length && !mesh.geometry.getAttribute("position")?.count) {
        mesh.geometry.dispose();
        mesh = board(toShape(outline), depth, z, mat(color));
      } else {
        holeIdx.forEach((i) => usedAsHole.add(i));
      }
      mesh.userData.label = part.label;
      const group = new THREE.Group();
      group.add(mesh);
      if (isDesign && part.carving_mm?.length) {
        for (const c of part.carving_mm as Pt[][]) {
          group.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(c.map(([x, y]) => new THREE.Vector3(x, y, z + 0.6))), carveLineMat));
        }
      }
      if (part.hinge_x_mm != null && part.open_deg != null) {
        // Doors (open_deg > 0) swing out towards the viewer about their hinge; fixed side walls (open_deg < 0) run
        // back from behind the pillars to the back panel.
        const hinge = part.hinge_x_mm;
        const freeEdgeRight = centroid(outline)[0] > hinge;
        const pivot = new THREE.Group();
        pivot.position.x = hinge;
        group.position.x = -hinge;
        pivot.add(group);
        pivot.rotation.y = THREE.MathUtils.degToRad(part.open_deg) * (freeEdgeRight ? -1 : 1);
        front.add(pivot);
      } else {
        front.add(group);
      }
    }
    scene.add(front);

    const glowLight = new THREE.Group();
    for (const part of model.front_parts.filter((p) => p.label === "jaali_insert")) {
      const plate = board(toShape(part.outline_mm as Pt[]), 2, -(D - T) + JAALI_GAP / 2, new THREE.MeshBasicMaterial({ color: 0xffc46b }));
      glowLight.add(plate);
      const c = centroid(part.outline_mm as Pt[]);
      // decay 0: the scene is in millimetres, physical falloff would make these lamps vanish.
      const lamp = new THREE.PointLight(0xffb347, 2.2, size * 0.6, 0);
      lamp.position.set(c[0], c[1], jaaliFront(D, T) + 40);
      glowLight.add(lamp);
    }
    scene.add(glowLight);

    const lines = new THREE.Group();
    const lineMat = new THREE.LineBasicMaterial({ color: 0x0369a1 });
    jaali.forEach((j, i) => {
      if (usedAsHole.has(i)) return;
      const pts = j.map(([x, y]) => new THREE.Vector3(x, y, jaaliFront(D, T) + 1));
      lines.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), lineMat));
    });
    scene.add(lines);

    // Surface carving: engraved lines just proud of the board they sit on.
    const carveMat = new THREE.LineBasicMaterial({ color: 0x3f2a1d });
    for (const c of (isDesign ? [] : model.carving_mm ?? []) as Pt[][]) {
      const cc = centroid(c);
      const owner = model.front_parts.find((p) => p.label !== "opening" && pointInPolygon(cc, p.outline_mm as Pt[]));
      const z = owner ? placement(owner.label, D, T).z + 0.6 : 0.6;
      lines.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(c.map(([x, y]) => new THREE.Vector3(x, y, z))), carveMat));
    }

    // Warm LED cove strips under shelves and the crown (showroom lighting).
    const leds = new THREE.Group();
    const ledMat = new THREE.MeshBasicMaterial({ color: 0xffd9a0 });
    for (const part of model.front_parts.filter((p) => p.label === "shelf" || p.label === "crown")) {
      const xs = part.outline_mm.map((p) => p[0]);
      const ys = part.outline_mm.map((p) => p[1]);
      const x0 = Math.min(...xs);
      const x1 = Math.max(...xs);
      const y = Math.min(...ys);
      const strip = new THREE.Mesh(new THREE.BoxGeometry(x1 - x0 - 20, 4, 6), ledMat);
      strip.position.set((x0 + x1) / 2, y - 3, -25);
      leds.add(strip);
      const lamp = new THREE.PointLight(0xffb866, 1.4, size * 0.35, 0);
      lamp.position.set((x0 + x1) / 2, y - 30, -40);
      leds.add(lamp);
    }
    scene.add(leds);

    const body = new THREE.Group();
    const carcassTex = woodTexture(finish);
    carcassTex.repeat.set(1.5, 1.5);
    const carcassMat = new THREE.MeshStandardMaterial({ map: carcassTex, color: finish === "marble" ? 0xffffff : 0xd9c2a5, roughness: 0.7 });
    const box = (w: number, h: number, d: number, x: number, y: number, z: number) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), carcassMat);
      m.position.set(x + w / 2, y + h / 2, z - d / 2);
      m.castShadow = m.receiveShadow = true;
      body.add(m);
    };
    // Designs give the cabinet body's own extent, so the crest / crown stand on top instead of inside a box.
    const [cx0, cy0, cx1, cy1] = model.carcass_mm ?? [0, 0, W, H];
    const cw = cx1 - cx0;
    const ch = cy1 - cy0;
    box(T, ch, D - 1, cx0, cy0, -1); // left side
    box(T, ch, D - 1, cx1 - T, cy0, -1); // right side
    box(cw - 2 * T, T, D - 1, cx0 + T, cy0, -1); // base
    box(cw - 2 * T, T, D - 1, cx0 + T, cy1 - T, -1); // top
    box(cw - 2 * T, ch - 2 * T, T, cx0 + T, cy0 + T, -(D - T) - 1); // back
    scene.add(body);

    const fit = (v: View) => {
      const dist = size * 2.1;
      const t = controls.target;
      const dir = { front: [0, 0, 1], angle: [0.75, 0.35, 1], side: [1, 0.1, 0.05], top: [0, 1, 0.35] }[v];
      const n = new THREE.Vector3(...dir).normalize().multiplyScalar(dist);
      camera.position.set(t.x + n.x, t.y + n.y, t.z + n.z);
      controls.update();
    };
    fit("angle");

    const resize = () => {
      const { clientWidth: w, clientHeight: h } = mount;
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(mount);

    let frame = 0;
    const loop = () => {
      frame = requestAnimationFrame(loop);
      controls.update();
      renderer.render(scene, camera);
    };
    loop();

    api.current = {
      setView: fit,
      snapshot: () => renderer.domElement.toDataURL("image/png"),
      setRotate: (on) => {
        controls.autoRotate = on;
        controls.autoRotateSpeed = 1.2;
      },
      exportGlb: () =>
        new Promise<Blob>((resolve, reject) => {
          const root = new THREE.Group();
          root.add(front.clone(), body.clone());
          root.scale.setScalar(0.001); // glTF is in metres
          new GLTFExporter().parse(
            root,
            (out) => resolve(new Blob([out as ArrayBuffer], { type: "model/gltf-binary" })),
            reject,
            { binary: true },
          );
        }),
    };
    groups.current = { body, glowLight, leds, ambient: [hemi, sun], scene };

    return () => {
      cancelAnimationFrame(frame);
      ro.disconnect();
      controls.dispose();
      scene.traverse((o) => {
        if (o instanceof THREE.Mesh || o instanceof THREE.Line) {
          o.geometry.dispose();
          const m = o.material;
          (Array.isArray(m) ? m : [m]).forEach((x) => x.dispose());
        }
      });
      grain.dispose();
      carcassTex.dispose();
      envMap.dispose();
      pmrem.dispose();
      renderer.dispose();
      mount.removeChild(renderer.domElement);
      api.current = null;
      groups.current = null;
    };
  }, [model, finish, thicknessKey]);

  useEffect(() => {
    const t = groups.current;
    if (!t) return;
    t.body.visible = carcass;
    t.glowLight.visible = glow || showroom;
    t.leds.visible = showroom;
    // Showroom mode dims the room so the LED coves and jaali backlight read like the real piece at night.
    t.ambient[0].intensity = showroom ? 0.3 : 0.6;
    t.ambient[1].intensity = showroom ? 0.45 : 1.4;
    t.scene.environmentIntensity = showroom ? 0.35 : 1;
    t.scene.background = new THREE.Color(showroom ? 0x292524 : 0xf8fafc);
  }, [carcass, glow, showroom, model, finish, thicknessKey]);

  useEffect(() => api.current?.setRotate(rotate), [rotate, model, finish, thicknessKey]);

  const downloadGlb = async () => {
    const blob = await api.current?.exportGlb();
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `mandir-rev${model.revision}.glb`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const snapshot = () => {
    const url = api.current?.snapshot();
    if (!url) return;
    const a = document.createElement("a");
    a.href = url;
    a.download = `mandir-3d-rev${model.revision}.png`;
    a.click();
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <div className="inline-flex rounded-lg border border-slate-300 bg-white p-0.5 shadow-sm">
          {(["front", "angle", "side", "top"] as View[]).map((v) => (
            <button key={v} type="button" onClick={() => api.current?.setView(v)} className="px-3 py-1.5 text-sm rounded-md text-slate-600 hover:bg-slate-100 capitalize">
              {v === "angle" ? "3/4 view" : v}
            </button>
          ))}
        </div>
        <select
          aria-label="Wood finish"
          value={finish}
          onChange={(e) => setFinish(e.target.value as Finish)}
          className="rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-sm shadow-sm"
        >
          {(Object.keys(FINISHES) as Finish[]).map((f) => (
            <option key={f} value={f}>{FINISHES[f].name}</option>
          ))}
        </select>
        <Toggle checked={showroom} onChange={setShowroom} label="Showroom lighting" />
        <Toggle checked={carcass} onChange={setCarcass} label="Cabinet body" />
        <Toggle checked={glow} onChange={setGlow} label="Backlight jaali" />
        <Toggle checked={rotate} onChange={setRotate} label="Auto-rotate" />
        <span className="flex-1" />
        <Button size="sm" onClick={downloadGlb}>⤓ 3D model (.glb)</Button>
        <Button size="sm" variant="primary" onClick={snapshot}>⤓ Save image for customer</Button>
      </div>
      <div ref={mountRef} data-testid="viewer-3d" className="w-full h-[68vh] rounded-xl border border-slate-200 overflow-hidden bg-slate-50" />
      <p className="text-xs text-slate-500">
        Drag to orbit · right-drag to pan · scroll to zoom. Front parts come from your photo; depth and the cabinet body come from the
        dimensions you entered ({model.parameters.width_mm} × {model.parameters.height_mm} × {model.parameters.depth_mm} mm,{" "}
        {model.parameters.material_thickness} mm board). The .glb opens in Blender, SketchUp (via importer), Windows 3D Viewer and most
        online viewers for further texturing and rendering.
      </p>
    </div>
  );
}

function area(pts: Pt[]): number {
  let a = 0;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) a += (pts[j][0] + pts[i][0]) * (pts[j][1] - pts[i][1]);
  return a / 2;
}
