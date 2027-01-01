"use client";
import React, { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Billboard, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { CohortPoint, Status } from "@/lib/types";

class Boundary extends React.Component<{ children: React.ReactNode; fallback: React.ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() { return this.state.failed ? this.props.fallback : this.props.children; }
}

function webglAvailable() {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch { return false; }
}

const Fallback = () => (
  <div className="flex h-full w-full items-center justify-center rounded-xl border border-white/10 text-center text-sm text-slate-400">
    3D view unavailable (WebGL is disabled or not supported in this browser).
  </div>
);

function SafeCanvas({ children, z = 3.4 }: { children: React.ReactNode; z?: number }) {
  const [ok, setOk] = useState<boolean | null>(null);
  useEffect(() => setOk(webglAvailable()), []);
  if (ok === null) return <div className="h-full w-full" />;
  if (!ok) return <Fallback />;
  return (
    <Boundary fallback={<Fallback />}>
      <Canvas camera={{ position: [0, 0, z], fov: 45 }} dpr={[1, 2]} gl={{ antialias: true, alpha: true }}>
        {children}
      </Canvas>
    </Boundary>
  );
}

function dotTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d")!;
  const grd = g.createRadialGradient(32, 32, 2, 32, 32, 30);
  grd.addColorStop(0, "rgba(255,255,255,1)");
  grd.addColorStop(0.55, "rgba(255,255,255,0.9)");
  grd.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grd;
  g.beginPath(); g.arc(32, 32, 30, 0, Math.PI * 2); g.fill();
  return new THREE.CanvasTexture(c);
}

/* ------------------------------------------------------------------ pulsing heart */
function HeartPoints() {
  const group = useRef<THREE.Group>(null);
  const tex = useMemo(dotTexture, []);
  const { positions, colors } = useMemo(() => {
    // implicit heart surface: (x^2 + 9/4 y^2 + z^2 - 1)^3 - x^2 z^3 - 9/80 y^2 z^3 = 0 (z vertical)
    const f = (x: number, y: number, z: number) => {
      const a = x * x + 2.25 * y * y + z * z - 1;
      return a * a * a - x * x * z * z * z - 0.1125 * y * y * z * z * z;
    };
    const want = 7000;
    const pos: number[] = [];
    let tries = 0;
    while (pos.length < want * 3 && tries < 2_500_000) {
      tries++;
      const x = Math.random() * 3 - 1.5, y = Math.random() * 3 - 1.5, z = Math.random() * 3 - 1.5;
      if (Math.abs(f(x, y, z)) < 0.012) pos.push(x, z, y); // swap so z becomes three.js "up"
    }
    const n = pos.length / 3;
    const col = new Float32Array(n * 3);
    const top = new THREE.Color("#fb7185"), bottom = new THREE.Color("#2dd4bf"), c = new THREE.Color();
    for (let i = 0; i < n; i++) {
      const t = Math.min(1, Math.max(0, (pos[3 * i + 1] + 1.2) / 2.5));
      c.copy(bottom).lerp(top, t);
      col.set([c.r, c.g, c.b], 3 * i);
    }
    return { positions: new Float32Array(pos), colors: col };
  }, []);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    const beat = 1 + 0.08 * Math.pow(Math.max(0, Math.sin(t * 2.6)), 6) + 0.02 * Math.sin(t * 1.3);
    if (group.current) {
      group.current.scale.setScalar(beat);
      group.current.rotation.y = t * 0.25;
    }
  });

  return (
    <group ref={group}>
      <points frustumCulled={false}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" array={positions} count={positions.length / 3} itemSize={3} />
          <bufferAttribute attach="attributes-color" array={colors} count={colors.length / 3} itemSize={3} />
        </bufferGeometry>
        <pointsMaterial size={0.04} map={tex} vertexColors transparent alphaTest={0.01}
          depthWrite={false} sizeAttenuation blending={THREE.AdditiveBlending} />
      </points>
    </group>
  );
}

export function HeartHero() {
  return (
    <SafeCanvas z={3.6}>
      <ambientLight intensity={0.6} />
      <HeartPoints />
    </SafeCanvas>
  );
}

/* ------------------------------------------------------------------ patient cohort */
// 0 = not evaluated yet, 1 = confident low risk, 2 = confident high risk, 3 = uncertain (deferred)
export type PointState = 0 | 1 | 2 | 3;
const PALETTE = ["#34445e", "#2fb67c", "#ef4a4a", "#f5b83d"].map((h) => new THREE.Color(h));
const STATUS_COLOR: Record<Status, string> = { confident_high: "#ef4a4a", confident_low: "#2fb67c", uncertain: "#f5b83d" };

function Cloud({ points, states, version }: { points: CohortPoint[]; states: ArrayLike<number>; version: number }) {
  const geom = useRef<THREE.BufferGeometry>(null);
  const tex = useMemo(dotTexture, []);
  const positions = useMemo(() => {
    const a = new Float32Array(points.length * 3);
    points.forEach((p, i) => a.set([p.x, p.y, p.z], 3 * i));
    return a;
  }, [points]);
  const colors = useMemo(() => new Float32Array(points.length * 3), [points]);

  useEffect(() => {
    for (let i = 0; i < points.length; i++) {
      const c = PALETTE[states[i] ?? 0];
      colors.set([c.r, c.g, c.b], 3 * i);
    }
    const attr = geom.current?.getAttribute("color") as THREE.BufferAttribute | undefined;
    if (attr) attr.needsUpdate = true;
  }, [states, version, colors, points.length]);

  return (
    <points frustumCulled={false}>
      <bufferGeometry ref={geom}>
        <bufferAttribute attach="attributes-position" array={positions} count={points.length} itemSize={3} />
        <bufferAttribute attach="attributes-color" array={colors} count={points.length} itemSize={3} />
      </bufferGeometry>
      <pointsMaterial size={0.075} map={tex} vertexColors transparent alphaTest={0.02}
        depthWrite={false} sizeAttenuation />
    </points>
  );
}

function PatientMarker({ pos, status }: { pos: [number, number, number]; status: Status }) {
  const halo = useRef<THREE.Mesh>(null);
  useFrame(({ clock }) => halo.current?.scale.setScalar(1 + 0.3 * Math.sin(clock.elapsedTime * 4)));
  const color = STATUS_COLOR[status];
  return (
    <group position={pos}>
      <mesh><sphereGeometry args={[0.07, 24, 24]} /><meshBasicMaterial color={color} /></mesh>
      <Billboard>
        <mesh ref={halo}>
          <ringGeometry args={[0.12, 0.14, 48]} />
          <meshBasicMaterial color={color} side={THREE.DoubleSide} transparent opacity={0.85} />
        </mesh>
      </Billboard>
    </group>
  );
}

export function CohortCanvas(props: {
  points: CohortPoint[]; states: ArrayLike<number>; version?: number;
  patient?: { xyz: number[]; status: Status } | null; autoRotate?: boolean;
}) {
  const { points, states, version = 0, patient, autoRotate = true } = props;
  return (
    <SafeCanvas z={3.2}>
      <ambientLight intensity={0.8} />
      <mesh>
        <icosahedronGeometry args={[1.3, 1]} />
        <meshBasicMaterial color="#1f2f4d" wireframe transparent opacity={0.35} />
      </mesh>
      <Cloud points={points} states={states} version={version} />
      {patient && <PatientMarker pos={[patient.xyz[0], patient.xyz[1], patient.xyz[2]]} status={patient.status} />}
      <OrbitControls enablePan={false} autoRotate={autoRotate} autoRotateSpeed={0.7} minDistance={1.8} maxDistance={6} />
    </SafeCanvas>
  );
}
