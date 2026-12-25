// The hero's scene: every house the model never trained on, placed by its real price (across) and what the model says
// (up). With no trees they all sit at the average. Each tree moves them a little, and they climb onto the line.
export default function climb(s) {
  const { THREE, live, root, tick, label, plain, tilt, night, INK, path, lite } = s;
  const D = live.houses;
  if (!D) return;
  const { n, rounds, x, z, at } = D;
  const group = new THREE.Group();
  const S = 5.6;
  const M = new THREE.Matrix4();
  const Q = new THREE.Quaternion();
  const P = new THREE.Vector3();
  const V = new THREE.Vector3();
  const K = new THREE.Color();
  const far = new THREE.Color(night ? '#ff7a59' : '#e2532f');
  const near = new THREE.Color(night ? '#7fa2ff' : '#3557c9');
  root.add(group);
  tilt(0.16);
  group.rotation.y = -0.42;
  const pos = (v) => (v - 0.5) * S;
  const dots = plain(
    new THREE.InstancedMesh(
      new THREE.IcosahedronGeometry(1, lite ? 1 : 2),
      new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0 }),
      n,
    ),
  );
  dots.frustumCulled = false;
  dots.userData.loose = true;
  group.add(dots);
  // the sheet where a guess equals the real price, and the walls it stands between
  const sheet = plain(
    new THREE.Mesh(
      new THREE.PlaneGeometry(S * Math.SQRT2, 3),
      new THREE.MeshBasicMaterial({
        color: near,
        transparent: true,
        opacity: night ? 0.16 : 0.1,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    ),
  );
  sheet.quaternion.setFromRotationMatrix(
    new THREE.Matrix4().makeBasis(
      new THREE.Vector3(1, 1, 0).normalize(),
      new THREE.Vector3(0, 0, 1),
      new THREE.Vector3(1, -1, 0).normalize(),
    ),
  );
  group.add(sheet);
  for (const k of [-1.5, 1.5])
    group.add(
      path(
        [
          [-S / 2, -S / 2, k],
          [S / 2, S / 2, k],
        ],
        near,
        0.8,
      ),
    );
  group.add(
    path(
      [
        [-S / 2, S / 2, -1.5],
        [-S / 2, -S / 2, -1.5],
        [S / 2, -S / 2, -1.5],
      ],
      INK,
      0.45,
    ),
    path(
      [
        [-S / 2, -S / 2, -1.5],
        [-S / 2, -S / 2, 1.5],
        [S / 2, -S / 2, 1.5],
      ],
      INK,
      0.25,
    ),
  );
  const top = new THREE.Object3D();
  const side = new THREE.Object3D();
  const end = new THREE.Object3D();
  top.position.set(-S / 2, S / 2, -1.5);
  side.position.set(S / 2, -S / 2, 1.5);
  end.position.set(S / 2, S / 2, 1.5);
  group.add(top, side, end);
  label('Guess', top, { dy: -14 });
  label('Real price', side, { dy: 16 });
  label('Exactly right', end, { dy: -14 });
  let u = 0;
  let rest = 0;
  const now = new Float32Array(n);
  tick.push((t, dt) => {
    if (live.restart) {
      u = 0;
      rest = 0;
      live.restart = false;
    }
    if (live.hold === undefined) {
      if (u < 1) u = Math.min(1, u + dt / 9);
      else if ((rest += dt) > 5) {
        u = 0;
        rest = 0;
      }
    } else u += (Math.sqrt(live.hold / rounds) - u) * Math.min(1, dt * 5);
    const r = u * u * rounds;
    const a = Math.min(rounds, Math.floor(r));
    const b = Math.min(rounds, a + 1);
    const k = r - a;
    live.at?.(Math.round(r));
    for (let i = 0; i < n; i++) {
      const y = at[a * n + i] * (1 - k) + at[b * n + i] * k;
      const miss = Math.min(1, Math.abs(y - x[i]) * 4.5);
      now[i] = y;
      dots.setMatrixAt(i, M.compose(P.set(pos(x[i]), pos(y), (z[i] - 0.5) * 2.7), Q, V.setScalar(0.052 + miss * 0.03)));
      dots.setColorAt(i, K.copy(near).lerp(far, miss));
    }
    dots.instanceMatrix.needsUpdate = dots.instanceColor.needsUpdate = true;
    group.rotation.y = -0.42 + Math.sin(t * 0.22) * 0.12;
  });
}
