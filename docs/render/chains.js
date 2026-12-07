// PHYSICS CHAINS (2026-12-06; Raven: "Amatsu has appendages that are straightened out to extreme lengths on its face").
// The game simulates some bones -- whiskers, ear and fin tips, manes, tails' ends -- from the monster's <id>.chain.48
// file, and their motion tracks are empty, so with the clip alone they sat at bind: Amatsu's whiskers 29 m straight out
// to each side. monsters.json `chains` (tools\chain.py -> scripts/build_viewer.py) lists each chain's bones, top to end,
// and the file's settings: g gravity (m/s^2, model space), d damping, k springForce, a angle limit per node (rad),
// gc gravity coefficient per node.
//
// A STAND-IN, not the game's solver (its meaning of each setting is NOT read): Verlet particles at the bones, stepped
// at 60 Hz. The top bone follows the animation; each link below falls under gravity, loses `d` of its velocity a step,
// turns `k` of the way back toward its rest angle relative to its parent (all three floored / scaled: K_MIN below), keeps its length, and stays inside a cone
// of `a` around that rest direction. It lies on the floor; no collisions with the body. The bones are then turned to point along the particles.
// Run after pose.step() every frame; bones the clip does not drive are put back to their rest first, so nothing accumulates.
//
// REST (2026-12-06; Raven: "the whiskers are still very line and its head apendeges feel off still"): a chain's bind is
// not how it hangs -- Amatsu's whiskers bind straight out sideways. `r` (tools\chain.py's REST SHAPE) is the first-frame
// rotation of each bone from the one clip that animates it (em058_00_03025 trails the whiskers back along the body), and
// a bone the current clip leaves alone is put there rather than at bind, so that shape is what the sim springs back to.
import * as THREE from 'three';
import { gidBonesOf } from './skeleton.js';

const STEP = 1 / 60, MAX_STEPS = 6;
// TUNED, not read (2026-12-06, same report): the file's own values taken as they stand hung every soft chain straight
// down -- Amatsu's ears (springForce 0.0005, damping 0.0022, gravity -3) drooped 60 - 125 degrees per link, like legs,
// and the whisker tips the same, where the game shows them sweeping back. So the reference shape (rest, else bind) is
// taken as already hanging, and the sim only adds lag and sway: every chain springs back at least K_MIN a step, loses
// at least D_MIN of its velocity a step, and feels G_SCALE of its gravity (a degree or two of sag per link).
//
// LINKS (2026-12-06; Raven: "Somnacath's head flaps like Amatsu's whisters are not reacting to physics and this remain
// stiff"). Somnacanth's fins stood as one rigid wall, fully spread, where the game folds them back like hair. Its
// chain file ties the fins' ribs to each other (monsters.json `chainLinks`, tools\chain.py's LINKS; Somnacanth and
// Aurora Somnacanth alone hold any): a pair of linked bones may sit no closer than `shrink` and no further than
// `expand` of their distance AT BIND. The clips turn the fins' base bones well apart, so the links are what folds
// the fan: with them it is about half as wide and sweeps back over the body. Linked chains are stepped together, a
// link pass after each step; every other chain runs exactly as before.
// NOT the cause, tried first and taken back: softer floors (K_MIN 0.012, D_MIN 0.03). The fins already flexed 2 - 21
// degrees a link through the idle clip with the floors below; softer only made them slow (12 s to settle).
const K_MIN = 0.05, D_MIN = 0.1, G_SCALE = 0.25;
const _a = new THREE.Vector3(), _b = new THREE.Vector3(), _c = new THREE.Vector3(), _d = new THREE.Vector3();
const _e = new THREE.Vector3(), _f = new THREE.Vector3();
const _q = new THREE.Quaternion(), _pq = new THREE.Quaternion(), _wq = new THREE.Quaternion(), _s = new THREE.Vector3();

export class Chains {
  constructor(){ this.list = []; this.links = []; this.root = null; this.on = true; this.last = 0; this.floor = -Infinity; }

  // root: the mounted model; e: its monsters.json entry
  attach(root, e){
    this.list = []; this.links = []; this.root = root || null; this.last = 0;
    if (!root || !e || !Array.isArray(e.chains)) return;
    const byGid = new Map(gidBonesOf(root).map(x => [x.gid, x.node]));
    // the bones no vertex binds to (a chain's end) are not in the skin: found by their three.js name
    const named = new Map((e.boneNodes || []).filter(x => !x[2]).map(x => [x[1], x[0]]));
    const find = gid => byGid.get(gid) || (named.has(gid) ? root.getObjectByName(named.get(gid)) : null) || null;
    for (const c of e.chains){
      const nodes = c.b.map(find);
      if (nodes.length < 2 || nodes.some(n => !n)) continue;
      // each node must hang below the one before it, or turning one would not carry the next
      if (nodes.some((n, i) => i && n.parent !== nodes[i - 1])) continue;
      const n = nodes.length;
      this.list.push({
        gids: c.b, nodes, bind: nodes.map(x => x.quaternion.clone()),
        rest: nodes.map((x, i) => (c.r && c.r[i]) ? new THREE.Quaternion(...c.r[i]).normalize() : x.quaternion.clone()),
        g: new THREE.Vector3(...(c.g || [0, -9.8, 0])), d: +c.d || 0, k: +c.k || 0,
        lim: c.a || [], gc: c.gc || [],
        // THE LIMIT CONE'S CENTRE for each bone, in its PARENT's frame: the file's direction (`q`, tools/chain.py's
        // LIMIT DIRECTION: a rotation of X, in the bone's own bind frame) turned by the bone's bind rotation. Used
        // only when the direction the bone hangs from (its rest, else bind) lies inside that cone; otherwise the
        // cone is taken about the reference direction, as before -- Amatsu's whiskers rest far outside their bind
        // cones, and the build leaves `q` out for hinge limits, where the direction is not a cone's centre.
        axis: nodes.map((x, i) => {
          if (!(c.q && c.q[i]) || i + 1 >= n) return null;
          const ax = new THREE.Vector3(1, 0, 0).applyQuaternion(new THREE.Quaternion(...c.q[i]).normalize()).applyQuaternion(x.quaternion);
          const rq = (c.r && c.r[i]) ? new THREE.Quaternion(...c.r[i]).normalize() : x.quaternion;
          const ref = nodes[i + 1].position.clone().normalize().applyQuaternion(rq);
          return ax.angleTo(ref) <= ((c.a && c.a[i]) ?? Math.PI / 2) + 0.03 ? ax : null;
        }),
        wq: Array.from({ length: n }, () => new THREE.Quaternion()),
        p: Array.from({ length: n }, () => new THREE.Vector3()),
        prev: Array.from({ length: n }, () => new THREE.Vector3()),
        anim: Array.from({ length: n }, () => new THREE.Vector3()),
        len: new Float32Array(n), init: false, linked: false,
      });
    }
    // THE LINKS: [end bone of chain A, end bone of chain B, skipA, skipB, shrink, expand]. Bone skipA + i of A is
    // paired with bone skipB + i of B (INFERRED: it gives neighbouring ribs, the same left and right), and their
    // distance is measured here, at bind -- attach() runs on the freshly mounted model, before any clip poses it.
    const byEnd = new Map(this.list.map(ch => [ch.gids[ch.gids.length - 1], ch]));
    root.updateMatrixWorld(true);
    root.getWorldScale(_s); const sc0 = _s.y || 1;
    for (const [ea, eb, sa, sb, lo, hi] of (Array.isArray(e.chainLinks) ? e.chainLinks : [])){
      const A = byEnd.get(ea), B = byEnd.get(eb);
      if (!A || !B || A === B) continue;
      const pairs = [];
      for (let i = 0; sa + i < A.nodes.length && sb + i < B.nodes.length; i++){
        if (!(sa + i) && !(sb + i)) continue;                                  // both tops follow the animation
        pairs.push([sa + i, sb + i, A.nodes[sa + i].getWorldPosition(_a).distanceTo(B.nodes[sb + i].getWorldPosition(_b)) / sc0]);
      }
      if (!pairs.length) continue;
      A.linked = B.linked = true;
      this.links.push({ A, B, pairs, lo, hi });
    }
  }

  reset(){ for (const ch of this.list) ch.init = false; this.last = 0; }

  // driven: the gids the playing clip has rotation tracks for (pose.tracked), or null when nothing plays;
  // floor: the ground's world height -- a chain lies on it rather than through it (the only collision here)
  step(driven, floor){
    this.floor = Number.isFinite(floor) ? floor : -Infinity;
    if (!this.root || !this.list.length) return;
    const now = performance.now() / 1000;
    const dt = this.last ? Math.min(now - this.last, 0.1) : STEP;
    this.last = now;
    // undriven bones back to their rest: they keep this frame's result otherwise, and the next would build on it
    for (const ch of this.list){
      ch.nodes.forEach((n, i) => { if (!driven || !driven.has(ch.gids[i])) n.quaternion.copy(ch.rest[i]); });
      ch.drv = !!driven && ch.gids.some((g, i) => i && driven.has(g));   // the clip poses this chain itself
    }
    if (!this.on) return;
    this.root.updateMatrixWorld(true);
    this.root.getWorldScale(_s); const sc = _s.y || 1;
    const steps = Math.max(1, Math.min(MAX_STEPS, Math.round(dt / STEP)));
    for (const ch of this.list) if (!ch.linked){ this.begin(ch); for (let s = 0; s < steps; s++) this.sub(ch, sc); this.pose(ch); }
    if (!this.links.length) return;
    // the linked chains (a fan's ribs) together: each step, then the links, so no rib runs ahead of its neighbours
    const linked = this.list.filter(ch => ch.linked);
    for (const ch of linked) this.begin(ch);
    for (let s = 0; s < steps; s++){
      for (const ch of linked) this.sub(ch, sc);
      this.link(sc);
    }
    for (const ch of linked) this.pose(ch);
  }

  // the links between chains: a pair too far apart or too close is moved back into its range, half each (all of it
  // when the other end is a chain's top, which follows the animation). Like the spring and the cone, it gives no speed.
  // A link to a chain the clip poses itself is left alone: there the animation has the fan (Somnacanth's flare
  // clips hold the ribs 0.5 - 1.35 of their bind spacing, about what the links allow), and it plays as it did.
  link(sc){
    for (const l of this.links) for (const [ia, ib, d0] of l.pairs){
      if (l.A.drv || l.B.drv) break;
      const pa = l.A.p[ia], pb = l.B.p[ib];
      _d.subVectors(pb, pa);
      const len = _d.length();
      if (len < 1e-9) continue;
      const want = Math.min(Math.max(len, l.lo * d0 * sc), l.hi * d0 * sc);
      if (want === len) continue;
      _d.multiplyScalar((len - want) / len);
      const wa = ia ? (ib ? 0.5 : 1) : 0, wb = ib ? (ia ? 0.5 : 1) : 0;
      pa.addScaledVector(_d, wa); l.A.prev[ia].addScaledVector(_d, wa);
      pb.addScaledVector(_d, -wb); l.B.prev[ib].addScaledVector(_d, -wb);
    }
  }

  // where the animation has the chain this frame
  begin(ch){
    const { nodes, p, prev, anim, len } = ch, n = nodes.length;
    for (let i = 0; i < n; i++) nodes[i].getWorldPosition(anim[i]);
    // the world rotation of each bone's parent as animated, before the sim turns anything: the frame its cone sits in
    for (let i = 0; i < n; i++) (i ? nodes[i - 1] : nodes[0].parent).getWorldQuaternion(ch.wq[i]);
    if (!ch.init){
      for (let i = 0; i < n; i++){ p[i].copy(anim[i]); prev[i].copy(anim[i]); if (i) len[i] = anim[i].distanceTo(anim[i - 1]); }
      ch.init = true;
    }
  }

  // one 60 Hz step of one chain
  sub(ch, sc){
    const { p, prev, anim, len } = ch, n = ch.nodes.length;
    // springForce: a fraction per 60 Hz step that each link turns back toward its rest angle RELATIVE TO ITS PARENT.
    // INFERRED from the look, not read: pulling each particle toward its absolute animated position held Amatsu's
    // whiskers straight (per step) or let Rathalos' folded wings sag to the floor (per second). Parent-relative, with
    // the floors above (K_MIN, D_MIN, G_SCALE), every chain keeps close to its reference shape and lags behind motion.
    const damp = 1 - Math.min(Math.max(ch.d, D_MIN), 1), k = Math.min(Math.max(ch.k, K_MIN), 1);
    p[0].copy(anim[0]); prev[0].copy(anim[0]);
    for (let i = 1; i < n; i++){
      _a.subVectors(p[i], prev[i]).multiplyScalar(damp);                 // velocity, damped
      prev[i].copy(p[i]);
      _b.copy(ch.g).multiplyScalar(G_SCALE * sc * STEP * STEP * (ch.gc[i] ?? 1));  // gravity, in scene units
      p[i].add(_a).add(_b);
    }
    // lengths and cones, parent first: the reference direction of a link is the animated one, turned by however
    // far the link above it has been turned, so the cones stack down the chain the way joint limits do
    _q.identity();
    for (let i = 1; i < n; i++){
      _c.subVectors(anim[i], anim[i - 1]).normalize().applyQuaternion(_q);   // the reference direction
      _d.subVectors(p[i], p[i - 1]);
      const l = _d.length();
      if (l < 1e-6) _d.copy(_c); else _d.divideScalar(l);
      _e.copy(_d);                                                        // the free direction
      _d.lerp(_c, k).normalize();                                         // the spring, toward the reference
      // the cone: round, `a` wide, about the file's own direction for this bone (carried by the turn of the link
      // above, as its parent bone is); about the reference direction when the file gives none, and on a chain the
      // clip poses itself -- Somnacanth's animated fins sit outside those cones, and were pulled 2 - 3 m off the clip
      const ax = ch.drv ? null : ch.axis[i - 1];
      if (ax) _f.copy(ax).applyQuaternion(ch.wq[i - 1]).applyQuaternion(_q).normalize(); else _f.copy(_c);
      const lim = ch.lim[i - 1] ?? Math.PI / 2;
      const ang = _f.angleTo(_d);
      if (ang > lim && ang > 1e-6){
        _a.crossVectors(_f, _d);
        if (_a.lengthSq() < 1e-12) _a.set(0, 1, 0).cross(_f);
        _d.copy(_f).applyAxisAngle(_a.normalize(), lim);
      }
      p[i].copy(p[i - 1]).addScaledVector(_d, len[i]);
      // the spring, the cone and the floor MOVE the particle but give it no speed (prev moves the same): taken as
      // velocity, each link's correction swung the next one further, and Amatsu's whisker tips whipped through
      // 40 - 130 degrees every second. Only the length keeps its PBD velocity -- that is how the head's motion
      // reaches the tip.
      prev[i].addScaledVector(_d, len[i]).addScaledVector(_e, -len[i]);
      if (p[i].y < this.floor){ prev[i].y += this.floor - p[i].y; p[i].y = this.floor; }
      // the turn this link took, for the next link's reference
      _pq.setFromUnitVectors(_b.subVectors(anim[i], anim[i - 1]).normalize(), _d);
      _q.copy(_pq);
    }
  }

  // turn the bones to the particles, top down: each one so that its child lands on the next particle
  pose(ch){
    const { nodes, p } = ch, n = nodes.length;
    for (let i = 0; i < n - 1; i++){
      const node = nodes[i];
      node.updateWorldMatrix(true, false);
      node.getWorldPosition(_a);
      nodes[i + 1].updateWorldMatrix(false, false);
      nodes[i + 1].getWorldPosition(_b);
      _c.subVectors(_b, _a); _d.subVectors(p[i + 1], _a);
      if (_c.lengthSq() < 1e-12 || _d.lengthSq() < 1e-12) continue;
      _q.setFromUnitVectors(_c.normalize(), _d.normalize());
      node.getWorldQuaternion(_wq);
      _wq.premultiply(_q);
      node.parent.getWorldQuaternion(_pq);
      node.quaternion.copy(_pq.invert().multiply(_wq));
      node.updateMatrixWorld(true);
    }
  }
}
