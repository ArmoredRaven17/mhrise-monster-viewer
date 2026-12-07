// MH World monsters: the model and its materials, read from docs/monsters.json and the glb itself.
// Forked from the MHFU Monster Viewer's render/monster.js; loadMonster and the mesh groups are MHW's own,
// the rest (texture cache trim, release, bind restore, gap detection, the hit-zone drawing) is that file's.
//
// MHW's shading is NOT decoded. Each mesh is a plain three.js MeshStandardMaterial (metalness 0, roughness 1,
// double-sided: what the converter writes) with the material file's tAlbedoMap as its colour and tNormalMap as
// its normal map. The RMT, emissive and the shader's own parameters are not bound, and nothing here stands in
// for the game's shader -- except Brachydios' slime, whose two shaders are read (stateBlend, below). From the material record (`extras.mrl`, MHW-Extract\tools\mrl3.py; INFERRED): a solid
// material cuts its albedo alpha at the record's reference (glTF MASK, set by the converter), the overlay
// layers blend (BLEND), and a blend-2 layer is drawn here (the eye's reflection shell, below).
//
// Every mesh node carries the converter's extras (MHW-Extract\tools\convert.py): `group`, the MOD3 mesh group,
// and `flags`, the mesh record's flags. Flag bit 1 clear marks the damage-overlay meshes (INFERRED: they are the
// `*_damage` material meshes in groups 200-204); they are the Parts panel's effect layers, off at spawn.
import * as THREE from 'three';
import { loadGlb, getTexture, loader, poseCache, bust, texCache } from './assets.js';
import { skeletonClone, gidBonesOf } from './skeleton.js';
import { allMats } from './material.js';

// every material a monster mesh was given (the debug knobs walk this)
export const monsterMats = [];

// Unmounting a monster has to give its materials back: both registries are plain arrays that would
// otherwise only grow, a wireframe toggle would walk materials nobody can see, and the GPU would keep
// every shader program alive. Textures are NOT disposed: the asset cache shares them between monsters.
// THE TEXTURE CACHE, TRIMMED BY A SETTING -- the MHGU Monster Viewer's, copied so the viewers stay consistent
// (Raven, relayed by the MHGU Monster Viewer agent 2026-10-12: "But I want the viewers to be consistent"). GU: Raven,
// 2026-10-11, "Instead of dropping caching, let's have it as a setting. This way users with less RAM or dedicated GPUs,
// can reduce the cache for less resource use", the control "Save Resources <------|------> Faster Loading", its unit
// the MONSTER. assets.js's getTexture keeps every map it ever loaded (texCache) for the page's life. After each mount
// the textures the monster's own meshes use are recorded against it; `keep` is how many recently viewed monsters keep
// theirs (Infinity = all, as before). A map is dropped only when it belongs to no kept monster and no mounted mesh uses
// it, and only if it was ever seen on a monster. A dropped map is disposed (its GPU copy freed) and taken out of the
// cache; viewing that monster again loads it anew. The trim works on the TEXTURE OBJECTS each monster's meshes used,
// not on cache keys (GU found getTexture's lack of in-flight dedupe making extra copies the cache never held).
const texUse = new Map();          // monster id -> Set of Texture objects its meshes used (most recent last)
function texturesOf(roots){
  const out = new Set();
  const add = v => { if (v && v.isTexture) out.add(v); };
  const uniforms = u => { if (u) for (const k in u) add(u[k] && u[k].value); };
  for (const root of roots) if (root) root.traverse(o => {
    if (!(o.isMesh || o.isSkinnedMesh)) return;
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    for (const m of mats){
      if (!m) continue;
      for (const k in m) add(m[k]);                // map, emissiveMap, matcap ...
      uniforms(m.uniforms);
      uniforms((m.userData || {}).u);              // material.js's own uniform block (uEnv, uSpec)
      uniforms(((m.userData || {}).state || {}).u);  // the slime's maps (stateBlend)
    }
  });
  return out;
}
export function trimTextureCache(roots, monId, keep){
  const used = texturesOf(roots);
  if (monId){ texUse.delete(monId); texUse.set(monId, used); }
  if (!(keep >= 1) || keep === Infinity) return { dropped: 0, cached: texCache.size, monsters: texUse.size };
  // the last `keep` monsters viewed (the mounted one among them) keep their maps; the older ones' are freed
  const ids = [...texUse.keys()];
  const old = ids.slice(0, Math.max(0, ids.length - keep));
  const keepTex = new Set(used);
  for (const id of ids.slice(old.length)) for (const t of texUse.get(id)) keepTex.add(t);
  const free = new Set();
  for (const id of old){ for (const t of texUse.get(id)) if (!keepTex.has(t)) free.add(t); texUse.delete(id); }
  for (const [key, t] of [...texCache]) if (free.has(t)) texCache.delete(key);   // the next view loads it anew
  for (const t of free) t.dispose();
  return { dropped: free.size, cached: texCache.size, monsters: texUse.size };
}
export function releaseMonster(root){
  if (!root) return;
  const mine = new Set(root.userData.mats || []);
  root.traverse(o => {
    if (!(o.isMesh || o.isSkinnedMesh)) return;
    if (o.material) mine.add(o.material);
    if (o.geometry) o.geometry.dispose();
    // its skeleton's bone texture (skeletonClone makes one per mount) was never freed: measured 2026-10-12, one
    // remount of Rathian left 14 more textures alive, exactly her skeletons that own one (GU's fix, its point 3)
    if (o.isSkinnedMesh && o.skeleton) o.skeleton.dispose();
  });
  for (const m of mine){
    let i = monsterMats.indexOf(m); if (i >= 0) monsterMats.splice(i, 1);
    i = allMats.indexOf(m); if (i >= 0) allMats.splice(i, 1);
    m.dispose();
  }
}

// ---- part visibility: MHW's mesh groups ----------------------------------------------------------
// The groups the Parts panel has switched off (a Set of MOD3 group ids), and whether the effect layers -- the
// damage overlays, the meshes not shown at spawn -- draw. A mesh draws when its group is on and it is shown at
// spawn or the layers are on. Which group the game switches for a part break is not read yet; the panel's rows
// are the groups themselves, by id.
export function applyMeshGroups(root, off, effects){
  root.traverse(o => {
    if (!(o.isMesh || o.isSkinnedMesh)) return;
    o.visible = !off.has(o.userData.part) && (o.userData.shownAtSpawn || !!effects);
  });
}
export function groupLabel(g){
  const on = g.filter(e => e[1]).map(e => e[0]), off = g.filter(e => !e[1]).map(e => e[0]);
  return (on.length ? 'on ' + on.join(', ') : '') + (on.length && off.length ? '  /  ' : '') + (off.length ? 'off ' + off.join(', ') : '');
}

// ---- borrowed motion lists -------------------------------------------------------------------
// A monster may play another monster's motion list. The file is converted onto its OWNER's model, so
// its tracks carry the owner's node names, "<localIndex>:<globalBoneId>" -- and three.js STRIPS the
// colon, so "10:6" and "1:06" both arrive as "106" and the id cannot be worked out here. The build
// therefore ships a borrowed list's `remap` (sanitised name -> sanitised name) and each track is
// renamed onto this model; a bone the borrower does not have is dropped, as the game ignores it. A list
// with no `remap` (every MH3U list today, `shared: false`) plays as it is.
export async function clipFor(list, clipName, modelUrl){
  let anim = poseCache.get('anim:' + list.file);
  if (!anim){ anim = await loader.loadAsync(bust(list.file)); poseCache.set('anim:' + list.file, anim); }
  const src = THREE.AnimationClip.findByName(anim.animations, clipName);
  if (!src) return null;
  const remap = list.remap;
  if (!remap || !Object.keys(remap).length) return src;
  const key = 'retarget:' + modelUrl + ':' + list.file + ':' + clipName;
  const cached = poseCache.get(key);
  if (cached) return cached;
  const model = await loadGlb(modelUrl, modelUrl);
  const have = new Set();
  model.scene.traverse(o => { if (o.name) have.add(o.name); });
  const out = src.clone(), keep = [];
  let moved = 0, lost = 0;
  for (const t of out.tracks){
    const dot = t.name.lastIndexOf('.');
    const node = t.name.slice(0, dot), prop = t.name.slice(dot);
    if (have.has(node)){ keep.push(t); continue; }
    let want = remap[node];
    // THE "_s" TWINS: `remap` names the base bones only, and a leaf follows its base bone's local-index
    // change exactly -- so the mapping is the base's with the suffix put back. They carry the joint SCALE
    // tracks, which the pose driver applies.
    if (!want && node.endsWith('_s')){
      const base = remap[node.slice(0, -2)];
      if (base) want = base + '_s';
    }
    if (want && have.has(want)){ t.name = want + prop; moved++; keep.push(t); }
    else lost++;
  }
  out.tracks = keep;
  out.userData = { retargeted: moved, unresolved: lost };
  poseCache.set(key, out);
  return out;
}

// ---- the state blend: Brachydios' slime ------------------------------------------------------
// READ FROM THE GAME'S OWN SHADERS: the pixel shaders of EM063_Mt (Brachydios) and BTK001_Mt (Raging Brachydios)
// in system/shader/ShaderPackage.sdf, disassembled (D3DDisassemble), with their constant buffers named by the
// shaders' reflection data (MHW-Extract\tools\mrl3.py cb_layouts). The slime ("nenkin") is not a mesh of its own
// as in GU: the body material carries it in four more maps -- tPartsMaskMap (four region masks, R G B A),
// tAlbedoBlendMap (the slime colour; its alpha the ORDER in which slime spreads), tEmissiveMap (the slime's glow)
// and tFxMap (blue: a per-texel phase for the glow's pulse) -- and eight weights the game sets at run time,
// fPartsMaskA..D, X..W, all 0 in the material file. The vertex shader picks a weight per mask channel by side:
// model x < 0 takes A C X Z (R G B A), x >= 0 takes B D Y W. Per texel, with m the largest weight x mask:
//   Brachydios (EM063):  cover c = smoothstep of sat((a + k - (k + 1)(1 - m)) / k), a the blend map alpha,
//                        k = fBlendBaseMapFactor.w; albedo = mix(albedo, blend.rgb x fBlendBaseMapFactor.rgb, c);
//                        glow = emissive x c x fEmissiveMapFactor x pulse. m grows the slime from its seeds.
//   Raging (BTK001):     cover c as above with fAlbedoBlend (0.8) in place of m, so the slime is always on;
//                        m instead turns the slime colour toward fBlendBaseMapFactor.rgb (dark red), and the
//                        glow takes the final albedo's colour (bBaseColorEmissive).
//   pulse: 1 + (fAnimEmitMin - 1)(sin(phase) / 2 + 1/2), phase = (fAnimEmitSpeed t + fx.b) fAnimEmitWave.
// Not drawn: the blend's add-normal map and its small UV ripple, and the slime's metal / roughness factors (the
// viewer has no game lighting). The weights the game sets per state are not read: the Parts panel sets them.
export const stateTime = { value: 0 };
export function setStateTime(t){ stateTime.value = t; playMaterialParams(t); }
const STATE_KIND = { EM063_Mt: 'grow', BTK001_Mt: 'tint' };
function stateBlend(mat, x, jobs){
  const cb = x.mrl.cb, kind = STATE_KIND[x.mrl.type];
  const v4 = a => new THREE.Vector4(a[0], a[1], a[2], a[3]);
  const u = {
    tParts: { value: null }, tBlend: { value: null }, tFx: { value: null }, tEm: { value: null },
    uNeg: { value: v4([cb.fPartsMaskA, cb.fPartsMaskC, cb.fPartsMaskX, cb.fPartsMaskZ]) },
    uPos: { value: v4([cb.fPartsMaskB, cb.fPartsMaskD, cb.fPartsMaskY, cb.fPartsMaskW]) },
    uBase: { value: v4(cb.fBlendBaseMapFactor) },
    uEmF: { value: new THREE.Vector3(...cb.fEmissiveMapFactor) },
    uCover: { value: cb.fAlbedoBlend },
    uAnim: { value: v4([cb.fAnimEmitMin, cb.fAnimEmitSpeed, cb.fAnimEmitWave, cb.bUseWaveEmit ? 1 : 0]) },
    uBaseEm: { value: cb.bBaseColorEmissive ? 1 : 0 },
    uTime: stateTime,
  };
  // used: the mask channels that mark anything (the build's partsUsed), the Parts panel's rows
  mat.userData.state = { kind, u, used: x.partsUsed || [0, 1, 2, 3] };
  for (const [slot, key, lin] of [['parts', 'tParts', true], ['blend', 'tBlend', false], ['fx', 'tFx', true], ['emissive', 'tEm', false]])
    if (x[slot]) jobs.push(getTexture(x[slot], lin ? { linear: true } : {}).then(t => { u[key].value = t; }));
  mat.customProgramCacheKey = () => 'state-' + kind;
  mat.onBeforeCompile = sh => {
    Object.assign(sh.uniforms, u);
    sh.vertexShader = 'varying float vSide;\n' + sh.vertexShader.replace('#include <begin_vertex>',
      '#include <begin_vertex>\n  vSide = position.x >= 0.0 ? 1.0 : 0.0;');
    sh.fragmentShader = `varying float vSide;
uniform sampler2D tParts, tBlend, tFx, tEm;
uniform vec4 uNeg, uPos, uBase, uAnim;
uniform vec3 uEmF;
uniform float uCover, uBaseEm, uTime;
` + sh.fragmentShader
      .replace('#include <map_fragment>', `#include <map_fragment>
  vec4 sW = mix(uNeg, uPos, vSide) * texture2D(tParts, vMapUv);
  float sM = max(max(sW.x, sW.y), max(sW.z, sW.w));
  vec4 sB = texture2D(tBlend, vMapUv);
  float sK = max(uBase.w, 1e-4);
  float sC = clamp((sB.a + sK - (sK + 1.0) * (1.0 - ${kind === 'tint' ? 'uCover' : 'sM'})) / sK, 0.0, 1.0);
  sC = sC * sC * (3.0 - 2.0 * sC);
  vec3 sCol = ${kind === 'tint' ? 'mix(sB.rgb, uBase.rgb, sM)' : 'sB.rgb * uBase.rgb'};
  diffuseColor.rgb = mix(diffuseColor.rgb, sCol, sC);`)
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
  float sPh = uAnim.w > 0.5 ? (uAnim.y * uTime + texture2D(tFx, vMapUv).b) * uAnim.z : uAnim.y * uTime;
  float sPulse = 1.0 + (uAnim.x - 1.0) * (sin(sPh) * 0.5 + 0.5);
  vec3 sEm = texture2D(tEm, vMapUv).rgb * sC * uEmF * sPulse;
  totalEmissiveRadiance += uBaseEm > 0.5 ? sEm * diffuseColor.rgb : sEm;`);
  };
}
// the state-blend materials of a mounted model (the Parts panel's slime weights write their uniforms)
export function stateMaterials(root){
  const out = [];
  if (root) root.traverse(o => { if ((o.isMesh || o.isSkinnedMesh) && o.material && o.material.userData.state && !out.includes(o.material)) out.push(o.material); });
  return out;
}
// weights: [A, B, C, D, X, Y, Z, W] (fPartsMask*), as the game's constant buffer orders them
export function setStateWeights(root, w){
  for (const m of stateMaterials(root)){
    m.userData.state.u.uNeg.value.set(w[0], w[2], w[4], w[6]);
    m.userData.state.u.uPos.value.set(w[1], w[3], w[5], w[7]);
  }
}

// ---- Rise effect layers ---------------------------------------------------------------------
// A material on an effect master material (effect_*.mmtr; tools\convert.py extras.fx) has no albedo: an AlphaMap, a
// DetailAlphaMap and a few parameters. Zinogre's charge glow (effect_shine_Alpha.mmtr, group 52) is the only one as of
// 2026-12-06. Drawn as a plain material it was a wall of white cards over the back (Raven: "patches of fur appear
// white"). Drawn here as an ADDITIVE layer: colour = EmitColor x Emissive_Intensity, strength = alpha map x the
// detail mask, the mask's U wobbled by U_Distortion at speed_B and held above B_lowerlimit, the whole pulsing between
// min and max at speed_A. READ: the maps and the parameter values (mdf2). NOT READ: the shader itself, so how the
// game combines them (and the speeds' units) is a stand-in built from the parameter names.
function effectLayer(src, fx, jobs){
  const p = fx.params || {}, one = (k, d) => (p[k] ? p[k][0] : d);
  const c = p.EmitColor || [1, 1, 1], k = one('Emissive_Intensity', 1);
  const u = {
    tMask: { value: null },
    uFx: { value: new THREE.Vector4(one('speed_A', 1), one('speed_B', 1), one('U_Distortion', 0), one('B_lowerlimit', 0)) },
    uRange: { value: new THREE.Vector2(one('min', 1), one('max', 1)) },
    uTime: stateTime,
  };
  const mat = new THREE.MeshBasicMaterial({ name: src.name, color: new THREE.Color(c[0] * k, c[1] * k, c[2] * k),
                                            transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
                                            side: THREE.DoubleSide });
  mat.userData.layer = 'fx';
  mat.userData.fx = fx;
  jobs.push(getTexture(fx.alpha).then(t => { mat.map = t; mat.needsUpdate = true; }));
  if (fx.mask) jobs.push(getTexture(fx.mask).then(t => { u.tMask.value = t; }));
  mat.customProgramCacheKey = () => 'rise-fx-' + (fx.mask ? 'm' : '');
  mat.onBeforeCompile = sh => {
    Object.assign(sh.uniforms, u);
    sh.fragmentShader = `uniform sampler2D tMask;
uniform vec4 uFx;
uniform vec2 uRange;
uniform float uTime;
` + sh.fragmentShader.replace('#include <map_fragment>', `
  float fA = texture2D(map, vMapUv).r;
  ${fx.mask ? `vec2 fUv = vMapUv + vec2(uFx.z * sin(uTime * uFx.y + vMapUv.y * 6.2832), 0.0);
  float fM = max(uFx.w, texture2D(tMask, fUv).r);` : 'float fM = 1.0;'}
  float fP = mix(uRange.x, uRange.y, 0.5 + 0.5 * sin(uTime * uFx.x));
  diffuseColor.a *= fA * fM * fP;`);
  };
  return mat;
}

// ---- Rise fur colour ------------------------------------------------------------------------
// A fur material's albedo is a grey strand atlas; its colour is HairBlendMap, sampled through the mesh's second UV set
// (tools\convert.py extras.hair: the map, Hair_Blend, the atlas's mean brightness). Drawn here as the hair map's colour
// times the strands' brightness relative to their mean (so the strand detail stays and the average is the hair
// colour), mixed in by Hair_Blend. A stand-in: the game's fur shader (roots / tips, Fur_ColorBlend) is not read.
// Before 2026-12-06 the fur drew in the grey atlas alone: white patches (Raven: "patches of fur appear white").
function hairBlend(mat, hair, jobs){
  const lin = c => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
  const u = { tHair: { value: null }, uHair: { value: new THREE.Vector2(hair.blend, Math.max(1e-3, lin(hair.strand || 0.5))) } };
  jobs.push(getTexture(hair.map).then(t => { u.tHair.value = t; }));
  mat.userData.hair = hair;
  mat.customProgramCacheKey = () => 'rise-hair';
  mat.onBeforeCompile = sh => {
    Object.assign(sh.uniforms, u);
    sh.vertexShader = '#ifndef USE_UV1\nattribute vec2 uv1;\n#endif\nvarying vec2 vHairUv;\n' +
      sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n  vHairUv = uv1;');
    sh.fragmentShader = 'uniform sampler2D tHair;\nuniform vec2 uHair;\nvarying vec2 vHairUv;\n' +
      sh.fragmentShader.replace('#include <map_fragment>', `#include <map_fragment>
  vec3 hCol = texture2D(tHair, vHairUv).rgb * clamp(diffuseColor.rgb / uHair.y, 0.0, 2.0);
  diffuseColor.rgb = mix(diffuseColor.rgb, hCol, uHair.x);`);
  };
}

// ---- Rise played material parameters ----------------------------------------------------------
// The game does not leave a monster's glow in its material file: it PLAYS material parameters from the monster's
// material_param_change files (tools/matanim.py: which parameter of which material, and keyed curves, grouped into
// states). tools/convert.py puts them on the material (extras.anim: { fps, tracks: the RESTING state's, states:
// { group id: { in, loop, out: { parameter: { frames, keys: [[frame, value | [r, g, b, a]]] } } } } }), and this
// plays them every frame, keys joined by straight lines (the files' interpolation codes are not read). Raven,
// 2026-12-06: "Continue decoding Valstrax effects"; "we also have Risen Crimson Glow that needs work"; then "Crimson
// Glow I believe has more glow effects in addition to what we have now. Risen CG looks pretty rough currently".
// Only the parameters below are drawn; what each does in the game's shader is INFERRED from its name:
//   EmissiveChange_intensity   the strength of the emissive map (extras.emi: Crimson Glow's red jets, chest, mouth)
//   BaseColorParam             the albedo's tint
//   emiColor_G / _B, emiColor_intensity, color_R_futi, futi_val   Risen's state mask (glowLayer below)
//   R_ / G_ALBRGHchange_Intensity, ALBRGHchange_Emi_Color         the burn (glowLayer below)
// GLOW STATES (setGlowState; the page's Parts panel, monsters.json `glow`): the groups switched on play over the
// resting tracks -- a group's `in` once, then its `loop`, or the `in`'s last key held when it has no loop. What
// starts a group in the game is NOT read, nor its `out` played: switching one off drops straight back to rest.
const _k = [0, 0, 0, 0];
function keyAt(tr, frame, hold){
  const ks = tr.keys, f = hold ? Math.min(frame, tr.frames) : (tr.frames > 0 ? frame % tr.frames : 0);
  let i = 0;
  while (i < ks.length - 1 && ks[i + 1][0] <= f) i++;
  const a = ks[i], b = ks[Math.min(i + 1, ks.length - 1)];
  const w = b[0] > a[0] ? Math.min(Math.max((f - a[0]) / (b[0] - a[0]), 0), 1) : 0;
  if (typeof a[1] === 'number') return a[1] + (b[1] - a[1]) * w;
  for (let c = 0; c < 4; c++) _k[c] = a[1][c] + (b[1][c] - a[1][c]) * w;
  return _k;
}
const gu = (m, k) => m.userData.glow && m.userData.glow.u[k];
const set3 = (u, v) => { if (u) u.value.set(v[0], v[1], v[2]); };
const lin1 = v => (v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4));   // a display colour's channel, linear
const PLAYED = {
  // no cap: Crimson Glow's map is pure red, so past 1 it only saturates; the bloom (Effects panel) takes the rest
  EmissiveChange_intensity: (m, v) => { if (m.emissiveMap) m.emissiveIntensity = v; },
  BaseColorParam: (m, v) => m.color.setRGB(v[0], v[1], v[2]),
  emiColor_G: (m, v) => set3(gu(m, 'uEmiG'), v),
  emiColor_B: (m, v) => set3(gu(m, 'uEmiB'), v),
  emiColor_intensity: (m, v) => { const u = gu(m, 'uOver'); if (u) u.value.y = v; },
  color_R_futi: (m, v) => { const u = gu(m, 'uFutiCol'); if (u) u.value.set(lin1(v[0]), lin1(v[1]), lin1(v[2])); },
  futi_val: (m, v) => { const u = gu(m, 'uOver'); if (u) u.value.x = v; },
  R_ALBRGHchange_Intensity: (m, v) => { const u = gu(m, 'uBurn'); if (u) u.value.x = v; },
  G_ALBRGHchange_Intensity: (m, v) => { const u = gu(m, 'uBurn'); if (u) u.value.y = v; },
  ALBRGHchange_Emi_Color: (m, v) => set3(gu(m, 'uBurnEmi'), v),
  // the Risen elders (2026-12-06): Kushala plays the dark skin's colour; Teostra the three tints of its second mask
  color_R: (m, v) => { const u = gu(m, 'uColR'); if (u) u.value.set(lin1(v[0]), lin1(v[1]), lin1(v[2])); },
  color_Mask2_R: (m, v) => { const u = gu(m, 'uM2R'); if (u) u.value.set(lin1(v[0]), lin1(v[1]), lin1(v[2])); },
  color_Mask2_G: (m, v) => { const u = gu(m, 'uM2G'); if (u) u.value.set(lin1(v[0]), lin1(v[1]), lin1(v[2])); },
  color_Mask2_B: (m, v) => { const u = gu(m, 'uM2B'); if (u) u.value.set(lin1(v[0]), lin1(v[1]), lin1(v[2])); },
};
// what a parameter holds when nothing plays it: the material file's own value
function animSetup(mat, x){
  const an = x.anim, o = x.over || {}, b = x.burn || {};
  const names = new Set(Object.keys(an.tracks || {}));
  for (const g in (an.states || {})) for (const ph in an.states[g]) for (const p in an.states[g][ph]) names.add(p);
  const gp = (x.glow && x.glow.params) || {};   // a glow layer's parameters (glowLayer below): played by name
  mat.userData.anim = an;
  mat.userData.animParams = [...names].filter(p => PLAYED[p] || p in gp);
  mat.userData.animDef = {
    ...gp,
    EmissiveChange_intensity: x.emi ? (x.emi.intensity || 0) : 0,
    BaseColorParam: [mat.color.r, mat.color.g, mat.color.b, 1],
    emiColor_G: o.emiG || [0, 0, 0], emiColor_B: o.emiB || [0, 0, 0], emiColor_intensity: o.emiK || 0,
    color_R_futi: o.futiColor || [0, 0, 0], futi_val: o.futi === undefined ? 1 : o.futi,
    color_R: o.colorR || [0, 0, 0],
    color_Mask2_R: (o.m2 && o.m2[0]) || [1, 1, 1], color_Mask2_G: (o.m2 && o.m2[1]) || [1, 1, 1],
    color_Mask2_B: (o.m2 && o.m2[2]) || [1, 1, 1],
    R_ALBRGHchange_Intensity: b.r || 0, G_ALBRGHchange_Intensity: b.g || 0, ALBRGHchange_Emi_Color: b.emi || [0, 0, 0],
  };
}
let glowOn = [];                              // the groups switched on: [{ g: group id, t0: when }]
export function setGlowState(groups){
  const t0 = stateTime.value;
  glowOn = (groups || []).map(g => ({ g: String(g), t0 }));
  playMaterialParams(t0);
}
function playMaterialParams(t){
  for (const m of monsterMats){
    const an = m.userData.anim;
    if (!an) continue;
    const fps = an.fps || 60;
    let dirty = false;
    for (const p of m.userData.animParams){
      let tr = an.tracks && an.tracks[p], frame = t * fps, hold = false;
      for (const on of glowOn){
        const st = an.states && an.states[on.g];
        if (!st) continue;
        const inP = st.in && st.in[p], loopP = st.loop && st.loop[p];
        if (!inP && !loopP) continue;
        const f = Math.max(0, (t - on.t0) * fps);
        const first = st.in && Object.values(st.in)[0], n = first ? first.frames : 0;
        if (inP && f < n){ tr = inP; frame = f; hold = true; }
        else if (loopP){ tr = loopP; frame = Math.max(0, f - n); hold = false; }
        else { tr = inP; frame = n; hold = true; }
      }
      const v = tr ? keyAt(tr, frame, hold) : m.userData.animDef[p];
      if (PLAYED[p]) PLAYED[p](m, v);
      const gv = m.userData.glowVals;
      if (gv && p in gv){
        if (typeof gv[p] === 'number') gv[p] = typeof v === 'number' ? v : v[0];
        else if (typeof v !== 'number'){ gv[p][0] = v[0]; gv[p][1] = v[1]; gv[p][2] = v[2]; if (gv[p].length > 3 && v.length > 3) gv[p][3] = v[3]; }
        dirty = true;
      }
    }
    if (dirty) applyGlow(m);
  }
}

// VALSTRAX'S MASKS (Crimson Glow and Risen; tools/convert.py extras.over, extras.burn). The shaders are NOT read (the
// master material file was not found in the pak by name, 2026-12-06), so both are stand-ins from the parameters'
// names and the masks' channels; the masks, colours and curves themselves are READ.
//
// RISEN'S STATE MASK (em_086_OverMystery.mmtr binds maskMap = em086_08_overcome_CMM). READ by laying each channel
// over the albedo: R the darkened skin (wing arms, back, tail, blades: 23% of the body, mostly 0.7 - 0.98, soft
// edged), G pale highlights, B the red vents. color_R is near black; color_R_futi ("futi" = fuchi, an edge) purple;
// futi_val 0.5 - 0.8 on the body, played, and a constant 1 on the wings, where color_R_futi is not played at all.
//   the skin turns to color_R by the mask's R;
//   the edge glows color_R_futi in a band of the mask's soft rim, 1 - futi_val wide: none at futi_val 1 (the wings),
//   wider as futi_val falls (0.28 in the Risen burst, the rim then red);
//   G and B glow emiColor_G / emiColor_B, times emiColor_intensity.
// WHY THAT READING OF futi_val (INFERRED): the wings hold it at 1 and are never played a color_R_futi, the body is
// played both -- so at 1 the edge colour should do nothing. Two other readings were drawn the same day and dropped:
//   the edge as everything BELOW futi_val, glowing at the colour's raw value: the wings (futi_val 1, the mask mostly
//   under 1) glowed lavender from edge to edge -- Raven: "There is also bright purple marks, which look like a mask
//   to me";
//   the same split as skin colour, not a glow: the wing blades a flat saturated violet, the body's black patches gone.
//
// THE BURN (ALBRGHchange_MSK = *_burn_CMM: R the body's regions, G the wing blades): the albedo turns to
// ALBRGHchange_Color by mask x R_ / G_ALBRGHchange_Intensity (0 at rest, 1.2 - 1.4 charged), and on Risen glows
// ALBRGHchange_Emi_Color by the same weight.
//
// COLOURS: color_R, color_R_futi and ALBRGHchange_Color are taken as display colours and linearised (INFERRED: the
// files store them as bytes / 255; raw, color_R drew the blades as mid-grey slabs, and the edge a pale lavender
// where the file's colour is a deep purple). emiColor_G / _B and ALBRGHchange_Emi_Color are used as they are.
//
// GLOW LAYERS (extras.glow; tools/convert.py glow_layers, which lists the rules and what is not drawn). Raven,
// 2026-12-06: "Review other monsters for for glow effects", "And implement their behaviors". A layer adds
//     map.rgb x mask.channel x colour x (the product of its `kp` parameters) x pulse
// to the emissive. Its parameters start at the material file's values (extras.glow.params) and are PLAYED like any
// other (playMaterialParams -> glowVals -> applyGlow), so the resting tracks and the glow states drive them.
// THE PULSE (a layer with `flow`, a DetailEmissiveMap -- its R is one soft band across the map, its G a ramp along
// each UV island, READ): the band is looked up at u = G x Emissive_Tile + time x Emissive_speed, so the pulse runs
// along each piece; DetailEmissive_dark_Intensity is the floor between pulses. INFERRED, like every rule here: the
// master materials are not read.
// glowGain: one strength for all of them, TUNED by eye -- the game's exposure and bloom are not this page's. At 1
// most resting glows sat under the page's lighting (Magma Almudron's stripes at 0.15 barely showed).
export const glowGain = { value: 3 };
function applyGlow(mat){
  const g = mat.userData.glow, gv = mat.userData.glowVals;
  if (!g || !g.layers) return;
  g.layers.forEach((l, i) => {
    let k = 1;
    for (const p of l.kp) k *= p[0] === '!' ? 1 - (gv[p.slice(1)] || 0) : (gv[p] || 0);
    k = Math.max(k, 0);
    const c = l.cp ? gv[l.cp] : null;
    g.u['uGk' + i].value.set(k * (c ? c[0] : 1), k * (c ? c[1] : 1), k * (c ? c[2] : 1));
    if (l.fp) g.u['uGf' + i].value.set(gv[l.fp[0]], gv[l.fp[1]], Math.min(Math.max(gv[l.fp[2]], 0), 1));
    if (l.cc){ const q = gv[l.cc]; g.u['uGc' + i].value.set(q[0], q[1], q[2], Math.min(Math.max(q[3], 0), 1)); }
  });
}
function glowLayer(mat, x, jobs){
  const over = x.over && x.over.mask ? x.over : null, burn = x.burn && x.burn.mask ? x.burn : null;
  const layers = x.glow && x.glow.layers && x.glow.layers.length ? x.glow.layers : null;
  const lin = c => c.map(v => (v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4)));
  const u = {};
  let gHead = '', gBody = '', gKey = '';
  if (layers){
    const samp = new Map();                       // one sampler per file, shared by the layers that bind it
    const tex = (file, linear) => {
      const key = file + (linear ? '#l' : '');
      if (!samp.has(key)){
        const n = 'tG' + samp.size;
        samp.set(key, n); u[n] = { value: null }; gHead += `uniform sampler2D ${n};\n`;
        jobs.push(getTexture(file, linear ? { linear: true } : undefined).then(t => { u[n].value = t; }));
      }
      return samp.get(key);
    };
    layers.forEach((l, i) => {
      u['uGk' + i] = { value: new THREE.Vector3() };
      gHead += `uniform vec3 uGk${i};\n`;
      let src = `vec3 g = uGk${i};`;
      // `cc` (Gaismagorm's changeDetailEmiColor): the map's glow changes to a played colour by that colour's alpha
      if (l.map && l.cc){
        u['uGc' + i] = { value: new THREE.Vector4(1, 1, 1, 0) };
        gHead += `uniform vec4 uGc${i};\n`;
        src += ` vec3 gm = texture2D(${tex(l.map, !!l.lin)}, vMapUv).rgb; g *= mix(gm, max(gm.r, max(gm.g, gm.b)) * uGc${i}.rgb, uGc${i}.a);`;
      } else
      if (l.map) src += ` g *= texture2D(${tex(l.map, !!l.lin)}, vMapUv).rgb;`;
      if (l.mask) src += ` g *= texture2D(${tex(l.mask, true)}, vMapUv).${'rgb'[l.mc | 0]};`;
      if (l.flow){
        const f = tex(l.flow, true);
        u['uGf' + i] = { value: new THREE.Vector3(1, 0, 0) };
        gHead += `uniform vec3 uGf${i};\n`;
        src += ` g *= mix(uGf${i}.z, 1.0, texture2D(${f}, vec2(texture2D(${f}, vMapUv).g * uGf${i}.x + uGlowT * uGf${i}.y, vMapUv.y)).r);`;
      }
      gBody += `\n  { ${src} gSum += g; }`;
      gKey += '|' + (l.map ? 'm' + samp.get(l.map + (l.lin ? '#l' : '')) : '') + (l.mask ? 'k' + samp.get(l.mask + '#l') + (l.mc | 0) : '') + (l.flow ? 'f' + samp.get(l.flow + '#l') : '') + (l.cc ? 'c' : '');
    });
    // THE CEILING (TUNED, a display choice: the game's tone map is not read): the states drive some glows far past
    // what this page can show -- Gaismagorm's crystals to 6 - 12 x their map, which clipped to one flat pink. Up to
    // 0.5 the summed glow is untouched; above, its brightest channel bends toward 1 and the hue is kept.
    gBody = '\n  vec3 gSum = vec3(0.0);' + gBody + `
  gSum *= uGlowGain;
  float gMax = max(gSum.r, max(gSum.g, gSum.b));
  if (gMax > 0.5) gSum *= (0.5 + 0.5 * (1.0 - exp((0.5 - gMax) / 0.5))) / gMax;
  totalEmissiveRadiance += gSum;`;
    gHead += 'uniform float uGlowGain, uGlowT;\n';
    u.uGlowGain = glowGain; u.uGlowT = stateTime;
    mat.userData.glowVals = Object.fromEntries(Object.entries(x.glow.params || {}).map(([k, v]) => [k, Array.isArray(v) ? v.slice() : v]));
  }
  if (over){
    Object.assign(u, {
      tOver: { value: null }, uColR: { value: new THREE.Vector3(...lin(over.colorR)) },
      uFutiCol: { value: new THREE.Vector3(...lin(over.futiColor)) },
      uEmiG: { value: new THREE.Vector3(...over.emiG) }, uEmiB: { value: new THREE.Vector3(...over.emiB) },
      uOver: { value: new THREE.Vector2(over.futi, over.emiK) },
    });
    jobs.push(getTexture(over.mask, { linear: true }).then(t => { u.tOver.value = t; }));
    // RISEN TEOSTRA'S SECOND MASK (extras.over.mask2 + m2: tools\convert.py): each channel tints the albedo with its
    // colour -- the mane and the wing membranes are pale in the albedo and take their colour here. INFERRED (a
    // multiply; the weighted mean where channels overlap). `uv2`: the mane's mask is laid out on the second UV set.
    if (over.mask2){
      Object.assign(u, { tOver2: { value: null }, uM2R: { value: new THREE.Vector3(...lin(over.m2[0])) },
        uM2G: { value: new THREE.Vector3(...lin(over.m2[1])) }, uM2B: { value: new THREE.Vector3(...lin(over.m2[2])) } });
      jobs.push(getTexture(over.mask2, { linear: true }).then(t => { u.tOver2.value = t; }));
    }
  }
  if (burn){
    Object.assign(u, {
      tBurn: { value: null }, uBurnCol: { value: new THREE.Vector3(...lin(burn.color)) },
      uBurn: { value: new THREE.Vector2(burn.r || 0, burn.g || 0) },
      uBurnEmi: { value: new THREE.Vector3(...(burn.emi || [0, 0, 0])) },
    });
    jobs.push(getTexture(burn.mask, { linear: true }).then(t => { u.tBurn.value = t; }));
  }
  mat.userData.glow = { u, layers };
  if (layers) applyGlow(mat);
  // a fur material (hairBlend above) keeps its own hook: this one runs after it
  const fur = mat.userData.hair ? mat.onBeforeCompile : null;
  const m2 = over && over.mask2 ? (over.uv2 ? 2 : 1) : 0;          // the second mask: on UV set 1 or 2
  const uvB = m2 === 2 ? (fur ? 'vHairUv' : 'vOverUv') : 'vMapUv';   // a fur material already carries uv1 as vHairUv
  mat.customProgramCacheKey = () => 'rise-glow-10' + (fur ? 'h' : '') + (over ? 'o' + m2 : '') + (burn ? 'b' : '') + gKey;
  mat.onBeforeCompile = sh => {
    if (fur) fur(sh);
    Object.assign(sh.uniforms, u);
    if (m2 === 2 && !fur)
      sh.vertexShader = '#ifndef USE_UV1\nattribute vec2 uv1;\n#endif\nvarying vec2 vOverUv;\n' +
        sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n  vOverUv = uv1;');
    const head = (m2 === 2 && !fur ? 'varying vec2 vOverUv;\n' : '') + (m2 ? `uniform sampler2D tOver2;
uniform vec3 uM2R, uM2G, uM2B;
` : '') + (over ? `uniform sampler2D tOver;
uniform vec3 uColR, uFutiCol, uEmiG, uEmiB;
uniform vec2 uOver;
` : '') + (burn ? `uniform sampler2D tBurn;
uniform vec3 uBurnCol, uBurnEmi;
uniform vec2 uBurn;
` : '') + gHead;
    const base = (m2 ? `
  vec3 oM2 = texture2D(tOver2, ${uvB}).rgb;
  float oS2 = oM2.r + oM2.g + oM2.b;
  if (oS2 > 0.001) diffuseColor.rgb *= mix(vec3(1.0), (uM2R * oM2.r + uM2G * oM2.g + uM2B * oM2.b) / oS2, min(oS2, 1.0));` : '') + (over ? `
  vec3 oM = texture2D(tOver, vMapUv).rgb;
  float oW = 1.0 - uOver.x;
  float oRim = oW > 0.001 ? smoothstep(0.0, oW * 0.4, oM.r) * (1.0 - smoothstep(oW * 0.4, oW, oM.r)) : 0.0;
  diffuseColor.rgb = mix(diffuseColor.rgb, uColR, oM.r);` : '') + (burn ? `
  vec3 bM = texture2D(tBurn, vMapUv).rgb;
  float bW = clamp(bM.r * uBurn.x + bM.g * uBurn.y, 0.0, 1.0);
  diffuseColor.rgb = mix(diffuseColor.rgb, uBurnCol, bW);` : '');
    const emi = (over ? `
  totalEmissiveRadiance += uFutiCol * oRim + (uEmiG * oM.g + uEmiB * oM.b) * uOver.y;` : '') + (burn ? `
  totalEmissiveRadiance += uBurnEmi * bW;` : '') + gBody;
    sh.fragmentShader = head + sh.fragmentShader
      .replace('#include <map_fragment>', '#include <map_fragment>' + base)
      .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>' + emi);
  };
}

// ---- the model ------------------------------------------------------------------------------
// rec: a model record of monsters.json (the monster itself, or one of its `parts`). ctx: { wire }
export async function loadMonster(rec, ctx){
  const gltf = await loadGlb(rec.glb, rec.glb);
  // gltf.scene is the file's default scene, which the build sets to the one carrying the damage overlays
  const root = skeletonClone(gltf.scene);
  let prim = -1;
  const jobs = [], mats = [], made = new Map();
  root.traverse(o => {
    if (!(o.isMesh || o.isSkinnedMesh)) return;
    // the node's extras (GLTFLoader puts them on userData): the MOD3 mesh group and the mesh flags
    const flags = o.userData.flags | 0;
    o.userData.part = o.userData.group | 0;
    o.userData.shownAtSpawn = !!(flags & 2);
    if (!o.userData.shownAtSpawn) o.userData.effect = true;
    o.frustumCulled = false;              // bind-pose bounds, which a skinned clip leaves behind
    o.userData.prim = ++prim;
    // One material per source material per mount: the loader's own (shared through the glb cache) is cloned,
    // so a texture or a wireframe set here never reaches another mount.
    const src = o.material;
    let mat = made.get(src);
    if (!mat){
      const x = src.userData || {};       // the material's extras: the pooled WebP of each bound map, `mrl`
      const mrl = x.mrl || {};
      if (mrl.blend === 2){
        // A LAYER OVER THE BODY (record byte 0x14 = 2; INFERRED). FakeSphere_Mt is the eye's reflection shell: the
        // eye mesh's own vertices again, a grey placeholder albedo and an environment sphere map. Drawn solid it
        // painted every eye grey (Raven, 2026-12-05: "a lot of eye textures are not rendering"). It is drawn here
        // as the sphere map ADDED over the eye, view-space looked up (three.js's matcap); the game's blend and
        // strength are not read. Any other blend-2 material adds its albedo.
        const sphere = mrl.type === 'FakeSphere_Mt' && x.sphere;
        mat = sphere ? new THREE.MeshMatcapMaterial({ name: src.name }) : src.clone();
        Object.assign(mat, { transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
                             side: THREE.FrontSide });
        if (sphere) jobs.push(getTexture(x.sphere, { flipY: true }).then(t => { mat.matcap = t; mat.needsUpdate = true; }));
        mat.userData.layer = sphere ? 'sphere' : 'add';
      } else if (x.fx && x.fx.alpha){
        mat = effectLayer(src, x.fx, jobs);       // a Rise effect layer (above)
      } else {
        mat = src.clone();
        // a body material whose type's state blend is read (the slime, above); not on the overlay layers
        if (STATE_KIND[mrl.type] && mrl.cb && !mrl.blend && x.parts && x.blend) stateBlend(mat, x, jobs);
        else if (x.hair && x.hair.map){                              // Rise fur colour (above), and its glow
          hairBlend(mat, x.hair, jobs);
          if ((x.over && x.over.mask) || (x.glow && x.glow.layers && x.glow.layers.length && x.albedo)) glowLayer(mat, x, jobs);
        }
        else if ((x.over && x.over.mask) || (x.burn && x.burn.mask) || (x.glow && x.glow.layers && x.glow.layers.length && x.albedo)) glowLayer(mat, x, jobs);  // the Risen masks, the burn, the glow layers (above)
        if (x.anim && (x.anim.tracks || x.anim.states)) animSetup(mat, x);   // the parameters the game plays (above)
      }
      mat.wireframe = !!(ctx && ctx.wire);
      if (x.albedo && mat.userData.layer !== 'sphere') jobs.push(getTexture(x.albedo).then(t => { mat.map = t; mat.needsUpdate = true; }));
      if (x.normal && mat.userData.layer !== 'sphere') jobs.push(getTexture(x.normal, { linear: true }).then(t => { mat.normalMap = t; mat.needsUpdate = true; }));
      // AN EYE THAT ONLY GLOWS (tools\convert.py extras.emi; Raven, 2026-12-06: "Rakna's eyes are not showing"): its
      // albedo is near black and the eye is painted in the emissive map, so the map is drawn as the emissive, tinted
      // by Emissive_Color. Emissive_Intensity (up to 6) is capped at 1: no bloom here, so more would only clip.
      // Crimson Glow Valstrax's body glow comes the same way (its EmissiveChangeMap), its strength then played.
      // extras.emi.linear: the map's bytes are linear (its TEX format is not an sRGB one: em086_05_EMI_MSK, READ);
      // read as sRGB it drew about a third as bright
      if (x.emi && x.emi.map && mat.emissive) jobs.push(getTexture(x.emi.map, x.emi.linear ? { linear: true } : undefined).then(t => {
        mat.emissiveMap = t; mat.emissive.setRGB(...(x.emi.color || [1, 1, 1]));
        mat.emissiveIntensity = Math.min(1, x.emi.intensity || 1); mat.needsUpdate = true; }));
      made.set(src, mat);
      allMats.push(mat); monsterMats.push(mat); mats.push(mat);
    }
    o.material = mat;
  });
  await Promise.all(jobs);
  root.userData.joints = rec.joints || [];
  root.userData.mats = mats;
  // The pose driver writes bone transforms straight onto these nodes, so once a clip has played
  // nothing remembers the rest pose. Snapshot it here; the Clip select's "Bind pose" restores it.
  root.userData.bind = [];
  // the root itself is left out: its position is the page's placement (the bulk at the grid centre), not a pose
  root.traverse(o => { if (o !== root) root.userData.bind.push([o, o.position.clone(), o.quaternion.clone(), o.scale.clone()]); });
  return root;
}

// The meshes the model's own draw mask holds back (the proxy layer). A looking tool: it says nothing
// about whether they SHOULD draw, only what is being withheld.
export function setProxyVisible(root, on){
  root.traverse(o => { if (o.userData && o.userData.proxy) o.visible = !!on; });
}
export function proxyCount(root){
  let n = 0;
  root.traverse(o => { if (o.userData && o.userData.proxy) n++; });
  return n;
}

// Show or hide the meshes whose material the game's own material file does not define.
export function setUndefinedMaterialVisible(root, on){
  root.traverse(o => { if (o.userData.undefinedMaterial) o.visible = !!on; });
}
// Hide the effect layers (userData.effect). Showing them leaves them as the parts table drew them, so it
// runs AFTER applyParts and only ever turns meshes off.
export function hideEffects(root){
  root.traverse(o => { if (o.userData.effect) o.visible = false; });
}
export function effectCount(root){
  let n = 0;
  root.traverse(o => { if (o.userData && o.userData.effect) n++; });
  return n;
}

// put a mounted monster back exactly as it loaded, so "Bind pose" can actually return to it
export function restoreBind(root){
  for (const [node, p, q, sc] of (root && root.userData.bind) || []){
    node.position.copy(p); node.quaternion.copy(q); node.scale.copy(sc);
  }
}

// ---- hit-zone heat map ---------------------------------------------------------------------
// Every drawn vertex carries a hit-zone slot, baked by the build from the nearest hit-zone capsule; the
// slot indexes the monster's damage table (cut, impact, shot, fire, water, ice, thunder, dragon, stun,
// exhaust). Higher means the zone takes more damage.
const heatSaved = new WeakMap();

// Blue is tough, red is soft. A plain hue sweep reads better here than a perceptual ramp
// because the eye needs to rank regions, not read absolute numbers off them.
export function heatColor(t){
  t = Math.max(0, Math.min(1, t));
  const stops = [[0.05, 0.13, 0.42], [0.13, 0.45, 0.70], [0.35, 0.72, 0.62],
                 [0.85, 0.83, 0.35], [0.90, 0.52, 0.20], [0.75, 0.14, 0.16]];
  const x = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(x)), f = x - i;
  return [stops[i][0] + (stops[i+1][0] - stops[i][0]) * f,
          stops[i][1] + (stops[i+1][1] - stops[i][1]) * f,
          stops[i][2] + (stops[i+1][2] - stops[i][2]) * f];
}

// Gap detection: every mesh flat-shaded in ONE colour, unlit. Against a chroma backdrop a hole in
// the model shows as backdrop-coloured pixels inside the silhouette. It borrows the heat map's own
// save/restore, so clearHeatmap puts the real materials back.
export function applyFlat(root, rgb, THREE){
  root.traverse(o => {
    if (!(o.isMesh || o.isSkinnedMesh)) return;
    // Already flat: just recolour it. The theme and backdrop can change while this is on, and
    // building a new material each time would leak one per change.
    if (o.material && o.material.name === 'flat'){
      o.material.color.setRGB(rgb[0], rgb[1], rgb[2]);
      return;
    }
    if (!heatSaved.has(o)) heatSaved.set(o, { mat: o.material, col: o.geometry.getAttribute('color') || null });
    o.material = new THREE.MeshBasicMaterial({ color: new THREE.Color(rgb[0], rgb[1], rgb[2]),
                                               side: o.material.side, name: 'flat' });
  });
}
// zones: { primOrdinal: Uint8Array of slot per vertex }. value: slot -> number, scaled by max through
// the ramp. colorBySlot: slot -> [r,g,b], used literally and taking precedence. A slot in neither comes
// out at the ramp's floor.
export function applyHeatmap(root, zones, value, max, THREE, colorBySlot){
  root.traverse(o => {
    if (!(o.isMesh || o.isSkinnedMesh)) return;
    const z = zones[o.userData.prim];
    if (!z) return;
    const n = o.geometry.attributes.position.count;
    if (z.length !== n) return;                 // the bake and the file disagree: leave it alone
    if (!heatSaved.has(o)) heatSaved.set(o, { mat: o.material, col: o.geometry.getAttribute('color') || null });
    const col = new Float32Array(n * 3);
    for (let i = 0; i < n; i++){
      const sl = z[i];
      const c = colorBySlot ? (colorBySlot[sl] || [0.10, 0.11, 0.13])
                            : heatColor(value[sl] === undefined ? 0 : value[sl] / (max || 1));
      col[i*3] = c[0]; col[i*3+1] = c[1]; col[i*3+2] = c[2];
    }
    o.geometry.setAttribute('color', new THREE.BufferAttribute(col, 3));
    const m = new THREE.MeshBasicMaterial({ vertexColors: true, side: o.material.side,
                                            name: 'heat:' + (o.material.name || '') });
    o.material = m;
  });
}

export function clearHeatmap(root){
  root.traverse(o => {
    const sv = heatSaved.get(o);
    if (!sv) return;
    if (o.material && /^heat:/.test(o.material.name || '')) o.material.dispose();
    o.material = sv.mat;
    if (sv.col) o.geometry.setAttribute('color', sv.col);
    else o.geometry.deleteAttribute('color');
    heatSaved.delete(o);
  });
}

// <em>.bin: u32 primCount, primCount x u32 vertexCount, then the slot bytes in primitive order: one
// block of damage-table slots, one byte per vertex, and where the bake wrote one a second equal block
// of part-record indices (returned as `parts`, null when the bin has none).
export function parseZones(buf, prims){
  const dv = new DataView(buf);
  const n = dv.getUint32(0, true);
  const counts = [];
  for (let i = 0; i < n; i++) counts.push(dv.getUint32(4 + i*4, true));
  const head = 4 + n*4;
  const total = counts.reduce((a, b) => a + b, 0);
  const hasParts = buf.byteLength >= head + total * 2;
  const slots = {}, parts = {};
  let off = head, poff = head + total;
  for (let i = 0; i < n; i++){
    slots[prims[i]] = new Uint8Array(buf, off, counts[i]);
    if (hasParts) parts[prims[i]] = new Uint8Array(buf, poff, counts[i]);
    off += counts[i]; poff += counts[i];
  }
  return hasParts ? { slots, parts } : { slots, parts: null };
}

// ---- a hit zone as the game defines it ------------------------------------------------------------
// The heat map is a BAKE: every vertex carries ONE capsule's slot, by a rule the build chose, so it can
// show a zone only as the share of the surface it won. What the game defines is the hit-zone record: a
// sphere or a capsule hung off one or two joints, carrying the damage-table row it reports and the part
// record. hitzones.json's `capsules` are those records, unbaked, and this draws them.
//
// A point is its joint's world matrix applied to point / 100, and the radius is radius / 100 in glb
// units --
//     shape 0  a sphere at A on boneA        shape 1  A..B, both in boneA's space
//     shape 2  A in boneA's space, B in boneB's
// The joint matrices are the POSED ones, so a capsule rides its joints through a clip. Any other shape,
// or a bone the model does not carry, is counted and left out, not guessed.
//
// Each capsule is drawn twice off one set of placement uniforms: a faint pass that ignores depth, so a
// zone inside the body still shows, and a stronger depth-tested pass. The shape is made in the vertex
// shader from a unit CapsuleGeometry -- the top cap's vertices go to B, the bottom cap's to A -- so a
// capsule spanning two joints stretches with them and nothing is rebuilt per frame.
const ZONE_VS = `
uniform vec3 uA;
uniform vec3 uB;
uniform float uR;
uniform mat3 uBasis;
varying vec3 vN;
varying vec3 vV;
void main(){
  bool top = position.y > 0.0;
  vec3 local = position - vec3(0.0, top ? 0.5 : -0.5, 0.0);
  vec3 world = (top ? uB : uA) + uBasis * (local * uR);
  vec4 mv = viewMatrix * vec4(world, 1.0);
  vN = normalize(mat3(viewMatrix) * (uBasis * normal));
  vV = projectionMatrix[3][3] == 1.0 ? vec3(0.0, 0.0, 1.0) : -mv.xyz;
  gl_Position = projectionMatrix * mv;
}`;
const ZONE_FS = `
uniform vec3 uColor;
uniform float uAlpha;
varying vec3 vN;
varying vec3 vV;
void main(){
  float edge = 1.0 - abs(dot(normalize(vN), normalize(vV)));
  gl_FragColor = vec4(min(uColor * (0.8 + 0.6 * edge), vec3(1.0)), uAlpha * (0.35 + 0.65 * edge * edge));
}`;
// THE CAPSULE COLOUR IS NOT THE THEME'S, so no theme can put it on a heat-map colour. A fixed list to
// pick from, and Auto, which takes the colour that stands out on the heat map being drawn: magenta over
// the damage ramp, white with no heat map on.
export const ZONE_CAPSULE_COLOURS = [
  { key: 'white',   name: 'White',   rgb: [1.0, 1.0, 1.0] },
  { key: 'magenta', name: 'Magenta', rgb: [1.0, 0.0, 1.0] },
  { key: 'cyan',    name: 'Cyan',    rgb: [0.0, 1.0, 1.0] },
  { key: 'violet',  name: 'Violet',  rgb: [0.733, 0.0, 0.8] },
  { key: 'pink',    name: 'Pink',    rgb: [1.0, 0.2, 0.6] },
  { key: 'lime',    name: 'Lime',    rgb: [0.5, 1.0, 0.0] },
];
export const ZONE_CAPSULE_AUTO = 'auto';
const ZONE_AUTO_BY_MAP = { none: 'white', damage: 'magenta', extract: 'magenta' };
const ZONE_CAPSULE_RGB = ZONE_CAPSULE_COLOURS[0].rgb;
// The four kinsect extract colours (the MHGU viewer's). CATEGORIES, not ranks, so the Extract map paints them
// literally rather than through the 0-100 ramp. White is dimmed off pure so it still reads as shaded geometry.
export const EXTRACT_RGB = {
  red:    [0.78, 0.16, 0.16],
  orange: [0.90, 0.52, 0.13],
  white:  [0.88, 0.88, 0.90],
  green:  [0.30, 0.68, 0.30],
};
// choice: a ZONE_CAPSULE_COLOURS key, or anything else for Auto. heat: the heat map on screen, '' for none.
// Returns { key, rgb } -- the colour drawn.
export function zoneCapsuleColour(choice, heat){
  let c = ZONE_CAPSULE_COLOURS.find(x => x.key === choice);
  if (!c) c = ZONE_CAPSULE_COLOURS.find(x => x.key === ZONE_AUTO_BY_MAP[heat === 'extract' ? 'extract' : heat ? 'damage' : 'none']);
  return { key: c.key, rgb: c.rgb.slice() };
}
// records: hitzones.json capsule rows [slot, part, shape, boneA, boneB, radius, ax, ay, az, bx, by, bz].
// opts.color: [r, g, b] 0..1, written as given. Returns a Group for the scene (not the monster, so no
// traversal of the model meets it), with userData.placed / skipped, readback() and dispose().
export function zoneCapsules(root, records, opts = {}){
  const group = new THREE.Group();
  group.name = 'zone-capsules';
  const bones = new Map();
  for (const b of gidBonesOf(root)) bones.set(b.gid, b.leaf || b.node);
  const geo = new THREE.CapsuleGeometry(1, 1, 6, 24);
  const rgb = opts.color || ZONE_CAPSULE_RGB;
  const color = { value: new THREE.Vector3(rgb[0], rgb[1], rgb[2]) };
  const mats = [], live = [];
  const s = new THREE.Vector3(), y = new THREE.Vector3(), x = new THREE.Vector3(), z = new THREE.Vector3();
  let skipped = 0;
  for (const c of records || []){
    const [slot, part, shape, a, b, r, ax, ay, az, bx, by, bz] = c;
    const ja = bones.get(a), jb = shape === 2 ? bones.get(b) : ja;
    if (!(shape === 0 || shape === 1 || shape === 2) || !ja || !jb){ skipped++; continue; }
    const u = { uA: { value: new THREE.Vector3() }, uB: { value: new THREE.Vector3() }, uR: { value: 0 },
                uBasis: { value: new THREE.Matrix3() }, uColor: color };
    const la = new THREE.Vector3(ax, ay, az).multiplyScalar(0.01);
    const lb = new THREE.Vector3(bx, by, bz).multiplyScalar(0.01);
    const place = () => {
      u.uA.value.copy(la).applyMatrix4(ja.matrixWorld);
      if (shape === 0) u.uB.value.copy(u.uA.value);
      else u.uB.value.copy(lb).applyMatrix4(jb.matrixWorld);
      u.uR.value = r * 0.01 * s.setFromMatrixColumn(root.matrixWorld, 0).length();
      y.subVectors(u.uB.value, u.uA.value);
      const len = y.length();
      if (len < 1e-6) y.set(0, 1, 0); else y.divideScalar(len);
      x.set(Math.abs(y.y) < 0.99 ? 0 : 1, Math.abs(y.y) < 0.99 ? 1 : 0, 0).cross(y).normalize();
      z.crossVectors(x, y);
      u.uBasis.value.set(x.x, y.x, z.x, x.y, y.y, z.y, x.z, y.z, z.z);
    };
    // the faint pass through the body first, then the surface pass over it
    for (const [through, alpha, order] of [[true, 0.2, 9000], [false, 0.5, 9001]]){
      const m = new THREE.ShaderMaterial({ vertexShader: ZONE_VS, fragmentShader: ZONE_FS,
        uniforms: Object.assign({ uAlpha: { value: alpha } }, u),
        transparent: true, depthWrite: false, depthTest: !through, side: THREE.FrontSide });
      const mesh = new THREE.Mesh(geo, m);
      mesh.frustumCulled = false;             // the vertex shader places it; the geometry's bounds are the unit capsule
      mesh.renderOrder = order;
      // placed as the renderer reaches it, after the frame's world matrices -- the posed joints -- are current
      if (through) mesh.onBeforeRender = place;
      mats.push(m);
      group.add(mesh);
    }
    live.push({ slot, part, shape, a, b, u, place });
  }
  group.userData.placed = live.length;
  group.userData.skipped = skipped;
  // placed afresh from the joints' current world matrices, so it answers with nothing being rendered
  group.userData.readback = () => live.map(l => (l.place(), { slot: l.slot, part: l.part, shape: l.shape, a: l.a, b: l.b,
    A: l.u.uA.value.toArray().map(v => +v.toFixed(3)), B: l.u.uB.value.toArray().map(v => +v.toFixed(3)),
    r: +l.u.uR.value.toFixed(3) }));
  group.userData.setColor = c => { if (c) color.value.set(c[0], c[1], c[2]); };
  group.userData.getColor = () => color.value.toArray().map(v => +v.toFixed(3));
  group.userData.dispose = () => { geo.dispose(); for (const m of mats) m.dispose(); };
  return group;
}
