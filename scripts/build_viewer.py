r"""Build the MH Rise Monster Viewer's data from the converted game files (basic version).

    python ..\tools\convert.py                  # enemy\*.mesh -> ..\conv\monster\<emNNN_VV>\
    python scripts/build_viewer.py              # conv -> docs/
    python scripts/build_viewer.py --only em001_00,em002_00
    python scripts/build_viewer.py --max 2048   # texture size cap (default 1024, as the MHW viewer ships)

Reads  ..\conv\monster\<key>\  model.glb, tex\*.png, manifest.json (tools\convert.py)
Writes docs/:
  models/monsters/<key>.glb   the model, its textures taken out (they ship once, as WebP); the default scene is
                              the one WITH the damage-overlay meshes, which the page shows and hides itself
  tex/<md5[:16]>.webp         each unique texture once: albedo lossy q90 (exact), normal lossless
  monsters.json               the monster list (see `_about` inside)

Forked from the MHW viewer's build_viewer.py. Hit zones are scripts\build_hitzones.py's. What is READ and what is INFERRED is the converter's (Rise-Extract\CLAUDE.md).
"""
import argparse, datetime, hashlib, io, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
EXTRACT = os.path.dirname(REPO)
sys.path.insert(0, HERE)
from glbtools import glb_read, glb_write, joints_of, bone_nodes  # noqa: E402

CONV = os.path.join(EXTRACT, 'conv', 'monster')
NAMES = os.path.join(EXTRACT, 'notes', 'names.json')     # optional: {key: {name, source}}
DOCS = os.path.join(REPO, 'docs')
MODELS = os.path.join(DOCS, 'models', 'monsters')
TEX = os.path.join(DOCS, 'tex')
KEY_RE = re.compile(r'^(ems?)(\d{3})_(\d{2})$')
ICONS = os.path.join(DOCS, 'assets', 'MonsterIcons')
ICON_PATH = 'gui/80_Texture/boss_icon/%s_IAM.tex.28'
# A model folder with no icon of its own -> the icon it shows. INFERRED: em086_05 (Crimson Glow Valstrax) has no
# em086_05_IAM; the only other Valstrax icons are em086_00 and em086_08 (Risen), and Rise has no plain Valstrax, so
# em086_00 is taken as Crimson Glow's.
ICON_ALIAS = {'em086_05': 'em086_00'}
# SPAWN STATE (Raven, 2026-12-06: "ensure the parts we have on by default are the default state of each monster"):
# the game's own, from the monster's PartsData file (tools\partsdata.py -> conv\monster\<id>\partsdata.json: every
# part at variant 0, then face state 0, then part state 0, which resets the monster to its plain form). It replaced the
# guesses that stood before (Zinogre's charged fur by its material parameters; it agrees with them) and also turns off
# what they missed: every 2xx broken version with plain materials (Zinogre's cut-tail stump 206 ...), the mode forms
# (Zinogre's charged back 106 and tail fur 108, Astalos' charged eye 2, Gore Magala's frenzy feelers, Rajang's golden
# fur, Velkhana's and Goss Harag's ice, Lunagaron's ice ...). The 7 models without a PartsData file keep the rules
# below it in repack(): the eyelid group and the effect layers off.
def spawn_parts(key):
    p = os.path.join(CONV, key, 'partsdata.json')
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


def spawn_why(pd, g):
    """Why group g is off at spawn, from its part in the PartsData file."""
    eyes = {int(i) for st in pd['faceStates'] for i in st['set']}   # the parts a face state sets
    for i, part in enumerate(pd['parts']):
        vs = [v for v, groups in enumerate(part['variants']) if g in groups]
        if not vs:
            continue
        drawn = part['variants'][pd['spawnVariant'][i]] if pd['spawnVariant'][i] < len(part['variants']) else []
        what = ('the closed eyes' if i in eyes else
                'a broken version' if g >= 200 else 'another form of the part')
        return ("off at spawn: %s (the game's spawn state, PartsData part %d: it draws %s at spawn, this group is "
                'its variant %s)' % (what, i, drawn or 'nothing', '/'.join(map(str, vs))))
    return "off at spawn: the game's spawn state (PartsData)"


def webp(job):
    """(png path, kind, max side) -> (pooled name, w, h, bytes). Albedo lossy q90 with exact=True (the RGB under
    alpha 0 is kept), normal lossless: the GU viewers' rule. A texture over `max` is downsized (Lanczos)."""
    src, kind, cap = job
    raw = open(src, 'rb').read()
    h = hashlib.md5(raw + ('|%s|%d' % (kind, cap)).encode()).hexdigest()[:16]
    name = 'tex/%s.webp' % h
    out = os.path.join(DOCS, name)
    im = Image.open(io.BytesIO(raw))
    w0, h0 = im.size
    if not os.path.exists(out):
        if max(w0, h0) > cap:
            k = cap / max(w0, h0)
            im = im.resize((max(1, round(w0 * k)), max(1, round(h0 * k))), Image.LANCZOS)
        if kind == 'normal':
            im.convert('RGB').save(out, 'WEBP', lossless=True, method=4)
        else:
            im.save(out, 'WEBP', quality=90, exact=True, method=4)
    return name, w0, h0, os.path.getsize(out)


def _acc(js, bin_, i):
    a = js['accessors'][i]
    bv = js['bufferViews'][a['bufferView']]
    dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a['componentType']]
    nc = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]
    isz = np.dtype(dt).itemsize
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    return np.array(np.ndarray((a['count'], nc), dt, bin_, off, (bv.get('byteStride', isz * nc), isz)))


def spawn_geometry(js, bin_):
    """The meshes drawn at spawn: their area-weighted surface centroid, the viewer's 'bulk' point (a VIEWER
    CONSTRUCT measured on the bind pose; the page centres it on the grid)."""
    cs, ws = [], []
    for nd in js.get('nodes', []):
        x = nd.get('extras') or {}
        if 'mesh' not in nd or not (x.get('flags', 2) & 2):
            continue
        for prim in js['meshes'][nd['mesh']]['primitives']:
            P = _acc(js, bin_, prim['attributes']['POSITION'])
            T = P[_acc(js, bin_, prim['indices']).reshape(-1, 3)]
            cs.append(T.mean(1))
            ws.append(np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2)
    if not cs:
        return None
    c, w = np.concatenate(cs), np.concatenate(ws)
    bulk = (c * w[:, None]).sum(0) / max(w.sum(), 1e-12)
    return [round(float(v), 3) for v in bulk]


def fold_influences(js, bin_):
    """8-influence primitives -> 4 (three.js skins with 4): keep the 4 largest, renormalise. -> largest weight lost."""
    lost = 0.0
    for m in js.get('meshes', []):
        for p in m['primitives']:
            a = p['attributes']
            if 'JOINTS_1' not in a:
                continue
            J = np.concatenate([_acc(js, bin_, a['JOINTS_0']), _acc(js, bin_, a['JOINTS_1'])], axis=1)
            W = np.concatenate([_acc(js, bin_, a['WEIGHTS_0']), _acc(js, bin_, a['WEIGHTS_1'])], axis=1)
            order = np.argsort(-W, axis=1)
            keep, drop = order[:, :4], order[:, 4:]
            lost = max(lost, float(np.take_along_axis(W, drop, 1).max(initial=0.0)))
            jt = _acc(js, bin_, a['JOINTS_0']).dtype
            j4 = np.take_along_axis(J, keep, 1).astype(jt)
            w4 = np.clip(np.take_along_axis(W, keep, 1), 0, None).astype(np.float32)
            w4 /= np.maximum(w4.sum(1, keepdims=True), 1e-12)
            for name, arr in (('JOINTS_0', j4), ('WEIGHTS_0', w4)):
                acc = js['accessors'][a[name]]
                bv = js['bufferViews'][acc['bufferView']]
                off = bv.get('byteOffset', 0) + acc.get('byteOffset', 0)
                raw = np.ascontiguousarray(arr).tobytes()
                bin_[off:off + len(raw)] = raw
            del a['JOINTS_1'], a['WEIGHTS_1']
    return lost


def eyelid_group(js, manifest_path):
    """Group 90 when it is the closed-eye cover, the MHW viewer's rule: a group-90 mesh lying on the eye meshes.
    Eye meshes = materials whose master material is an eye shader (EM_FakeEye.mmtr on 74 models, EM_eye.mmtr on 16,
    em_037_02_FakeEye, EM_eye_Frost; READ from the mdf2). INFERRED (census 2026-12-05): on all 80 models that have both,
    group 90 is one small body-material mesh whose box centre lies inside the eyes' box, and drawn it hides the eye
    behind a scaly lid (Rathian: hidden, her orange slit-pupil eye shows). The game's switch (which state shows it)
    is not read. Six small monsters have a group 90 and no eye mesh (Kelbi x2, Bullfango, Uroktor, Gargwa,
    Bombadgy): unlike World, there too it is a closed lid over an eye painted into the body texture (checked by eye
    on five, 2026-12-05), so it is off there as well."""
    if not os.path.exists(manifest_path):
        return None
    man = json.load(open(manifest_path, encoding='utf-8'))
    eyemats = {k for k, v in man.get('materials', {}).items()
               if 'eye' in v.get('mmtr', '').split('/')[-1].lower()}

    def box(mi):
        lo, hi = np.full(3, 1e9), np.full(3, -1e9)
        for p in js['meshes'][mi]['primitives']:
            a = js['accessors'][p['attributes']['POSITION']]
            lo, hi = np.minimum(lo, a['min']), np.maximum(hi, a['max'])
        return lo, hi
    eye, lids = None, []
    for nd in js.get('nodes', []):
        x = nd.get('extras') or {}
        if 'mesh' not in nd:
            continue
        if x.get('material') in eyemats:
            lo, hi = box(nd['mesh'])
            eye = (lo, hi) if eye is None else (np.minimum(eye[0], lo), np.maximum(eye[1], hi))
        if x.get('group') == 90:
            lids.append(box(nd['mesh']))
    if not lids:
        return None
    if eye is None:
        return 90
    pad = (eye[1] - eye[0]) * 0.1
    on = all(np.all((b[0] + b[1]) / 2 >= eye[0] - pad) and np.all((b[0] + b[1]) / 2 <= eye[1] + pad) for b in lids)
    return 90 if on else None


def repack(src_glb, jobs):
    """The converter's glb with its textures out: each material's albedo / normal goes into `extras` as a pooled
    WebP (filled in after the pool runs). Returns the record the page needs."""
    js, bin_ = glb_read(src_glb)
    bin_ = bytearray(bin_)
    lost = fold_influences(js, bin_)
    if lost > 0.05:
        print('  %s: folding 8 influences to 4 drops a weight of up to %.3f' % (src_glb, lost))
    imgs, texs = js.get('images', []), js.get('textures', [])
    folder = os.path.dirname(src_glb)
    pending = []
    for mat in js.get('materials', []):
        ex = mat.setdefault('extras', {})
        pbr = mat.get('pbrMetallicRoughness', {})
        for slot, ref in (('albedo', pbr.pop('baseColorTexture', None)), ('normal', mat.pop('normalTexture', None))):
            if not ref:
                continue
            png = os.path.join(folder, imgs[texs[ref['index']]['source']]['uri'].replace('/', os.sep))
            jobs.append((png, slot))
            pending.append((ex, slot, (png, slot)))
        # the fur's colour map (tools\convert.py extras.hair): pooled like the albedo, named in place
        hair = ex.get('hair')
        if hair and hair.get('map'):
            png = os.path.join(folder, hair['map'].replace('/', os.sep))
            jobs.append((png, 'albedo'))
            pending.append((hair, 'map', (png, 'albedo')))
        # an eye's glow map (tools\convert.py extras.emi: only eyes too dark to show without it): pooled like the albedo
        emi = ex.get('emi')
        if emi and emi.get('map'):
            png = os.path.join(folder, emi['map'].replace('/', os.sep))
            jobs.append((png, 'albedo'))
            pending.append((emi, 'map', (png, 'albedo')))
        # the glow layers' maps (tools\convert.py extras.glow: colour maps, masks, the pulse's flow map): the same
        for ly in (ex.get('glow') or {}).get('layers', []):
            for k in ('map', 'mask', 'flow'):
                if ly.get(k):
                    png = os.path.join(folder, ly[k].replace('/', os.sep))
                    jobs.append((png, 'albedo'))
                    pending.append((ly, k, (png, 'albedo')))
        # Risen Valstrax's state mask (tools\convert.py extras.over: R recoloured skin, G highlights, B vents): pooled
        # like the albedo; the page reads it as data, not colour
        over = ex.get('over')
        if over and over.get('mask'):
            png = os.path.join(folder, over['mask'].replace('/', os.sep))
            jobs.append((png, 'albedo'))
            pending.append((over, 'mask', (png, 'albedo')))
        if over and over.get('mask2'):                      # Risen Teostra's second mask (tints), the same
            png = os.path.join(folder, over['mask2'].replace('/', os.sep))
            jobs.append((png, 'albedo'))
            pending.append((over, 'mask2', (png, 'albedo')))
        # Valstrax's burn mask (tools\convert.py extras.burn: R the body's regions, G the wing blades): the same
        burn = ex.get('burn')
        if burn and burn.get('mask'):
            png = os.path.join(folder, burn['mask'].replace('/', os.sep))
            jobs.append((png, 'albedo'))
            pending.append((burn, 'mask', (png, 'albedo')))
        # an effect layer's grey maps (tools\convert.py extras.fx): pooled like the albedo, named in place
        fx = ex.get('fx')
        for slot in ('alpha', 'mask'):
            if fx and fx.get(slot):
                png = os.path.join(folder, fx[slot].replace('/', os.sep))
                jobs.append((png, 'albedo'))
                pending.append((fx, slot, (png, 'albedo')))
    for k in ('images', 'textures', 'samplers'):
        js.pop(k, None)
    scenes = js.get('scenes', [])
    js['scene'] = len(scenes) - 1 if scenes else 0
    groups = {}
    for nd in js.get('nodes', []):
        x = nd.get('extras') or {}
        if 'group' not in x or 'mesh' not in nd:
            continue
        g = groups.setdefault(x['group'], {'id': x['group'], 'meshes': 0, 'shown': 0})
        g['meshes'] += 1
        g['shown'] += 1 if x['flags'] & 2 else 0
    key = os.path.basename(folder)
    pd = spawn_parts(key)
    if pd:
        for g in pd['spawnOff']:
            if g in groups:
                groups[g]['spawnOff'] = True
                groups[g]['spawnWhy'] = spawn_why(pd, g)
    else:
        # no PartsData file (em131_00, ems029_00, ems038_00, ems092_00 / 01, ems095_00, ems096_00): the eyelid group
        # and the effect layers open off
        lid = eyelid_group(js, os.path.join(folder, 'manifest.json'))
        if lid in groups:
            groups[lid]['spawnOff'] = True
            groups[lid]['spawnWhy'] = 'off at spawn: it covers the eyes (taken as the closed eyelids)'
        mats = js.get('materials', [])
        for nd in js.get('nodes', []):
            x = nd.get('extras') or {}
            if 'mesh' not in nd or x.get('group') not in groups:
                continue
            for p in js['meshes'][nd['mesh']]['primitives']:
                fx = (mats[p['material']].get('extras') or {}).get('fx') if 'material' in p else None
                if fx:
                    groups[x['group']]['spawnOff'] = True
                    groups[x['group']]['spawnWhy'] = 'off at spawn: an effect layer (%s)' % fx['mmtr']
    verts = sum(js['accessors'][p['attributes']['POSITION']]['count']
                for m in js.get('meshes', []) for p in m['primitives'])
    tris = sum(js['accessors'][p['indices']]['count'] // 3 for m in js.get('meshes', []) for p in m['primitives'])
    rec = {'bulk': spawn_geometry(js, bin_), 'joints': joints_of(js),
           'bones': sum(1 for n in js['nodes'] if re.match(r'^\d+:\d+$', n.get('name', ''))),
           'verts': verts, 'tris': tris, 'meshes': len(js.get('meshes', [])),
           'materials': len(js.get('materials', [])), 'meshGroups': [groups[k] for k in sorted(groups)]}
    # PHYSICS CHAINS (2026-12-06; Raven: "Amatsu has appendages that are straightened out to extreme lengths on its
    # face"): the bones the game simulates (tools\chain.py -> chains.json, from <id>.chain.48) carry no motion tracks,
    # so they used to stay at bind -- Amatsu's whiskers 29 m straight out. render/chains.js hangs them under the
    # file's gravity / damping / spring / angle limits. b = bone ids top .. end (the top one follows the animation);
    # r = per bone, the rest rotation a clip authors for it (chain.py's REST SHAPE) or null, only when some bone has one.
    # q = per bone, the limit cone's direction (chain.py's LIMIT DIRECTION): a rotation of the X axis, in the bone's bind
    # frame; null for a hinge (angleMode 2: with the X axis read as a cone's centre, 156 of 335 hinge links bind far
    # outside their own limit, 33 of 1,388 cones do) and for mode 3.
    # GLOW STATES (2026-12-06; Raven: "Crimson Glow I believe has more glow effects in addition to what we have now"):
    # the groups of played material parameters a material carries besides its resting ones (tools\matanim.py groups ->
    # tools\convert.py extras.anim.states). The page's Parts panel lists them; n = the label, g = the group ids
    # played together. The files do not name a group or say what starts it, so the labels are GLOW_STATES' (INFERRED
    # from which materials and parameters each group plays), or "State <id>" for a model with no entry.
    gids = sorted({int(g) for mat in js.get('materials', [])
                   for g, st in ((mat.get('extras') or {}).get('anim') or {}).get('states', {}).items()
                   if set(st) != {'loop'}})
    if gids:
        named = GLOW_STATES.get(os.path.basename(folder))
        rec['glow'] = ([{'n': n, 'g': g} for n, g in named if all(x in gids for x in g)] if named
                       else [{'n': glow_label(g, js.get('materials', [])), 'g': [g]} for g in gids])
    chp = os.path.join(folder, 'chains.json')
    if os.path.exists(chp):
        names = {n.get('name', '') for n in js.get('nodes', [])}
        cj = json.load(open(chp, encoding='utf-8'))
        rec['chains'] = [dict({'b': c['bones'], 'g': c['gravity'], 'd': c['damping'], 'k': c['springForce'],
                               'a': c['angleLimit'], 'gc': c['gravityCoef']}, **({'r': c['rest']} if c.get('rest') else {}),
                              **({'q': [d if m in (1, 4) else None for d, m in zip(c['limitDir'], c['angleMode'])]}
                                 if c.get('limitDir') else {}))
                         for c in cj['chains']
                         if all('%d:%d' % (i, i) in names for i in c['bones'])]
        # the links between chains (tools\chain.py's LINKS; Somnacanth's fins alone): each names its two chains by
        # their END bone, then [skipA, skipB, shrink, expand]
        if cj.get('links'):
            rec['chainLinks'] = [[cj['chains'][k['a']]['bones'][-1], cj['chains'][k['b']]['bones'][-1],
                                  k['skipA'], k['skipB'], k['shrink'], k['expand']] for k in cj['links']]
    return js, bin_, pending, rec


# a played parameter in a state's label, in plain words, the ones that say most first (glow_label)
GLOW_WORDS = {'Emissive_Intensity': 'glow', 'DetailEmissive_Intensity': 'glow', 'Emissivechange_intensity': 'glow',
              'EMI_MSK1_intensity': 'glow', 'EmissiveMaps_Intensity': 'bomb glow',
              'Emissive_Intensity_R': 'glow, region R', 'Emissive_Intensity_G': 'glow, region G',
              'Emissive_Intensity_B': 'glow, region B', 'R_EmissiveMask': 'mask R glow', 'G_EmissiveMask': 'mask G glow',
              'B_EmissiveMask': 'mask B glow', 'A_EmissiveMask': 'mask A glow', 'emiIntensity_sp': 'glow 1',
              'emiIntensity_sp2': 'glow 2', 'useUpperBody_intensity': 'upper body heat', 'useTail_intensity': 'tail heat',
              'toLv2': 'bomb level 2', 'toLv3': 'bomb level 3', 'emiColor_intensity': 'Risen glow',
              'EmissiveMask_intensity': 'mask glow', 'DetailEmissiveColorMap_brightness': 'brightness',
              'EmissiveOFF': 'glow on', 'futi_val': 'Risen edge', 'Emissive_speed': 'pulse speed',
              'BaseColorParam': 'body tint', 'changeDetailEmiColor': 'glow colour', 'Emissive_Color': 'glow colour'}


def glow_label(gid, mats):
    """A glow state with no name in GLOW_STATES: "State <id>: <parameter> <range while on>", from its own tracks -- the
    loop's range, or the whole range of a state that plays once (2026-12-06; Raven: "Review other monsters for for glow
    effects", "And implement their behaviors": 40-odd models gained states, and a bare number says nothing). The
    widest-ranging scalar parameters are named, at most two; the files do not say what starts a group."""
    seen, once = {}, True
    for mat in mats:
        st = ((mat.get('extras') or {}).get('anim') or {}).get('states', {}).get(str(gid))
        once = once and not (st and st.get('loop'))
        for ph in ('loop', 'in', 'out') if st else ():
            for p, tr in st.get(ph, {}).items():
                vs = [k[1] for k in tr['keys']]
                if p in seen.get('_ph', {}) and seen['_ph'][p] != ph:
                    continue
                seen.setdefault('_ph', {})[p] = ph
                if isinstance(vs[0], list):
                    seen.setdefault(p, None)
                else:
                    # a state with no loop plays once and holds its end: its whole range says more than the end
                    lo, hi = (min(vs), max(vs)) if ph == 'loop' or not st.get('loop') else (vs[-1], vs[-1])
                    old = seen.get(p)
                    seen[p] = (min(lo, old[0]), max(hi, old[1])) if old else (lo, hi)
    seen.pop('_ph', None)
    order = list(GLOW_WORDS)
    num = sorted(((p, r) for p, r in seen.items() if r),
                 key=lambda x: (order.index(x[0]) if x[0] in order else len(order), -x[1][1]))
    bits = ['%s %s' % (GLOW_WORDS.get(p, p), '%.3g' % r[0] if r[0] == r[1] else '%.3g - %.3g' % r) for p, r in num[:2]]
    rest = len(seen) - len(bits)
    if not bits:
        bits, rest = [GLOW_WORDS.get(p, p) for p in sorted(seen)[:2]], len(seen) - min(len(seen), 2)
    return 'State %d: %s%s%s' % (gid, ', '.join(bits), ' + %d more' % rest if rest > 0 else '', ', once' if once and seen else '')


# Labels for the glow states (see `glow` above). INFERRED, per group, from what it plays (tools\matanim.py <id>):
#   Crimson Glow  3: film / jet EmissiveChange 0.4 - 1.2 and the jets' burn (G_ALBRGHchange 1.4)   2: the body's burn
#                 (R_ALBRGHchange 1.4) and the eye darkening   11: every EmissiveChange up to 6 - 8   12: down to 0 and
#                 back to the resting value   4: every EmissiveChange to 0
#   Risen         16 + 17 (and 20 + 21, 22 + 23): the two halves of one state, one group per `kind` (5 and 2) -- the
#                 resting state is the pair 18 + 19 the same way. 16 + 17: BaseColorParam to white, EmissiveChange 1 - 2,
#                 the rim red. 3 / 11 / 12: the body's burn with its red ALBRGHchange_Emi_Color.
GLOW_STATES = {
    'em086_05': [('Wings charged (3)', [3]), ('Chest charged (2)', [2]), ('Wings and chest charged (3 + 2)', [3, 2]),
                 ('Burst (11)', [11]), ('Cooling down (12)', [12]), ('Glow off (4)', [4])],
    'em086_08': [('Risen burst (16 + 17)', [16, 17]), ('Risen, between (20 + 21)', [20, 21]),
                 ('Risen fading (22 + 23)', [22, 23]), ('Burn (3)', [3]), ('Burn, burst (11)', [11]),
                 ('Burn cooling (12)', [12]), ('Chest charged (2)', [2]), ('Glow off (4)', [4])],
    # The other Risen elders (2026-12-06; Raven: "Look over the Risen monsters since they should added effects").
    # Named from what each group plays, as above; "Risen burst" = the one that plays the body to white, the mask's
    # glows to red / orange at their highest strength and the rim to red, over a 426-frame `in` (440 on Shagaru).
    #   Risen Kushala    8: BaseColorParam > white, emiColor_G red (0.91 0.15 0.03), Emissive_Intensity 0.4 - 1.8
    #                    2: emiColor_G purple (0.46 0.38 0.56), the rim wider (futi_val 0.1 - 0.4)   9: a 400-frame glow
    #   Risen Chameleos  25: as Kushala's 8, Emissive_Intensity 0.3 - 0.6   26: the rim magenta (0.97 0.18 0.91),
    #                    emiColor_B lilac   27: emiColor_intensity 0 > 0.6, once   4: the wings' Emissive_Intensity
    #   Risen Teostra    kinds 6 + 7 are the two halves of one state (colours + strengths), as Valstrax's 5 + 2:
    #                    14 + 15 the second mask's tints to gold / orange, 20 + 21 to orange-red with the mane's glow
    #                    crimson; 22 + 23 and 24 + 25 the same two with a 200-frame `in`. Kind 3 (2 = 3, 12 = 13:
    #                    the same tracks twice) shifts the tints and the rim toward red; kind 5 (16 - 19) is four
    #                    levels of Emissive_Intensity; 4 a 400-frame glow.
    #   Risen Shagaru    11: BaseColorParam > white, emiColor_G red, emiColor_B gold, the detail glow on
    #                    10: BaseColorParam > warm white, emiColor_G lavender   8: the detail glow alone (0.25)
    #                    9: emiColor_G / _B rising over 610 frames, once
    'em024_08': [('Risen burst, red (8)', [8]), ('Purple glow (2)', [2]), ('Brief glow (9)', [9])],
    'em025_08': [('Risen burst, red (25)', [25]), ('Magenta rim (26)', [26]), ('Glow rising, once (27)', [27]),
                 ('Wing glow (4)', [4])],
    'em027_08': [('Risen burst, orange (14 + 15)', [14, 15]), ('Risen burst, red (20 + 21)', [20, 21]),
                 ('Risen burst, orange, quick (22 + 23)', [22, 23]), ('Risen burst, red, quick (24 + 25)', [24, 25]),
                 ('Heated colours (2)', [2]), ('Heated colours, redder (12)', [12]),
                 ('Flame glow, faint (18)', [18]), ('Flame glow, low (16)', [16]), ('Flame glow, medium (19)', [19]),
                 ('Flame glow, high (17)', [17]), ('Brief glow (4)', [4])],
    'em072_08': [('Risen burst, red and gold (11)', [11]), ('Lavender glow (10)', [10]), ('Detail glow (8)', [8]),
                 ('Glow rising, once (9)', [9])],
}


def publish_icons(keys):
    r"""The game's monster icons (natives/STM/gui/80_Texture/boss_icon/<id>_IAM.tex.28: 256 px BC7 with alpha, READ;
    large and small monsters alike) -> docs/assets/MonsterIcons/MHR-<id>_Icon.webp at 144 px, the other apps' icon
    size. The .tex files are kept under ..\raw\. Returns {key: icon path} for the folders that have one."""
    sys.path.insert(0, os.path.join(EXTRACT, 'tools'))
    import tex
    from pak import Fs
    fs = None
    os.makedirs(ICONS, exist_ok=True)
    out = {}
    for key in keys:
        stem = ICON_ALIAS.get(key, key)
        dst = os.path.join(ICONS, 'MHR-%s_Icon.webp' % stem)
        if not os.path.exists(dst):
            raw = os.path.join(EXTRACT, 'raw', *(ICON_PATH % stem).split('/'))
            if not os.path.exists(raw):
                fs = fs or Fs()
                if not fs.has('natives/STM/' + ICON_PATH % stem):
                    continue
                os.makedirs(os.path.dirname(raw), exist_ok=True)
                open(raw, 'wb').write(fs.read('natives/STM/' + ICON_PATH % stem))
            im, _ = tex.decode(raw)
            im.convert('RGBA').resize((144, 144), Image.LANCZOS).save(dst, 'WEBP', quality=90, exact=True, method=4)
        out[key] = 'assets/MonsterIcons/MHR-%s_Icon.webp' % stem
    return out


def publish_motions(key):
    r"""..\conv\monster\<key>\motions.json + mot\*.glb (tools\convert_anim.py) -> docs/poses/monsters/<key>/<list>.glb
    (hard links where the drive allows, else copies) and the entry's `lists`: one per motion list of the folder's
    motbank, labelled with its game file name, clips by the mot's own name."""
    mj = os.path.join(CONV, key, 'motions.json')
    if not os.path.exists(mj):
        return []
    man = json.load(open(mj, encoding='utf-8'))
    out = []
    for l in man['lists']:
        stem = l['stem'].replace('.motlist', '')
        rel = 'poses/monsters/%s/%s.glb' % (key, stem)
        src, dst = os.path.join(CONV, key, l['glb']), os.path.join(DOCS, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst):
            os.remove(dst)
        try:
            os.link(src, dst)
        except OSError:
            import shutil
            shutil.copyfile(src, dst)
        out.append({'id': '%s:%s' % (key, stem), 'stem': stem, 'file': rel, 'shared': False,
                    'label': stem, 'source': l['source'],
                    'clips': [{'clip': c['clip'], 'dur': c['dur'], 'frames': c['frames'], 'loop': c['loop']}
                              for c in l['clips']]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='', help='comma-separated folder keys; monsters.json keeps the others')
    ap.add_argument('--max', type=int, default=1024, help='largest texture side shipped (default 1024)')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--motions-only', action='store_true',
                    help='only republish the motion lists into the existing monsters.json (no models / textures)')
    ap.add_argument('--icons-only', action='store_true',
                    help='only republish the icons into the existing monsters.json (no models / textures)')
    a = ap.parse_args()
    if a.motions_only or a.icons_only:
        mon_path = os.path.join(DOCS, 'monsters.json')
        mj = json.load(open(mon_path, encoding='utf-8'))
        only = [k for k in a.only.split(',') if k]
        todo = [e for e in mj['monsters'] if not only or e['id'] in only]
        icons = publish_icons([e['id'] for e in todo]) if a.icons_only else {}
        for e in todo:
            if a.icons_only:
                e['icon'] = icons.get(e['id'])
                print('%s  icon %s' % (e['id'], e['icon']))
            if a.motions_only:
                e['lists'] = publish_motions(e['id'])
                print('%s  %d lists, %d clips' % (e['id'], len(e['lists']), sum(len(l['clips']) for l in e['lists'])))
        with open(mon_path, 'w', encoding='utf-8') as f:
            json.dump(mj, f, ensure_ascii=False, indent=1)
        return
    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(TEX, exist_ok=True)
    names = json.load(open(NAMES, encoding='utf-8')) if os.path.exists(NAMES) else {}

    keys = sorted(k for k in os.listdir(CONV)
                  if KEY_RE.match(k) and os.path.exists(os.path.join(CONV, k, 'manifest.json')))
    only = [k for k in a.only.split(',') if k]
    todo = [k for k in keys if not only or k in only]
    mon_path = os.path.join(DOCS, 'monsters.json')
    old = {}
    if only and os.path.exists(mon_path):
        old = {m['id']: m for m in json.load(open(mon_path, encoding='utf-8'))['monsters']}

    icons = publish_icons(todo)
    built, jobs = [], []
    for key in todo:
        kind, num, sub = KEY_RE.match(key).groups()
        nm = names.get(key) or {}
        e = {'id': key, 'em': kind + num, 'sub': sub, 'small': kind == 'ems',
             'name': nm.get('name'), 'nameRom': nm.get('name'), 'nameSource': nm.get('source'),
             'icon': icons.get(key), 'speciesIdx': nm.get('speciesCode'), 'species': nm.get('species'),
             'speciesSource': nm.get('speciesSource'), 'enemyType': nm.get('enemyType'),
             'sizeBase': 1.0, 'lists': publish_motions(key), 'parts': []}
        rel = 'models/monsters/%s.glb' % key
        js, bin_, pending, rec = repack(os.path.join(CONV, key, 'model.glb'), jobs)
        rec['glb'] = rel
        e.update(rec)
        e['boneNodes'] = bone_nodes(js)
        built.append((js, bin_, pending, os.path.join(DOCS, rel)))
        old[key] = e
        print('%s  %s' % (key, e['name'] or '(no name yet)'))

    uniq = sorted(set(jobs))
    print('textures: %d unique, max side %d' % (len(uniq), a.max))
    with ProcessPoolExecutor(a.jobs) as ex:
        res = dict(zip(uniq, ex.map(webp, [(p, k, a.max) for p, k in uniq], chunksize=2)))
    for js, bin_, pending, dst in built:
        for ex_, slot, job in pending:
            ex_[slot] = res[job][0]
        glb_write(dst, js, bin_)

    mons = sorted(old.values(), key=lambda m: (m['small'], m['id']))
    out = {'version': 1, 'generated': datetime.datetime.now().isoformat(timespec='seconds'),
           '_about': {
               'rom': 'Models, skeletons, materials and textures are read from the PC game files (MH Rise with '
                      'Sunbreak, re_chunk_000.pak + patch_001) by Rise-Extract\\tools: own KPKA pak, MESH, MDF2 and '
                      'TEX readers. Model folders are enemy/<em|ems>NNN/VV/mod (file names found by their hashes).',
               'inferred': 'Units are metres; the damage-overlay meshes are the ones whose material name contains '
                           '"damage"; texture channels (NRRT / NRMR: normal X in A, Y in G; ALBD alpha is not opacity, '
                           'the AlphaMap is, cut at the material\'s "Nuki", or "DitherAlpha" on the Rakna-Kadakis where 0 is no '
                           'cut); the normal map green flip; "@" texture paths '
                           'resolve to <path>.28.stm. bulk is a viewer construct: the area-weighted centroid of the spawn '
                           'meshes, put at the grid centre. See Rise-Extract\\CLAUDE.md.',
               'names': 'name / species from ..\\notes\\names.json (tools\\names.py: enemy type -> Tag_EM_Name text; '
                        'species = the Hunter\'s Notes family of MonsterListBossData_MR; see Rise-Extract\\CLAUDE.md).',
               'motions': 'lists: each folder\'s motbank motlists (tools\\convert_anim.py), clips by the mot\'s own name; '
                          'tracks on bones the mesh lacks are baked into the child below (in-between bones) or dropped.',
               'icons': 'gui/80_Texture/boss_icon/<id>_IAM (READ); em086_05 shows em086_00\'s (INFERRED: it has none of its own).',
               'not_read': 'Size multipliers, part breaks, cut tails, which mesh groups show at spawn (every '
                           'non-damage group is on). Small = the ems file prefix.',
               'textures': 'largest side %d (game base files up to 1024 for a body; the streaming copies, up to 4096, '
                           'are not used)' % a.max},
           'monsters': mons}
    with open(mon_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    size = sum(os.path.getsize(os.path.join(TEX, f)) for f in os.listdir(TEX))
    msize = sum(os.path.getsize(os.path.join(MODELS, f)) for f in os.listdir(MODELS))
    print('monsters.json: %d monsters; tex/ %d files %.1f MB; models %.1f MB' %
          (len(mons), len(os.listdir(TEX)), size / 1e6, msize / 1e6))


if __name__ == '__main__':
    main()
