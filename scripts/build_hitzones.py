r"""Hit zones for the MH Rise Monster Viewer: docs\hitzones.json + docs\hitzones\<id>.bin (Raven, 2026-12-05: "Decode
names, species type ..., then move onto motions/clips, then hit zone info").

The contract is the MHGU / MHW Monster Viewers' hitzones.json, so the same panel code reads it:
  tables[t][slot] = {cut, impact, shot, fire, water, ice, thunder, dragon, stun, exhaust}
  capsules = [slot, part, shape, boneA, boneB, radius, ax, ay, az, bx, by, bz] (cm; bones = mesh bone index = gid)
  bin: u32 n_prims, n x u32 vertex count, one slot byte per vertex (255 = none), then one part byte per vertex.

Sources (READ from the game files unless marked; tools\rcol.py for the layouts):
  enemy/emNNN/VV/user_data/emNNN_VV_meat_data.user.2   the hit-zone values. A SLOT is one meat container (the index
      a damage shape names); a TABLE is one meat group index (the game state that picks a group is not read). A slot
      with fewer groups keeps its group 0 in the later tables (INFERRED). A container holding one all-zero group is
      unused (mhrice's rule; Rathian's 7..15) and is not listed.
  enemy/emNNN/VV/collision/emNNN_VV_colliders.rcol.20  the hurt shapes: every collider whose user data is an
      EmHitDamageShapeData, its meat (= slot), its bones and sphere / capsule; its group's EmHitDamageRSData gives the
      parts group (= part). Left out (drawn neither in the bake nor as capsules): colliders whose ignore tags include
      the ride-acceptance extra shape, the Rampage-only shapes or the arrow deflectors (by the tags' own names).
  data/Define/Common/HunterNote/MonsterListBossData_MR.user.2   slot names: the Hunter's Notes part list of the
      monster (part name id, meat); name = HN_Hunternote_Menu.msg HN_Hunternote_ML_Tab_02_PartsNN (NN < 71), else
      HN_Hunternote_Menu_MR.msg HN_Hunternote_ML_Tab_02_Parts{NN - 70}_MR (INFERRED by fit, as the species labels).
Columns: cut / impact / shot = the file's slash / strike / shell; fire, water, ice, thunder (elect), dragon; stun =
piyo (100 on heads). exhaust: Rise stores none (null).
The heat-map bake is the MHGU / MHW rule, in the bind pose: per vertex, the smallest shape that contains it and hangs
off its dominant-weight bone, else the smallest containing shape, else the nearest shape surface.

usage: python build_hitzones.py [id ...]
"""
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(os.path.dirname(HERE), 'docs')
EXTRACT = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(EXTRACT, 'raw')
sys.path.insert(0, os.path.join(EXTRACT, 'tools'))
import msg  # noqa: E402
import names  # noqa: E402
import rcol  # noqa: E402
from pak import Fs  # noqa: E402

TYPES = ['cut', 'impact', 'shot', 'fire', 'water', 'ice', 'thunder', 'dragon', 'stun', 'exhaust']
FROM = {'cut': 'slash', 'impact': 'strike', 'shot': 'shell', 'fire': 'fire', 'water': 'water', 'ice': 'ice',
        'thunder': 'elect', 'dragon': 'dragon', 'stun': 'piyo'}
LEFT_OUT_TAGS = ('操獣受付中の追加アタリ', '百竜時のみON', '矢弾き')   # ride extra, Rampage only, arrow deflect
NONE = 255
_fs = None


def fs():
    global _fs
    if _fs is None:
        _fs = Fs()
    return _fs


def game(rel):
    """natives/STM/<rel> (cached under raw\\) or None"""
    out = os.path.join(RAW, rel.replace('/', os.sep))
    if os.path.exists(out):
        return open(out, 'rb').read()
    if not fs().has('natives/STM/' + rel):
        return None
    b = fs().read('natives/STM/' + rel)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, 'wb').write(b)
    return b


# ---- glb -----------------------------------------------------------------------------------------------------------
def glb_read(path):
    d = open(path, 'rb').read()
    n = struct.unpack_from('<I', d, 12)[0]
    js = json.loads(d[20:20 + n])
    o = 20 + n
    bl = struct.unpack_from('<I', d, o)[0]
    return js, d[o + 8:o + 8 + bl]


CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def acc(js, bin_, i):
    a = js['accessors'][i]
    bv = js['bufferViews'][a['bufferView']]
    dt = np.dtype(CT[a['componentType']])
    nc = NC[a['type']]
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    stride = bv.get('byteStride', 0) or dt.itemsize * nc
    raw = np.frombuffer(bin_, dtype=np.uint8, count=stride * (a['count'] - 1) + dt.itemsize * nc, offset=off)
    out = np.lib.stride_tricks.as_strided(raw, shape=(a['count'], dt.itemsize * nc), strides=(stride, 1))
    v = np.ascontiguousarray(out).view(dt).reshape(a['count'], nc)
    if a.get('normalized'):
        v = v.astype(np.float32) / np.iinfo(dt).max
    return v


def prims_in_viewer_order(js):
    """[(mesh, primitive, node)] in the order the viewer numbers them (three.js depth-first, a node's primitives
    before its children)."""
    out = []

    def visit(ni):
        nd = js['nodes'][ni]
        if 'mesh' in nd:
            for pi in range(len(js['meshes'][nd['mesh']]['primitives'])):
                out.append((nd['mesh'], pi, ni))
        for c in nd.get('children', []):
            visit(c)
    for ni in js['scenes'][js.get('scene', 0)]['nodes']:
        visit(ni)
    return out


def seg_dist(P, A, B):
    ab = B - A
    L = float(ab @ ab)
    if L < 1e-12:
        return np.linalg.norm(P - A, axis=1)
    t = np.clip((P - A) @ ab / L, 0.0, 1.0)
    return np.linalg.norm(P - (A + t[:, None] * ab), axis=1)


# ---- names ---------------------------------------------------------------------------------------------------------
class Notes:
    def __init__(self):
        self.list = names.monster_list(game('data/Define/Common/HunterNote/MonsterListBossData_MR.user.2'))
        self.menu = msg.table(game('Message/HunterNote/HN_Hunternote_Menu.msg.539100710'))
        self.menu_mr = msg.table(game('Message/HunterNote_MR/HN_Hunternote_Menu_MR.msg.539100710'))

    def part_name(self, p):
        if p < 71:
            lab = 'HN_Hunternote_ML_Tab_02_Parts%02d' % p
            return self.menu.get(lab), lab
        lab = 'HN_Hunternote_ML_Tab_02_Parts%d_MR' % (p - 70)
        return self.menu_mr.get(lab), lab

    def slot_names(self, em_type):
        """meat -> (name, label) from the Hunter's Notes part list (group-0 entries first)"""
        rec = self.list.get(em_type)
        out = {}
        if not rec:
            return out
        for p in sorted(rec['parts'], key=lambda p: p['meat_group']):
            nm, lab = self.part_name(p['part'])
            if nm and '#Rejected#' not in nm and p['meat'] not in out:
                out[p['meat']] = (nm, lab)
        return out


# ---- one monster ---------------------------------------------------------------------------------------------------
def build(m, notes):
    mid = m['id']
    em, vv = mid.split('_')
    meat_b = game('enemy/%s/%s/user_data/%s_meat_data.user.2' % (em, vv, mid))
    col_b = game('enemy/%s/%s/collision/%s_colliders.rcol.20' % (em, vv, mid))
    if not (meat_b and col_b):
        return None, 'no meat_data / colliders'
    meat = rcol.meat(meat_b)
    col = rcol.read(col_b)
    bone_of = {n: i for i, n in enumerate(m['boneNames'])} if m.get('boneNames') else None

    defined = [i for i, groups in enumerate(meat)
               if not (len(groups) == 1 and not any(groups[0].values()))]
    ntab = max([len(meat[i]) for i in defined] or [1])
    tables, froms = [], []
    for t in range(ntab):
        tab, frm = [], []
        for i, groups in enumerate(meat):
            g = t if t < len(groups) else 0
            frm.append(g)
            row = groups[g] if groups else {}
            tab.append({ty: (row.get(FROM[ty]) if ty in FROM and row else None) for ty in TYPES})
        tables.append(tab)
        froms.append(frm)
    tnames = ['Group %d' % t for t in range(ntab)]
    tnotes = ['Meat group %d of each hit zone (which game state selects it is not read). A zone with fewer groups '
              'keeps its group 0 here (INFERRED).' % t for t in range(ntab)]

    left_bits = 0
    for k, tg in enumerate(col['tags']):
        if tg in LEFT_OUT_TAGS:
            left_bits |= 1 << k
    caps, internal, parts_named, left, unknown_bone = [], {}, {}, 0, 0
    for g in col['groups']:
        pg = g['data'].get('parts_group') if g['data'] and 'parts_group' in g['data'] else None
        for c in g['colliders']:
            d = c['data'] or {}
            if 'meat' not in d or c['shape'] not in (1, 3):
                continue
            if c['tags'] & left_bits:
                left += 1
                continue
            a, b = bone_of.get(c['boneA']), bone_of.get(c['boneB'])
            if a is None or (c['shape'] == 3 and b is None):
                unknown_bone += 1
                continue
            sl = d['meat']
            shape = 0 if c['shape'] == 1 else (1 if a == b else 2)
            caps.append([sl, pg if pg is not None else NONE, shape, a, b if shape == 2 else 65535,
                         round(c['r'] * 100, 3)] + [round(v * 100, 3) for v in c['a']] +
                        [round(v * 100, 3) for v in c['b']])
            internal.setdefault(sl, [])
            if c['name'] not in internal[sl]:
                internal[sl].append(c['name'])
            if pg is not None:
                parts_named.setdefault(pg, g['name'])

    # the bake, in the bind pose of the shipped model
    glb = os.path.join(DOCS, m['glb'].replace('/', os.sep))
    js, bin_ = glb_read(glb)
    skin = js['skins'][0]
    ibm = acc(js, bin_, skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
    import re
    gid_world, joint_gid = {}, []
    for j, ni in enumerate(skin['joints']):
        mm = re.match(r'^\d+:(\d+)(_s)?$', js['nodes'][ni].get('name', ''))
        gid = int(mm.group(1)) if mm else None
        joint_gid.append(gid)
        if gid is not None:
            gid_world[gid] = np.linalg.inv(ibm[j])
    shapes, skipped = [], 0
    for cp in caps:
        sl, part, shape, a, b, r = cp[:6]
        wb = b if shape == 2 else a
        if a not in gid_world or wb not in gid_world:
            skipped += 1
            continue
        A = (gid_world[a] @ np.array([cp[6] / 100, cp[7] / 100, cp[8] / 100, 1.0]))[:3]
        B = A if shape == 0 else (gid_world[wb] @ np.array([cp[9] / 100, cp[10] / 100, cp[11] / 100, 1.0]))[:3]
        shapes.append((sl, part, A, B, r / 100, {a, b} if shape == 2 else {a}))
    prims = prims_in_viewer_order(js)
    counts, slot_bytes, part_bytes, used = [], [], [], set()
    vol = np.array([np.pi * r * r * (4 / 3 * r + np.linalg.norm(B - A)) for _, _, A, B, r, _ in shapes])
    jg = np.array([g if g is not None else -1 for g in joint_gid])
    for mi, pi, ni in prims:
        pr = js['meshes'][mi]['primitives'][pi]
        P = acc(js, bin_, pr['attributes']['POSITION']).astype(np.float64)
        n = len(P)
        counts.append(n)
        if not shapes:
            slot_bytes.append(np.full(n, NONE, np.uint8))
            part_bytes.append(np.full(n, NONE, np.uint8))
            continue
        Jn = acc(js, bin_, pr['attributes']['JOINTS_0']) if 'JOINTS_0' in pr['attributes'] else np.zeros((n, 4), int)
        Wt = acc(js, bin_, pr['attributes']['WEIGHTS_0']) if 'WEIGHTS_0' in pr['attributes'] else np.ones((n, 4))
        dom = jg[Jn[np.arange(n), np.argmax(Wt, axis=1)].astype(int)]
        D = np.stack([seg_dist(P, A, B) - r for _, _, A, B, r, _ in shapes], axis=1)
        inside = D <= 0
        on_dom = np.stack([np.isin(dom, list(bs)) for *_, bs in shapes], axis=1)
        big = np.where(inside & on_dom, vol[None, :], np.inf)
        pick = np.argmin(big, axis=1)
        ok = np.isfinite(big[np.arange(n), pick])
        big2 = np.where(inside, vol[None, :], np.inf)
        pick2 = np.argmin(big2, axis=1)
        ok2 = np.isfinite(big2[np.arange(n), pick2])
        near = np.argmin(D, axis=1)
        choice = np.where(ok, pick, np.where(ok2, pick2, near))
        sl = np.array([s[0] for s in shapes], np.uint8)[choice]
        pa = np.array([min(s[1], NONE) for s in shapes], np.uint8)[choice]
        slot_bytes.append(sl)
        part_bytes.append(pa)
        used.update(int(x) for x in np.unique(sl))
    os.makedirs(os.path.join(DOCS, 'hitzones'), exist_ok=True)
    with open(os.path.join(DOCS, 'hitzones', mid + '.bin'), 'wb') as f:
        f.write(struct.pack('<I', len(counts)) + struct.pack('<%dI' % len(counts), *counts))
        for a in slot_bytes:
            f.write(a.tobytes())
        for a in part_bytes:
            f.write(a.tobytes())
    sn = notes.slot_names(int(em[-3:]) | int(vv) << 8) if em.startswith('em') and not em.startswith('ems') else {}
    npart = max([p for p in parts_named] + [-1]) + 1
    rec = {
        'bin': 'hitzones/%s.bin' % mid, 'prims': list(range(len(prims))),
        'tables': tables, 'tableNames': tnames, 'tableNotes': tnotes, 'tableRows': froms,
        'slotsUsed': sorted(used), 'slotsDefined': defined,
        'slotNames': {str(k): v[0] for k, v in sn.items() if k in defined},
        'slotNameSources': {str(k): v[1] for k, v in sn.items() if k in defined},
        'internal': {str(k): v for k, v in internal.items()},
        'parts': [{'stagger': None, 'break': None, 'extract': None, 'internal': parts_named.get(i)}
                  for i in range(npart)],
        'partsUsed': sorted(parts_named),
        'capsules': caps, 'capsuleFlags': [0] * len(caps),
        'source': {'meat': 'natives/STM/enemy/%s/%s/user_data/%s_meat_data.user.2' % (em, vv, mid),
                   'colliders': 'natives/STM/enemy/%s/%s/collision/%s_colliders.rcol.20' % (em, vv, mid)},
    }
    return rec, '%d zones (%d named), %d tables, %d shapes (%d left out by tag, %d unknown bone, %d unbound), %d painted' % (
        len(defined), len(rec['slotNames']), ntab, len(caps), left, unknown_bone, skipped, len(used))


ABOUT = {
    'source': 'MH Rise game files: enemy/<em>/<vv>/user_data/<id>_meat_data.user.2 (hit-zone values), '
              'collision/<id>_colliders.rcol.20 (hurt shapes), MonsterListBossData_MR.user.2 + HN_Hunternote_Menu '
              'messages (zone names). Built by scripts\\build_hitzones.py; the contract is the MHGU / MHW Monster '
              'Viewers\' hitzones.json.',
    'types': TYPES,
    'columns': 'cut / impact / shot = the file\'s slash / strike / shell; fire, water, ice, thunder, dragon; stun = '
               'piyo; Rise stores no exhaust value (null).',
    'slots': 'one per meat container (the index a damage shape names); slotNames = the Hunter\'s Notes part name of '
             'that meat (game text); internal = the collider names that carry it (game developer labels).',
    'tables': 'one per meat group index (tableNotes); tableRows[t][slot] = the group used.',
    'parts': 'parts groups (snow.enemy.EnemyDef.PartsGroup) from each collider group\'s EmHitDamageRSData; '
             'stagger / break / extract are not decoded (datatune not read).',
    'capsules': '[slot, part, shape (0 sphere, 1 capsule on one bone, 2 capsule between two bones), boneA, boneB '
                '(65535 none), radius, A xyz, B xyz] in cm, A in boneA\'s frame and B in boneB\'s, bones by mesh index.',
    'capsuleFlags': 'all 0: every shape kept is drawn (ride-extra, Rampage-only and arrow-deflect shapes are left '
                    'out at build time).',
    'never': 0, 'special': 0,
    'bin': 'u32 n_prims, n x u32 vertex count, slot byte per vertex (255 none), then part byte per vertex. Prim i = '
           'the viewer\'s mesh ordinal i.',
}


def main(only):
    mons = json.load(open(os.path.join(DOCS, 'monsters.json'), encoding='utf-8'))['monsters']
    out_path = os.path.join(DOCS, 'hitzones.json')
    out = {'_about': ABOUT, 'monsters': {}}
    if only and os.path.exists(out_path):
        out['monsters'] = json.load(open(out_path, encoding='utf-8')).get('monsters', {})
    notes = Notes()
    sys.path.insert(0, os.path.join(EXTRACT, 'tools'))
    from mesh import Mesh
    for m in mons:
        if only and m['id'] not in only:
            continue
        em, vv = m['id'].split('_')
        mp = os.path.join(RAW, 'enemy', em, vv, 'mod', m['id'] + '.mesh.2109148288')
        m = dict(m, boneNames=[b['name'] for b in Mesh(mp).bones])
        try:
            rec, note = build(m, notes)
        except Exception as ex:                         # noqa: BLE001
            import traceback
            traceback.print_exc()
            rec, note = None, 'FAILED %r' % ex
        print('%-10s %-22s %s' % (m['id'], (m.get('name') or '')[:22], note), flush=True)
        if rec:
            out['monsters'][m['id']] = rec
        else:
            out['monsters'].pop(m['id'], None)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, separators=(',', ':'))
    print('wrote', out_path, len(out['monsters']), 'monsters')


if __name__ == '__main__':
    main(sys.argv[1:])
