# MH Rise Monster Viewer

A static web app: the MH Rise (Sunbreak) monsters in 3D, from the game's own models, skeletons and textures.
Forked from the MHW Monster Viewer, whose shell is the MHGU viewers', so the panels, camera bar, Lighting, Camera,
Effects, capture, Save / Open and themes are the MHGU viewers'.

2026-12-05: models, textures, icons (dropdown and theme swatches), names and species (monster list sorted by Hunter's Notes class), every motion list
(714 lists, 32,044 clips) and hit zones (values, shapes, heat map, game zone names). Not read yet: cut tails,
stagger / breaks / extracts.

## Build and run

```
python ..\tools\extract.py            # game paks -> ..\raw\enemy\...
python ..\tools\convert.py            # ..\raw -> ..\conv\monster\<emNNN_VV>\
python ..\tools\names.py              # names + species -> ..\notes\names.json
python ..\tools\convert_anim.py       # motbanks -> ..\conv\monster\<key>\mot\*.glb (about 10 minutes)
python scripts\build_viewer.py        # ..\conv\monster -> docs\  (--only em001_00,...  --max 2048; --motions-only)
python scripts\build_hitzones.py      # meat data + colliders -> docs\hitzones.json, docs\hitzones\*.bin
python dev\serve.py 5670              # http://localhost:5670
```

`docs\` is the whole app: `index.html`, `render\*.js`, `monsters.json`, `models\monsters\*.glb`, `tex\*.webp`,
`poses\monsters\<key>\*.glb` (2.6 GB, git-ignored: see Published), `hitzones.json`.
The data pipeline and what is READ / INFERRED are in `..\CLAUDE.md` (in the extraction folder, not in this repo).

## Published

https://armoredraven17.github.io/mhrise-monster-viewer/ (GitHub Pages, deployed by
`.github/workflows/deploy-pages.yml` on every push to `master`).

A Pages site may be no larger than 1 GB and the motions are 2.6 GB, so they are split off as in the MHW viewer. This
repo holds the page, models, textures and hit zones (about 0.33 GB). `scripts\publish_split.py` packs the motions by
monster into `mhrise-monster-viewer-motions-1` .. `-4`, each its own Pages site under 0.9 GB, and writes
`docs\motion-sites.json`. Served from anywhere but this machine, the page reads each monster's motions from its site
(Pages allows any origin); served locally it reads `docs\poses`.

```
python scripts\build_viewer.py             # rebuild docs\ (motions land in docs\poses)
python scripts\publish_split.py plan       # assign monsters to motion sites, write docs\motion-sites.json
python scripts\publish_split.py push       # stage + commit each motion repo (..\Rise-Motion-Sites), create, push
git add -A; git commit; git push           # then this repo
```

A monster keeps its motion site across runs; a new one goes to the first site with room, else a new site.

See [NOTICE.md](NOTICE.md) for the game-content notice and credits.

## AI Use

Anthropic's [Claude Code](https://claude.com/claude-code) was used for decoding the game files, extracting assets,
code generation and code assistance. However, this app was manually reviewed, tested, validated and revised by me.
