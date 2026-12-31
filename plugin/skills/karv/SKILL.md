---
name: karv
description: >-
  Real-time 3D modeling, sculpting, hard-surface CAD, external asset import/repair
  (.glb/.gltf/.obj/.stl), PBR materials/lighting, skeletal rigging, morph targets,
  animation (contact sheets + H.264 MP4/GIF), 1:1 reference-matching, and export
  using Karv (`karv_*` MCP tools or `karv` CLI). Use whenever the user asks to
  create, import, fix, sculpt, edit, texture, rig, animate, render, or export 3D
  models, characters, props, vehicles, architecture, or dioramas.
---

# Karv 3D Studio

Use the **`karv`** MCP server (`karv_*` tools) by default — it returns rendered PNGs inline and keeps the scene warm in RAM. The identical `karv` CLI is also installed in `PATH` (`karv --help`, `karv run script.py`, `karv exec ...`).

**Why work iteratively here:** Every edit, sculpt, and multi-view inspect finishes in milliseconds with zero operational friction — giving you 5–10× more inspect → critique → refine cycles than heavier tools. Never blind-dump a complex model in one script; sculpt like an artist, inspect visually at every step, and refine fast.

## Core Conventions
- **Coordinates:** right-handed Y-up, meters, `+Z` faces camera, `+X` = character left / viewer right, `-X` = character right / viewer left, `Y = 0` ground.
- **On-demand docs (never guess parameters):**
  - `karv_docs(topic="index")` -> topics: `workflow`, `modeling`, `hardsurface`, `sculpt`, `materials`, `lighting`, `reference`, `rigging`, `animation`, `morphs`, `export`, `script`.
  - `karv_docs(cmd="<command>")` or `karv_docs(query="<keyword>")` -> exact parameter schemas.
  - Inside `karv_script`: `karv.docs(...)` and `karv.schema(cmd)`.
- **Fast batching:** Use `karv_script` (`import karv`) to execute 10–500 geometry/material/rigging steps in one call with automatic atomic rollback on error.

## Importing & Fixing External 3D Assets
- `import_mesh(path=".glb|.gltf|.obj|.stl", replace=true, ground=true, normalize_height?)` preserves embedded PBR textures (`albedo`, `metallicRoughness`, `normal`, `emissive`, `MASK`/`BLEND` alpha), UVs, morphs, skeletons, and animations.
- Cleanup toolkit: `mesh_diagnose()` -> `mesh_repair(fill_holes=true, fix_normals=true)` -> `split_islands(part=...)` -> `bake_textures(part=...)` (when repainting or remeshing).

## Craftsmanship Workflow (From Scratch or 1:1 Reference)
Work iteratively, part by part, verifying visually after every stage:

1. **Measure & calibrate the reference first:**
   - `new(name)` -> `ref_set(path)` -> `plan_set(stages=[...])`
   - `ref_measure()`, `ref_palette(count=16)`, `ref_grid(divisions=10)`, `ref_calibrate(height=...)`, `ref_analyze()`
   - Solve camera with `ref_solve_camera(ground_ellipse | pairs | part_pairs | auto)` and use `ref_unproject` / `ref_ruler` / `ref_trace_*` to measure every sub-feature instead of eyeballing.
2. **Build & refine per part/group:**
   - Always assign descriptive `name` and `group` (e.g., `head`, `hair`, `torso`, `boots`, `goggles`) for clean soloing, `part_compare`, and deterministic `rig_auto_bind`.
   - Use explicit-ring `loft`, `lathe`, `extrude`, `tube`/`ribbon`/`spike`, SDF `clay_*`, hard-surface `boolean`/`bevel`/`shell`/`inset_extrude`/`array`/`subdivide`, and `sculpt` / `lattice_*` / `handles_*` / `conform` / `place_on`.
   - Inspect (`inspect`, `part_compare`, `ref_compare`), refine until proportions and silhouettes match, then `approve_part` / `lock_part`.
3. **Materials, painting & PBR showcase:**
   - `set_material` presets (`metal`, `gold`, `glass`, `water`, `car_paint`, `fabric`, `leather`, `skin`, `wood`, `brick`, `emissive`, etc. — preserves imported PBR textures unless `clear_textures=true`) + `paint_fill` + `paint_wear` + `uv_unwrap`.
   - Render hero previews with `inspect(mode="studio", lighting="studio"|"daylight"|"sunset"|"night_neon"|"dramatic")` (supports both single views and `sheet=true` 6-panel turnarounds).
4. **Rigging, morphs, animation & visual QA:**
   - `rig_template(preset="humanoid"|"chibi"|"biped"|"quadruped"|"humanoid_fingers"|"chibi_fingers", auto_fit=true)` + `rig_auto_bind` / `rig_bind_part` / `rig_skin_part`. Verify alignment with `inspect(skeleton=true)`.
   - Create clips via `anim_preset` (`idle`/`walk`/`run`/`jump`/`wave`/`attack`/`celebrate`) or `anim_create` + `anim_keyframe`.
   - Always verify animations visually with `anim_sheet` + `anim_diagnose` before exporting `anim_video` (`.mp4` H.264 / `.gif`) or `export` (`.glb` / `.obj` / `.stl`).
