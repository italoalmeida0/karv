---
name: karv
description: >-
  Real-time 3D modeling, sculpting, hard-surface CAD, procedural 2D/PBR texture
  authoring (Albedo + F32 Height + Normal + Roughness + Metallic + AO + Emissive),
  external asset import/repair (.glb/.gltf/.obj/.stl), PBR materials/lighting,
  skeletal rigging, morph targets, animation (contact sheets + H.264 MP4/GIF),
  1:1 reference-matching, and export using Karv (`karv_*` MCP tools or `karv` CLI).
  Use whenever the user asks to create, import, fix, sculpt, edit, texture, paint
  PBR textures/2D decals, rig, animate, render, or export 3D models, characters,
  props, vehicles, architecture, or dioramas.
---

# Karv 3D & PBR Texture Studio

Use the **`karv`** MCP server (`karv_*` tools) by default — it returns rendered PNGs inline and keeps the scene warm in RAM. The identical `karv` CLI is also installed in `PATH` (`karv --help`, `karv run script.py`, `karv exec ...`).

**Why work iteratively here:** Every edit, sculpt, texture paint, and multi-view inspect finishes in milliseconds with zero operational friction — giving you 5–10× more inspect → critique → refine cycles than heavier tools. Never blind-dump a complex model in one script; sculpt like an artist, inspect visually at every step, and refine fast.

## Core Conventions
- **Coordinates:** right-handed Y-up, meters, `+Z` faces camera, `+X` = character left / viewer right, `-X` = character right / viewer left, `Y = 0` ground.
- **On-demand docs (never guess parameters):**
  - `karv_docs(topic="index")` -> topics: `workflow`, `modeling`, `hardsurface`, `sculpt`, `materials`, `textures`, `lighting`, `reference`, `rigging`, `animation`, `morphs`, `export`, `script`.
  - `karv_docs(cmd="<command>")` or `karv_docs(query="<keyword>")` -> exact parameter schemas.
  - Inside `karv_script`: `karv.docs(...)` and `karv.schema(cmd)`.
- **Fast batching:** Use `karv_script` (`import karv`) to execute 10–500 geometry/texture/material/rigging steps in one call with automatic atomic rollback on error.

## Procedural 2D PBR Texture Studio (`karv_texture` & `karv.tex_*`)
- Author seamless stylized or realistic PBR texture sets (or standalone 2D decals/sprites/signs) in pure Rust (`tiny-skia`) without any browser:
  - `tex_new(name, size=512, tile=True, bg=...)` -> 6 synchronized channels (`albedo`, 32-bit float `height`, `rough`, `metallic`, `emissive`, `ao`) with automatic 3×3 seamless tiling.
  - Draw all channels together via `tex_poly` (with concentric ZBrush `bevel` + `tilt` + `bevel_highlight` + `clip_next=True`), `tex_path` (SVG Bézier), `tex_rect`/`tex_circle`/`tex_ellipse`/`tex_arc`/`tex_line`/`tex_text`, `tex_brush`, `tex_blade`, `tex_crack` (tapered V-groove), fast Rust `tex_scatter`, periodic `tex_noise`, compiled per-pixel `tex_expr`, `tex_layer_begin`/`tex_layer_end`, and `tex_filter`.
  - Bake & visually verify: `tex_bake(name, normal_strength=2.8, normal_format="opengl"|"directx", ao_to_albedo=0.15, alpha_bleed=8)` (BFS cutout edge padding eliminates dark halos & cliff normals on leaves/decals) -> `tex_inspect(name, view="sheet", tile_2x2=True, light="sun"|"torch")` (4-panel Albedo + Normal + Height/Rough + 3D Lit + `seam_error`).
  - **3D Smart Material Baking & 2D-to-UV Decal Projection:** `tex_bake_mesh(name, part|parts[]|group, ao_rays=24, padding=8)` bakes raytraced 3D Ambient Occlusion (`ao`), welded 3D Curvature (`curv`: `>0.5` convex edge, `<0.5` crevice), and vertical height gradient (`grad_y`: `0..1`) into UV space — powering `tex_expr` (`ao`, `curv`, `grad_y`) and upgrading `tex_filter("edge_wear"|"cavity_tint")`. Use `tex_project(name, decal=..., part|group, view="front"|dir=..., origin?, width?, height?, max_angle_deg=75)` to stamp painted 2D decals (eyes, makeup, scars, tattoos, guild crests, runes) straight onto any 3D mesh's UVs with smooth grazing fade & gutter padding!
  - Export standalone PNGs (`tex_export(..., maps=["albedo","normal","roughness","height","ao","orm"])`), load external PNGs (`tex_load`), OR apply directly to 3D meshes (`tex_apply(name, part=..., uv_mode="slope"|"world_box", tile_size=1.2)` — note `roughness`/`metallic` default to `1.0` multiplier on the canvas ORM map, and `set_material(preset=...)` preserves those multipliers automatically) and verify alignment with `inspect(mode="uv")` or `tex_uv_guide(part)`.
  - `tex_expr` & `tex_noise` on `channel="albedo"` auto-preserve existing cutout alpha on transparent canvases unless `rgba()`/`#rrggbbaa` or `preserve_alpha=False` is used.
  - **Fast Surgical Renders & Transparent Game Icons:** Pass `region=[x0, y0, x1, y1]` (normalized `0..1` or pixels) to `inspect(mode="pathtrace"|"studio"|"shaded", ...)` to raytrace only a sub-frame crop at full camera resolution (5–15× faster 64 SPP polish loops!). Pass `transparent_bg=True` (plus optional `outline_px=2, outline_color="#141820"`) to render crisp straight-alpha PNG cutouts for game inventory icons, UI cards, and sprites!
  - **AAA Foliage & Environments:** Combine cutout leaf/frond/moss textures (`alpha_bleed=8`) with curved double-sided `card(name, width, length, bend_deg, arch, cup, axis="z"|"y"|"-y")` (native `[0..1]²` UVs), automatic curve-following UVs on `tube`/`loft` trunks & branches, dense `scatter_on(..., merge=True, count<=2000, tint_colors=[...], pitch_range, roll_range, y_range, up_axis="z"|"-y"|"y", up_blend)`, and `set_material(preset="foliage", subsurface=0.5, double_sided=True)` for backlit sunlit chlorophyll transmission in `pathtrace` & `studio`!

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
   - Use explicit-ring `loft`, `lathe`, `extrude`, `tube`/`ribbon`/`spike`/`sweep` (any 2D profile or preset `diamond`/`blade`/`hair_v`/`ribbon`/`channel`/`bevel_rect` along a 3D curve with Bishop frames & continuous UVs), `body` (watertight superellipse hull from 3 orthogonal silhouettes `plan`+`top`+`bottom`+`power` for boats, boots, helmets, vehicles & creatures), `array_curve` (hanging catenary chains `sag` + `roll_step_deg=90` + `up_axis="x"`, beaded necklaces, rivets, stitches), curved double-sided `card`, SDF `clay_*`, hard-surface `boolean`/`bevel`/`shell`/`cut_mesh` (exact tailoring + auto `hem_radius` piping)/`inset_extrude`/`array`/`subdivide`, and `sculpt` / `lattice_*` / `handles_*` / `conform` / `place_on` / `align_part` (exact bbox face/ground snapping) / `scatter_on(merge=True)`.
   - Inspect (`inspect`, `part_compare`, `ref_compare` — supports Cyan=Ref/Red=3D internal-line anaglyph + 2-landmark `ref_marks`/`render_marks`), refine until proportions and silhouettes match, then `approve_part` / `lock_part`.
3. **Materials, PBR textures, UVs & showcase:**
   - `set_material` presets (`metal`, `brushed_metal`, `gold`, `glass`, `water`, `car_paint`, `fabric`, `silk`, `leather`, `skin`, `realistic_skin`, `wax`, `marble`, `jade`, `hair`, `wood`, `brick`, `emissive`, etc. — with Pre-Integrated Solid SSS `subsurface_color` + Heitz GGX `anisotropy`/`anisotropy_rotation` exported as `KHR_materials_anisotropy`) + `tex_apply` + `uv_unwrap(mode="atlas"|"world_box"|"slope"|"roof"|"box"|"planar"|"cylindrical"|"spherical", tile_size=...)` + `uv_transform` + `paint_fill` + `paint_wear` + `shade(normal_target="ellipsoid", normal_blend=0.75)`.
   - Render hero previews with `inspect(mode="uv")` (UV checker), `inspect(mode="shaded")` (live tangent-space normal maps), `inspect(mode="toon")` (cel-shaded + chromatic shadows + tinted outline), `inspect(mode="studio", lighting="studio"|"daylight"|"sunset"|"night_neon"|"dramatic")`, OR full multi-bounce Monte Carlo GI with `inspect(mode="pathtrace", samples=32, bounces=5, denoise=true)` + custom `light_add` & `set_environment`.
4. **Rigging, morphs, animation, LODs & visual QA:**
   - `rig_template(preset="humanoid"|"chibi"|"biped"|"quadruped"|"humanoid_fingers"|"chibi_fingers", auto_fit=true)` + `rig_auto_bind` / `rig_bind_part` / `rig_skin_part` + `rig_add_socket(name, bone, pos?, rot_deg?)` (named glTF weapon/shield/hat attachment nodes). For modular armor/clothing sharing a base character rig, use `rig_transfer_weights(part|group, source="body")`. Verify bones & sockets with `inspect(skeleton=true)`.
   - Check game performance budget with `game_budget()` and generate UV/skin-preserving multi-level LODs (+ optional downscaled LOD GLBs) with `make_lods(ratios=[1.0, 0.5, 0.2], out_dir=..., tex_max_sizes=[1024, 512, 256])`.
   - Create clips via `anim_preset` (`idle`/`walk`/`run`/`jump`/`wave`/`attack`/`celebrate`), `anim_create` + `anim_keyframe`, or **`anim_ik`** (analytic 2-bone IK pinning feet to the ground or hands to sockets/props with zero sliding).
   - Always verify animations visually with `anim_sheet` + `anim_diagnose` before exporting `anim_video` (`.mp4` H.264 / `.gif`) or `export` (`.glb` / `.obj` / `.stl`).
