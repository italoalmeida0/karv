# Karv

[![CI](https://github.com/italoalmeida0/karv/actions/workflows/ci.yml/badge.svg)](https://github.com/italoalmeida0/karv/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-pure--rust-orange.svg)](Cargo.toml)

**Real-time 3D sculpting, PBR, rigging, animation & asset-repair studio built for AI iteration speed.**

Single binary. Zero GPU, Blender, Python, or FFmpeg dependencies. Runs in milliseconds over **CLI**, **HTTP daemon**, **MCP (Model Context Protocol)** with inline visual feedback, and an **in-process sandboxed Python 3** runtime.

---

## Made 100% by AI Agents with Karv

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/foliage_hero.png" alt="Tropical Jungle Foliage Diorama — Monte Carlo PathTrace 64 SPP + SVGF" width="100%" /><br/>
      <b>Tropical Jungle Foliage</b> — AAA Foliage &amp; Path Tracing<br/>
      <sub>369 parts · 127.5k tris · procedural 2D PBR maps · <code>PATHTRACE 64SPP +SVGF</code></sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/foliage_closeup.png" alt="Botanical Macro Close-Up — Procedural Albedo, Normal, Roughness &amp; Backlit SSS" width="100%" /><br/>
      <b>Macro Botanical Detail</b> — 2D PBR Texture Studio + Backlit SSS<br/>
      <sub>Micro-veins, alpha-cutout Monstera &amp; elephant-ear normal/ORM maps authored in Karv</sub>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" width="33%">
      <img src="docs/assets/helmet_hero.png" alt="Valkyrie MK-IV Orbital Helmet — PBR Dramatic" width="100%" /><br/>
      <b>Valkyrie MK-IV</b> — Hard-Surface PBR<br/>
      <sub>292 parts · 78.7k tris · <code>1.2 s</code> build · <a href="examples/orbital_helmet.py">script</a></sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/assets/island_hero.png" alt="Aetheria Floating Island Diorama — PBR Sunset" width="100%" /><br/>
      <b>Aetheria</b> — Stylized Floating Diorama<br/>
      <sub>522 parts · 122.8k tris · <code>3.8 s</code> build · <a href="examples/floating_island.py">script</a></sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/assets/aviator_hero.png" alt="Aviator — 1:1 Reference Character + Rig + Animation" width="100%" /><br/>
      <b>Aviator</b> — 1:1 Character + Rig &amp; Walk<br/>
      <sub>297 parts · 22.7k tris · 20 bones · 4 clips</sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/helmet_turntable.gif" alt="Valkyrie MK-IV 360° PBR Turntable" width="100%" /><br/>
      <sub>360° PBR Dramatic Turntable</sub>
    </td>
    <td align="center">
      <img src="docs/assets/island_turntable.gif" alt="Aetheria 360° PBR Sunset Turntable" width="100%" /><br/>
      <sub>360° PBR Sunset Turntable</sub>
    </td>
    <td align="center">
      <img src="docs/assets/aviator_walk.gif" alt="Aviator Walk Cycle in PBR Studio" width="100%" /><br/>
      <sub>Rigged Walk Cycle (PBR Studio)</sub>
    </td>
  </tr>
</table>

> Every image, PBR texture map, and animated GIF above was authored and rendered headlessly by Karv's pure-Rust CPU path tracer, raytracer, 2D PBR texture engine, and GIF/H.264 encoder — zero GPU, zero Blender, zero external Python or FFmpeg.

### Close-Ups, Lighting, Rigging & Automated Animation QA

<table>
  <tr>
    <td align="center" width="33%">
      <img src="docs/assets/helmet_alt.png" alt="Valkyrie MK-IV Rear 3/4 Night Neon" width="100%" /><br/>
      <sub><code>night_neon</code> PBR · corrugated hoses &amp; telemetry</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/assets/island_closeup.png" alt="Aetheria Tower, Trees &amp; Waterfall Close-up" width="100%" /><br/>
      <sub>Glazed pagoda roof, branching foliage, ferns &amp; water</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/assets/aviator_closeup.png" alt="Aviator Face, Goggles &amp; Helmet Close-up" width="100%" /><br/>
      <sub>1:1 reference-calibrated character &amp; floating helmet</sub>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/aviator_rig.png" alt="6-View Turnaround with 20-Bone Skeleton Overlay" width="100%" /><br/>
      <sub>6-view orthographic + hero turnaround with 20-bone skeleton overlay</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/aviator_anim_sheet.png" alt="8-Frame Walk Contact Sheet with Automated QA" width="100%" /><br/>
      <sub>8-frame animation contact sheet with automated <code>anim_diagnose</code> QA (<code>[OK]</code>, 0 warnings)</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>More orthographic &amp; turnaround diagnostic sheets</b></summary>
<br/>
<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/helmet_wire_sheet.png" alt="Valkyrie MK-IV 6-view turnaround" width="100%" /><br/>
      <sub>Valkyrie MK-IV — 6-view CAD turnaround</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/island_sheet.png" alt="Aetheria 6-view turnaround" width="100%" /><br/>
      <sub>Aetheria — 6-view diorama turnaround</sub>
    </td>
  </tr>
</table>
</details>

---

## Why Karv?

An AI agent *can* model a 3D character in Blender — it just takes an hour fighting verbose APIs, slow renders, and operational friction to finish a first draft. With Karv, that same draft takes **~10 minutes**, and every sculpt tweak, proportion edit, and multi-view visual check completes in **milliseconds**.

**Speed isn't just about finishing sooner — it's how you get dramatically better 3D art.** Give an AI one hour in Blender vs. one hour in Karv: Karv wins on final quality because every minute saved becomes **5–10× more inspect → critique → sculpt → refine cycles**, turning rough one-shot code into real craftsmanship.

Karv strips away every ounce of operational noise so the AI spends 100% of its budget on form, silhouette, materials, and motion:

- **Real-time visual feedback, pre-digested for AI:** Multi-view orthographic sheets with metric rulers, raytraced PBR studio previews, wireframe/normal/depth/zone passes, before/after displacement heatmaps, skeleton overlays, and 8–12 frame animation contact sheets returned inline via MCP.
- **Craftsmanship, not guesswork:** Full reference-image vision suite (`ref_measure`, `ref_palette`, `ref_grid`, `ref_calibrate`, `ref_solve_camera`, `ref_unproject`, `ref_ruler`, `ref_trace_*`, `ref_compare`, `part_compare`) so agents measure every proportion mathematically instead of eyeballing.
- **Import, inspect & fix external 3D assets:** Bring in existing `.glb`, `.gltf`, `.obj` (+ `.mtl`), or `.stl` models — including scans or AI-generated meshes — preserving embedded PBR textures, UVs, morphs, skeletons & animations, then diagnose, repair, split islands, re-sculpt, retexture, or re-rig them in seconds.
- **Self-contained & zero-friction:** Pure Rust binary with an embedded sandboxed Python 3 engine (`import karv`) running hundreds of batched modeling, material, and rigging calls in milliseconds with automatic atomic rollback on error.
- **Game-ready output:** Exports glTF 2.0 (`.glb`) with embedded PBR textures, UVs, skeletons, skin weights, morph targets, and animations — plus `.obj`, `.stl`, `.gif`, and self-contained H.264 `.mp4` video.

---

## Feature Overview

| Domain | Capabilities |
| :--- | :--- |
| **Organic, Foliage & Procedural Modeling** | Primitives, explicit-ring `loft`, `lathe`, `extrude`, `tube`, `ribbon`, `spike`, **arbitrary 2D-along-3D `sweep`** (Bishop frames, holonomy-free closed loops, presets `diamond`/`blade`/`hair_v`/`ribbon`/`channel`/`bevel_rect`), **3-silhouette superellipse `body`** (`plan`+`top`+`bottom`+`power` for boats, vehicles, boots, helmets & creatures), **curve & hanging-catenary `array_curve`** (`sag`, `roll_step_deg=90` chains, `tint_colors`, merged draw calls), curved double-sided foliage `card` (native `[0..1]²` UVs), `hollow_frame`, `gem`, `conform`, `place_on`, **exact bbox-face `align_part`**, dense merged `scatter_on` (up to 2,000 instances/draw call), `mirror_x`, groups, solo/lock/approve stages |
| **Sculpting, Zones, ARAP, Hair, Cloth & SDF Clay** | Semantic mesh zones (`zone_set`, `zone_from_bones`) with feathered `mask_zone` across sculpt/transform/paint, **curve-driven `sculpt_curve`** (`crease_clean`, `tuck_inward`, `muscle_ridge`, `flatten_plane`), **volume-preserving `deform_arap`**, **Front+Side 2D silhouette `fit_2d`**, **2D→3D `tex_displace`** (with gradient-adaptive subdiv), **crack-free local `subdivide_zone`**, **2D→3D `inflate_2d_shape`** (exact EDT volumes), **guide-curve `hair_groom`/`fur_groom`**, **zero-clipping PBD `cloth_fit`/`cloth_drape`**, real-time brushes (`grab`, `inflate`, `deflate`, `smooth`, `flatten`, `crease`, `pinch`, `clay`, `noise`), metaball SDF `clay_*`, FFD `lattice_*`, deformable `handles_*`, `morph_*` targets, proportional live low-poly `decimate(ratio=...)` |
| **Hard-Surface CAD** | Voxel/mesh `boolean` (`union`, `subtract`, `intersect`), `bevel`, `shell`, exact `cut_mesh` tailoring + automatic smooth `hem` piping, `inset_extrude`, linear/radial `array`, creased `subdivide`, `remesh`, `decimate` |
| **2D PBR Texture Studio** | Multi-threaded pure-Rust `tiny-skia` 6-channel PBR canvas (`Albedo`, 32-bit float `Height`, `Roughness`, `Metallic`, `Emissive`, `AO`) with auto 3×3 seamless tiling, ZBrush concentric `bevel` polygons, tapered V-groove `tex_crack`, painterly `tex_brush`/`tex_blade`, wind-swept `tex_scatter`, periodic `tex_noise` + compiled per-pixel `tex_expr` shader (`preserve_alpha` auto on cutouts, `zone("name")` / `thick` / `curv` / `ao` / `grad_y`), **3D mesh baking (`tex_bake_mesh`: raytraced 3D AO + welded Curvature + vertical gradient + raytraced Subsurface Thickness into UV space)**, **semantic `tex_zone_mask`**, **direct & multi-view 2D-to-UV projection (`tex_project` w/ `mirror_x`, `tex_project_multiview`)**, **photographic AO/Curvature/Thickness/Zones `tex_uv_guide` molds**, `tex_from_part` canvas recovery, OpenGL/DirectX Scharr Normal baking + BFS `alpha_bleed` cutout padding, 4-panel live 3D lit `tex_inspect` sheet, standalone PNG/ORM `tex_export`, and `tex_load` |
| **PBR Materials, UV & Painting** | Presets + named reusable `define_material` library (`metal`, `brushed_metal`, `gold`, `chrome`, `carbon_fiber`, `glass`, `water`, `car_paint`, `fabric`, `silk`, `leather`, `skin`, `realistic_skin`, `wax`, `marble`, `jade`, `hair`, `wood`, `brick`, `rock`, `emissive`, etc.), **Pre-Integrated Solid SSS LUT (`subsurface_color`)**, **Heitz GGX Anisotropy (`anisotropy`/`anisotropy_rotation`, exports `KHR_materials_anisotropy` to `.glb`)**, procedural bump maps, `tex_apply` + live tangent-space `normal_tex` across `shaded`/`toon`/`studio`/`pathtrace`, **anatomical & seam-split `uv_unwrap`** (`head_cyl`/`face`, conformal `lscm`, semantic `zone_atlas`, `atlas`, `world_box`, downhill `slope`/`roof`, `planar`/`cylindrical`/`spherical`), `uv_transform`, `inspect(mode="uv")` checker, `inspect(mode="unlit"|"lookdev_strip")`, `paint_fill`, `paint_wear`, `shade(..., normal_target='ellipsoid')` |
| **CPU Raytracer, Toon & Path Tracer** | Interactive `shaded` rasterizer (perforated `alpha_mode="MASK"` shadows), cel-shaded `toon` renderer (chromatic shadows + tinted ink outline), fast `studio` PBR raytracer, and full multi-bounce Monte Carlo `pathtrace` renderer (SAH BVH, GGX VNDF, NEE + MIS, thin-walled backlit foliage subsurface transmission, physical `area`/`disk`/`point`/`sun` lights via `light_add` & `set_environment`, Snell glass/water refraction, thin-lens DoF, SVGF wavelet + temporal denoiser, AgX-neutral tone map, fast surgical sub-frame `region`/`crop` rendering, and straight-alpha `transparent_bg` + `outline_px` for game inventory icons & sprites) |
| **Skeletal Rigging & Game Optimization** | Auto-fitted templates (`humanoid`, `humanoid_fingers`, `chibi`, `chibi_fingers`, `biped`, `quadruped`) with geodesic `fit_mode="topology"` for arbitrary poses, `rig_apply_pose_as_rest`, **2D Orthographic X-Ray Rig Sheet (`rig_inspect` / `inspect(mode="rig_xray")`: Front+Side+Top+Zoom with cm grid, protruding-joint red badges & exact mm clearance JSON)**, custom bones, **named equipment sockets (`rig_add_socket` + `attach_to_socket`)**, rigid & smooth skinning, **modular equipment weight transfer (`rig_transfer_weights`)**, UV/skin/zone-preserving QEM `decimate` + multi-level **`make_lods`**, and **`game_budget`** |
| **Animation & Video QA** | Parametric presets (`idle`, `walk`, `run`, `jump`, `wave`, `attack`, `celebrate`), custom keyframes, **analytic 2-bone IK keyframing (`anim_ik` with pole vectors, foot locking & socket targeting)**, 8–12 frame `anim_sheet`, automated `anim_diagnose` (floor clipping, detached parts, inverted bends), and pure-Rust BT.601 H.264 `.mp4` (up to `1080p60`) / `.gif` + `turntable` export |
| **1:1 Reference Matching** | Reference grid, color picker, foreground palette extraction, silhouette ratio measurement, radial contour tracing, camera solving (`ground_ellipse`, `pairs`, `part_pairs`, `auto`), pixel-to-3D unprojection, IoU comparison + Cyan/Red internal-line anaglyph & 2-landmark alignment (`ref_marks`/`render_marks`) |
| **Import & Mesh Repair** | Pure-Rust `.glb`, `.gltf`, `.obj` (+ `.mtl`), and `.stl` import preserving embedded PBR textures (`baseColor`, `metallicRoughness`, `normal`, `emissive`, `MASK`/`BLEND` alpha, `KHR_texture_transform`), UVs, morphs, rigs & animations; `mesh_diagnose`, `mesh_repair` (weld, degenerate cleanup, winding fix, hole fill), `split_islands`, `bake_textures` |
| **Script-First & Agent Integrations** | 15 compact `karv_*` MCP tools with progressive on-demand `karv_docs` discovery, persistent HTTP daemon (`karv serve`), CLI (`karv`), and embedded Python 3 sandbox supporting **multi-script pipelines (`paths=[...]`, local `import`, `karv.include()`), SHA-256 `karv.stage()` checkpoint caching, `karv.module_begin/end()` stale-part pruning, persistent `vars` & parametric `bbox`/`bone_pos`/`surface_point` queries** |

---

## Quick Start

### 1. Build from source (Rust 1.85+)

```bash
git clone https://github.com/italoalmeida0/karv.git
cd karv
cargo build --release --locked
./target/release/karv --version
./target/release/karv bench
```

### 2. Run the showcase scripts (no system Python required!)

```bash
# Hard-surface orbital helmet (292 parts, 78.7k tris, ~1.2 s)
karv run examples/orbital_helmet.py --local

# Stylized floating island diorama (522 parts, 122.8k tris, ~3.8 s)
karv run examples/floating_island.py --local

# Minimal quick-start rigged bot (32 parts, ~45 ms)
karv run examples/explorer_bot.py --local

# Import, diagnose, repair & render any external 3D asset (.glb/.gltf/.obj/.stl)
karv import model.glb --replace --ground
karv mesh-diagnose
karv mesh-repair --fill-holes
karv inspect --mode studio --out preview.png
```

### 3. Run in Docker (Linux, ~36 MB image)

```bash
# Build the multi-stage image
docker build -t karv .

# Run CLI commands directly
docker run --rm karv --version
docker run --rm karv bench

# Run a showcase script & write scenes/renders/GLB to your host folder
docker run --rm -v "$(pwd):/workspace" karv run /workspace/examples/orbital_helmet.py --local

# Run as an MCP server over stdio
docker run --rm -i -v "$(pwd):/workspace" karv mcp

# Run as an HTTP daemon on port 4729
docker run --rm -p 4729:4729 -v "$(pwd):/workspace" karv serve --sandbox
```

### 4. Connect as an MCP server (Antigravity, Claude Code, Cursor, etc.)

Add Karv to your MCP configuration:

```json
{
  "mcpServers": {
    "karv": {
      "command": "karv",
      "args": ["mcp"]
    }
  }
}
```

A ready-to-use plugin bundle (including [`plugin/skills/karv/SKILL.md`](plugin/skills/karv/SKILL.md)) is provided in [`plugin/`](plugin/).

---

## MCP Tool Surface (15 Tools)

Karv keeps its MCP tool schema compact and loads full parameter documentation on demand via `karv_docs`:

| Tool | Purpose |
| :--- | :--- |
| `karv_docs` | On-demand docs by topic (`index`, `workflow`, `modeling`, `hardsurface`, `sculpt`, `materials`, `textures`, `lighting`, `reference`, `rigging`, `animation`, `morphs`, `export`, `script`), keyword search, or command schema |
| `karv_script` | In-process sandboxed Python 3 (`import karv`), 10–500 batched modeling/texture/rigging calls in milliseconds with automatic atomic rollback |
| `karv_texture` | Procedural 2D/PBR texture studio: create/load canvases, bake OpenGL/DirectX Normal + AO + ORM maps, 4-panel 3D lit `tex_inspect`, `tex_apply` to 3D parts, standalone PNG `tex_export`, `tex_uv_guide` |
| `karv_project` | New/open/save `.karv.json`, undo/redo, named snapshots, staging/approval/locks, script prelude |
| `karv_part` | Primitives, external `.glb`/`.gltf`/`.obj`/`.stl` import & repair (`import_mesh`, `mesh_diagnose`, `mesh_repair`, `split_islands`, `bake_textures`), loft/lathe/extrude/tube/ribbon/spike, booleans, bevel, shell, inset, array, subdivide, materials & painting |
| `karv_sculpt` | Sculpting brushes (`grab`, `inflate`, `deflate`, `smooth`, `flatten`, `crease`, `pinch`, `clay`, `noise`) |
| `karv_clay` | SDF clay metaballs & QEM mesh building |
| `karv_lattice` | 3D free-form deformation (FFD) cages |
| `karv_handles` | Control handles & blendshape morph targets |
| `karv_rig` | Skeleton templates (with optional 20-bone fingers), custom bones, rigid & smooth skinning, posing |
| `karv_anim` | Parametric animation cycles, custom keyframes, contact sheets, automated QA diagnostics, H.264 MP4/GIF & turntables |
| `karv_inspect` | Inline PNG renders: single view, 6-panel turnaround sheets, PBR raytraced studio, skeleton overlay, diff, reference comparison |
| `karv_ref` | Reference image calibration, camera solving, unprojection, rulers, palette, color picker, vector tracing |
| `karv_batch` | Atomic JSON command batches |
| `karv_export` | Game-ready `.glb` (glTF 2.0), `.obj`, and `.stl` export |

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `KARV_PROJECTS_DIR` | `~/.karv/projects` | Default directory for saving/loading scenes and relative output paths |
| `KARV_HOST` | `127.0.0.1` | Bind address for `karv serve` (set `0.0.0.0` in containers) |
| `KARV_PORT` | `4729` | Default TCP port for `karv serve` and CLI daemon requests |
| `KARV_THREADS` | auto (capped) | Worker thread cap for CPU rendering and SDF operations |

---

## Testing

Run both the pure-Rust unit/integration test suite (`cargo test`) and the end-to-end Python suite:

```bash
cargo test
python tests/integration_test.py --bin ./target/release/karv
```

---

## License

[MIT](LICENSE) © 2026 Italo Almeida
