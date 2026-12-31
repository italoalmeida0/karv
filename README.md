# Karv

[![CI](https://github.com/italoalmeida0/karv/actions/workflows/ci.yml/badge.svg)](https://github.com/italoalmeida0/karv/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-pure--rust-orange.svg)](Cargo.toml)

**A fast, self-contained 3D sculpting, PBR, rigging & animation studio built for AI agents.**

Single binary. Zero GPU, Blender, Python, or FFmpeg dependencies. Runs in milliseconds over **CLI**, **HTTP daemon**, **MCP (Model Context Protocol)** with inline visual feedback, and an **in-process sandboxed Python 3** runtime.

---

<p align="center">
  <img src="docs/assets/explorer_bot_studio.png" alt="Karv PBR Studio render" width="38%" />
  <img src="docs/assets/explorer_bot_rig.png" alt="Karv 6-view turnaround with 20-bone skeleton overlay" width="58%" />
</p>
<p align="center">
  <img src="docs/assets/explorer_bot_wave.png" alt="Karv 8-frame animation contact sheet with automated QA" width="96%" />
</p>

> All renders above were generated headlessly by [`examples/explorer_bot.py`](examples/explorer_bot.py) using Karv's pure-Rust CPU raytracer, skeleton overlay, and animation QA contact sheet — in under 1 second.

---

## Why Karv?

AI agents struggle with traditional 3D tools: GUI apps like Blender are slow and opaque, while pure code generators stack crude geometric primitives blindly without visual verification.

Karv gives AI agents an **iterative, visual sculpting workflow** designed from the ground up for real-time agent feedback:

- **Visual feedback on every step:** Multi-view orthographic sheets, PBR raytraced studio previews, wireframe/normal/depth/zone passes, before/after displacement heatmaps, skeleton overlays, and 8–12 frame animation contact sheets returned inline via MCP.
- **Craftsmanship, not guesswork:** Reference-image vision suite (`ref_measure`, `ref_palette`, `ref_grid`, `ref_calibrate`, `ref_solve_camera`, `ref_unproject`, `ref_ruler`, `ref_trace_*`, `ref_compare`, `part_compare`) so agents measure proportions mathematically instead of eyeballing.
- **Self-contained & blazingly fast:** Written in pure Rust with an embedded sandboxed Python 3 engine (`import karv`) supporting 10–500 batched geometry/material/rigging calls in ~20 ms with automatic atomic rollback on error.
- **Game-ready output:** Exports glTF 2.0 (`.glb`) with PBR textures/roughness/metallic/emissive, UVs, skeletons, skin weights, morph targets, and animations — plus `.obj`, `.stl`, `.gif`, and self-contained H.264 `.mp4` video.

---

## Feature Overview

| Domain | Capabilities |
| :--- | :--- |
| **Organic & Procedural Modeling** | Primitives, explicit-ring `loft`, `lathe`, `extrude`, `tube`, `ribbon`, `spike`, `strand`, `hollow_frame`, `gem`, `conform`, `place_on`, `mirror_x`, groups, solo/lock/approve stages |
| **Sculpting & SDF Clay** | Real-time brushes (`grab`, `inflate`, `deflate`, `smooth`, `flatten`, `crease`, `pinch`, `clay`, `noise`), metaball SDF `clay_*` with QEM decimation, FFD `lattice_*`, deformable `handles_*`, `morph_*` targets |
| **Hard-Surface CAD** | Voxel/mesh `boolean` (`union`, `subtract`, `intersect`), `bevel`, `shell`, `inset_extrude`, linear/radial `array`, creased `subdivide`, `remesh`, `decimate` |
| **PBR Materials & Painting** | Presets (`metal`, `gold`, `glass`, `water`, `car_paint`, `fabric`, `leather`, `skin`, `wood`, `brick`, `rock`, `emissive`, etc.), procedural bump maps, `paint_fill` (solid/jitter/noise/height/checker), `paint_wear`, `uv_unwrap` |
| **CPU Raytracer & Diagnostics** | Interactive `shaded` rasterizer + raytraced `studio` renderer with 6 lighting presets (`studio`, `daylight`, `miami`, `sunset`, `night_neon`, `dramatic`), soft AO/shadows, reflections, refractions, skeleton overlays, and diff heatmaps |
| **Skeletal Rigging** | Auto-fitted templates (`humanoid`, `humanoid_fingers`, `chibi`, `chibi_fingers`, `biped`, `quadruped`), custom bones, rigid per-part binding (`rig_auto_bind`, `rig_bind_part`), and joint-focused smooth skinning (`rig_skin_part`, `rig_set_weights`) |
| **Animation & Video QA** | Parametric presets (`idle`, `walk`, `run`, `jump`, `wave`, `attack`, `celebrate`), custom keyframes, 8–12 frame `anim_sheet`, automated `anim_diagnose` (floor clipping, detached parts, inverted bends), and pure-Rust H.264 `.mp4` / `.gif` + `turntable` export |
| **1:1 Reference Matching** | Reference grid, color picker, foreground palette extraction, silhouette ratio measurement, radial contour tracing, camera solving (`ground_ellipse`, `pairs`, `part_pairs`, `auto`), pixel-to-3D unprojection, IoU comparison |
| **Agent Integrations** | 14 compact `karv_*` MCP tools with progressive on-demand `karv_docs` discovery, persistent HTTP daemon (`karv serve`), CLI (`karv`), and embedded Python 3 sandbox (`karv_script` / `karv run`) |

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

### 2. Run the showcase script (no system Python required!)

```bash
karv run examples/explorer_bot.py --local
```

### 3. Run in Docker (Linux, ~40 MB image)

```bash
# Build the multi-stage image
docker build -t karv .

# Run CLI commands directly
docker run --rm karv --version
docker run --rm karv bench

# Run a Python script & write renders/GLB to your host folder
docker run --rm -v "$(pwd):/workspace" karv run /workspace/examples/explorer_bot.py --local

# Run as an MCP server over stdio
docker run --rm -i -v "$(pwd):/workspace" karv mcp

# Run as an HTTP daemon on port 4719
docker run --rm -p 4719:4719 -v "$(pwd):/workspace" karv serve --sandbox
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

A ready-to-use plugin bundle (including [`plugin/SKILL.md`](plugin/skills/karv/SKILL.md)) is provided in [`plugin/`](plugin/).

---

## MCP Tool Surface (14 Tools)

Karv keeps its MCP tool schema compact and loads full parameter documentation on demand via `karv_docs`:

| Tool | Purpose |
| :--- | :--- |
| `karv_docs` | On-demand docs by topic (`index`, `workflow`, `modeling`, `hardsurface`, `sculpt`, `materials`, `lighting`, `reference`, `rigging`, `animation`, `morphs`, `export`, `script`), keyword search, or command schema |
| `karv_script` | In-process sandboxed Python 3 (`import karv`), 10–500 batched calls in milliseconds with automatic atomic rollback |
| `karv_project` | New/open/save `.karv.json`, undo/redo, named snapshots, staging/approval/locks, script prelude |
| `karv_part` | Primitives, loft/lathe/extrude/tube/ribbon/spike, booleans, bevel, shell, inset, array, subdivide, materials & painting |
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
| `KARV_THREADS` | auto (capped) | Worker thread cap for CPU rendering and SDF operations |

---

## Testing

Run the self-contained end-to-end integration test suite (covers CLI, MCP, sandboxed Python, atomic rollback, hard-surface booleans, SDF clay, sculpting, PBR studio rendering, rigging + fingers, animation QA, H.264 MP4, and GLB/OBJ/STL exports):

```bash
python tests/integration_test.py --bin ./target/release/karv
```

---

## License

[MIT](LICENSE) © 2026 Italo Almeida
