use serde_json::{Value, json};

/// Compact startup instructions (< 1,300 chars — fits well inside Claude Code's 4,096-char Contract Zone).
pub const MCP_INSTRUCTIONS: &str = "karv real-time 3D sculpting, PBR, rigging, animation & asset-repair studio (low-poly to AAA models & dioramas).

Why work iteratively here: edits, sculpts & renders run in milliseconds with pre-digested visual feedback (orthographic sheets, rulers, silhouettes, contact strips, diagnostics) and zero tool friction. Don't try to blind-dump a complex model in one script — sculpt part-by-part, inspect visually, critique, and refine fast. 5-10x faster iteration loops yield dramatically better final art.

Coordinates: right-handed Y-up, meters, +Z faces camera, +X=viewer right, -X=viewer left, Y=0 ground, yaw>0 orbits toward +X.
Batch modeling runs fastest via karv_script (`import karv`; isolated Python 3, 512MB/120s, atomic rollback on error).
Relative paths in save/export/out resolve inside projects_dir under MCP.

Progressive docs (call on demand instead of guessing parameters):
- karv_docs(topic='index') -> list topics (workflow, modeling, hardsurface, sculpt, materials, textures, lighting, reference, rigging, animation, morphs, export, script)
- karv_docs(topic='<name>') -> focused guide + examples for that area
- karv_docs(query='<keyword>') or karv_docs(cmd='<command>') -> exact parameter schemas
- Inside Python scripts: karv.docs(topic=..., query=..., cmd=...) or karv.schema(cmd).";

/// Full guide text (returned by `karv guide` / `docs(topic="workflow")`).
pub const GUIDE_TEXT: &str = "karv real-time 3D sculpting, PBR, rigging, animation & asset-repair studio (CLI + HTTP daemon + MCP + sandboxed Python 3).
Supports any fidelity: stylized low-poly, high-res organic characters, hard-surface vehicles/weapons/architecture, full dioramas, and importing/fixing external .glb/.gltf/.obj/.stl assets.

Workflow advantage: every edit, sculpt, and multi-view inspect finishes in milliseconds with zero operational friction — work like a sculptor (block -> inspect -> critique -> refine per part) instead of blind one-shot code generation. Faster loops produce dramatically higher quality.

Coordinates: right-handed Y-up, meters, +Z faces camera, +X=viewer right, -X=viewer left, Y=0 ground, yaw>0 orbits toward +X.
new keeps loaded ref image (clear_ref=true to drop) and saved script prelude (clear_prelude=true to clear), while resetting scene parts, calibration, camera, and traces.

Reference-Guided Workflow:
1. new(name) -> ref_set(path) -> plan_set(stages=[...])
2. ref_measure() + ref_palette(count=16) + ref_grid(divisions=10)
3. ref_calibrate(height=2.0) -> ref_analyze(width=640, height=640)
4. ref_solve_camera(ground_ellipse | pairs | part_pairs | auto) + ref_unproject(x, y, plane_z|plane_y|plane_x|depth|part)
5. ref_ruler / ref_trace_seed -> ref_trace_set / ref_trace_edit -> ref_trace_to_3d(build=true)
6. Build & refine per part -> part_compare / ref_compare(align='camera'|'bbox') -> approve_part / lock_part
7. Materials & lighting -> set_material + paint_fill + paint_wear + uv_unwrap -> inspect(mode='studio', lighting=...)
8. Morphs, Rigging & Animation -> morph_save/set -> rig_template + rig_bind_part/rig_auto_bind/rig_skin_part -> anim_preset/anim_keyframe -> anim_sheet (visual 8-12 frame strip + diagnostics)
9. Export -> export(path='.glb'|'.obj'|'.stl')

Call docs(topic=...) for focused guides: workflow, modeling, hardsurface, sculpt, materials, textures, lighting, reference, rigging, animation, morphs, export, script.
Call docs(query='...') or schema(filter='cmd') for exact command parameters.";

const TOPIC_DOCS: &[(&str, &str)] = &[
    ("workflow", GUIDE_TEXT),
    ("modeling", "Organic & Procedural Mesh Modeling:
- Primitives: add_part(name, kind='icosphere'|'box'|'cylinder'|'cone'|'torus'|'strand'|'lathe'|'extrude'|'hollow_frame'|'gem'|'loft'|'card').
  box: size=full extents [w,h,d], half=half-extents. icosphere: radius, subdiv(0=20f, 1=80f, 2=320f, 3=1280f).
- Curved Foliage Cards: card(name, width=0.35, length=0.55, segs_u=4, segs_v=6, bend_deg=24, arch=0.08, cup=0.06, twist_deg=0, taper_base=1, taper_tip=1, pivot='base'|'center', axis='z'|'y'|'-y') creates double-sided smooth curved sheets with native [0..1]^2 UVs (ideal for alpha-cutout leaves, palm fronds, ferns, hanging moss, feathers).
- Loft, Tubes, 2D Sweeps & 3-Silhouette Hulls: loft(name, rings=..., sides=16), tube(name, points, radius), ribbon(name, points, width, thickness), spike(name, base, tip, r_base, r_tip, bend?), sweep(name, path, profile|profile_preset='diamond'|'blade'|'hair_v'|'ribbon'|'channel'|'bevel_rect'|'square'|'hex', width, height, samples, smooth, sag, closed_path, closed_profile, scale_start, scale_end, twist_deg, taper, cap), body(name, plan=[[s,w],...], top=[[s,y],...]|scalar, bottom=[[s,y],...]|scalar, power=2.0|powers?, axis='z'|'x'|'y', samples=24, sides=20) (builds watertight hulls for boats, cars, boots, helmets & creatures from 3 orthogonal silhouettes!), and mirror_part(part, to?, axis='x') all generate automatic curve-following parametric UVs!
- Curve & Catenary Instancing: array_curve(part, path, count|spacing, sag=0.0, closed_path=false, align_tangent=true, up_axis='y', roll_step_deg=0.0, scale_range, jitter_deg, tint_colors[], color_jitter, merge=true, prefix?) instances chains (roll_step_deg=90 + up_axis='x' + sag), beaded necklaces, cables, stitches, armor rivets, and fence posts uniformly along any 3D curve!
- Exact Anchor Alignment: align_part(part|parts[]|group, target='ground'|'origin'|part_name, my='bottom'|'top'|'left'|'right'|'front'|'back'|'center', to?, axes?, match_center=false, offset?, move_rig=false) snaps bounding-box faces flush onto target faces or Y=0 ground with zero manual bbox math!
- SDF Clay: clay_init -> clay_add(op='smooth_union'|'subtract'|..., shape='sphere'|'ellipsoid'|'capsule'|'rbox'|'tube'|'plane', blend, mirror_x) -> clay_build(res=32..160, flat=bool).
- Surface Placement & AAA Foliage Scattering: place_on(part, target, point|ray_from+ray_dir, align_normal=true, up_axis='y'|'-y'|'z', sink=0.0) snaps onto exact BVH normal; scatter_on(part, target, prefix?, count<=2000 when merge=true else <=500, merge=false, min_dist, scale_range, yaw_jitter_deg, pitch_range, roll_range, normal_min_y, normal_max_y, y_range, up_axis='y'|'-y'|'z', up_blend, tint_colors[], color_jitter) scatters dense foliage/debris into 1 merged draw call with per-instance color variation, top-anchored hanging vines ('-y'), and gravity-stabilized outward trunk growth ('z').
- Check seating: measure_gap(part, target) -> min_gap_m, penetrating_ratio, status ('flush'|'floating_gap'|'deep_clip').
- Shading: shade(part|'all', flat=false, normal_target='auto'|'ellipsoid'|'sphere', normal_blend=0.75) enables smooth vertex normals and optional egg/sphere normal transfer (great for anime faces & stylized foliage) across all renderers and .glb export."),

    ("hardsurface", "Hard-Surface & Architectural Modeling (Vehicles, Weapons, Buildings, Props):
- boolean(part, other, op='union'|'subtract'|'intersect', res=48..160, smooth_k=0.0, decimate_tris?, keep_dense=false, keep_other=false): solid 3D CSG preserving colors with auto planar-safe simplification.
- bevel(part, width=0.015, segments=1..4, angle_deg=32, clamp_overlap=true): smooth quadratic fillets on sharp edges for photorealistic catchlights.
- shell(part, thickness=0.02, offset=-1..+1): solidifies thin panels/fenders/clothing/glass with stitched boundary rims.
- cut_mesh(part, to?, x_min/x_max/y_min/y_max/z_min/z_max?, plane[nx,ny,nz,d]? | plane_point+plane_normal?, sphere_center+sphere_radius+sphere_inside=false?, cyl_center+cyl_radius+cyl_axis+cyl_inside=true?, invert=false, offset=0.0, thickness=0.0, hem_radius=0.0, hem_sides=8, hem_color?, hem_part?, hem_merge=true): exact sequential Sutherland-Hodgman mesh tailoring + automatic Taubin-smoothed tubular hem piping (zero-clipping clothes, armor plates, cutouts, chest lids).
- inset_extrude(part, faces[]? | dir+angle_deg+center+radius, inset=0.15, extrude=0.04, individual=false): recessed windows, doors, grilles, vents, armor seams.
- subdivide(part, levels=1..4, smooth=true, crease_angle_deg=35): Loop subdivision preserving sharp creases, face_colors, and skin weights.
- array(part, to?, count=1..256, offset?, rotate_deg?, radial_axis?, radial_center?, radial_angle_deg=360): bolts, wheel spokes, stairs, windows, colonnades.
- extrude(name, polygon=[[x,y],...], depth, bevel) + hollow_frame(name, width, height, thickness, depth, sides)."),

    ("sculpt", "Sculpting, Painting, Deformers & Micro-Detail:
- sculpt(part, brush='grab'|'inflate'|'deflate'|'smooth'|'flatten'|'pinch'|'crease'|'stroke'|'noise'|'paint'|'paint_fill'|'paint_faces'|'bend'|'twist'|'taper'|'squash'|'shear', pos, radius, delta/amount/strength, sym='x'|'y'|'z', falloff).
- paint / paint_fill / paint_faces(part|parts[]|'all', color, color2?, mix_mode='random'|'noise'|'height'|'radial'|'normal'|'checker', jitter, faces[]?, pos+radius?, box_min/max?, normal_dir?).
- displace_detail(part, detail_type='rock'|'concrete'|'skin_pores'|'fabric_weave'|'leather_grain'|'wood_grain'|'brushed_metal'|'carbon_fiber'|'asphalt'|'brick'|'water_ripples'|'scales', scale, strength, seed): geometric 3D micro-displacement.
- Lattice FFD: lattice_init(part, nx, ny, nz) -> inspect(lattice=true) -> lattice_move(part, id, delta, sym_x) -> lattice_bake.
- Surface Handles: handles_init(part, count) -> inspect(handles=true) -> handle_move(part, id, along_normal|delta, radius).
- Conform/Wrap: conform(part, target, mode='decal'|'project'|'closest', surface_offset) / wrap_band(name, target, y, height, thickness).
- Direct vertex edit: move_verts(part, ids[], delta, sym_x)."),

    ("materials", "AAA PBR Materials, Pre-Integrated Solid SSS, GGX Anisotropy & Weathering:
- set_material(part|parts[]|group|'all', preset=..., metallic, roughness, roughness_var, clearcoat, clearcoat_roughness, subsurface, subsurface_color, anisotropy(-0.95..0.95), anisotropy_rotation(0..360), sheen, opacity, ior, emissive, emissive_strength, bump_type, bump_scale, bump_strength, double_sided, clear_textures=false).
  Presets preserve imported PBR textures unless clear_textures=true.
  Presets: matte, metal, steel, chrome, gold, brass, brushed_metal, car_paint, metallic_paint, carbon_fiber, fabric, silk, satin, fur, leather, skin, realistic_skin, wax, marble, jade, hair, plastic, porcelain, rubber, tire, wood, stone, concrete, asphalt, wet_asphalt, brick, foliage, glass, water, gem, eye, emissive.
  * Pre-Integrated Solid SSS (skin, realistic_skin, wax, marble, jade, or custom subsurface_color): physically softened warm shadow terminators in shaded/studio/pathtrace while thin-walled foliage preserves backlit transmission!
  * GGX Anisotropy (hair, silk/satin, brushed_metal, or anisotropy=-0.95..0.95 + anisotropy_rotation): Heitz VNDF anisotropic stretched highlights across curved hair strands, brushed steel & satin cloth (exports KHR_materials_anisotropy to .glb!).
  bump_type (real-time 3D raytraced micro-normals + auto-baked into .glb normal/roughness PNG textures!): none, skin_pores, fabric_weave, leather_grain, wood_grain, brushed_metal, concrete, rock, carbon_fiber, asphalt, brick, water_ripples, scales.
- paint_fill(part|parts[]|'all', color, color2, mix_mode='random'|'noise'|'height'|'radial'|'normal'|'checker', jitter=0.015..0.035, faces[]?, box_min/max?, normal_dir?).
- paint_wear(part|'all', cavity_color, cavity_strength, edge_color, edge_strength): automatic curvature-based edge-wear + crevice grime/AO.
- uv_unwrap(part|'all', mode='atlas'|'world_box'|'slope'|'roof'|'box'|'planar'|'planar_x'|'planar_y'|'planar_z'|'cylindrical'|'spherical', tile_size=1.0, uv_scale=[1,1], uv_offset=[0,0], uv_rotate_deg=0, flip_u=false, flip_v=false): seam-split zero-smear TEXCOORD_0. Use mode='atlas' for non-overlapping 6-face unique baking (tex_bake_mesh), mode='world_box' for constant brick/stone density across walls, and mode='slope'/'roof' so roof shingles flow strictly downhill! Check alignment with inspect(mode='uv').
- uv_transform(part, uv_scale?, uv_offset?, uv_rotate_deg?, flip_u?, flip_v?): nudge/scale/rotate existing UVs in place."),

    ("textures", "Procedural 2D PBR Texture Studio & Image Canvas (Pure-Rust tiny-skia, 6 synchronized channels):
Every drawing call writes Albedo + Height (32-bit float!) + Roughness + Metallic + Emissive + AO simultaneously with automatic 3x3 seamless wrapping when tile=True! Zero browser needed (~20-50ms).

Workflow:
1. Create canvas: karv.tex_new('roof', 512, tile=True, bg='#111720', bg_height=0.06, rough=0.86)
2. Paint base & details:
   - Vector shapes (all accept color/grad, alpha, blend, stroke, dash, shadow=[dx,dy,blur,col,alpha], blur, height/height_grad, rough/rough_grad, metallic, emissive, ao, clip_next=True):
     tex_fill, tex_poly(pts, bevel=6.0, bevel_steps=9, bevel_edge_h=0.22, bevel_highlight='#e8d8b8', tilt=[0.1,0.1]),
     tex_path(d='M..L..Q..C..Z'), tex_rect/tex_round_rect, tex_circle, tex_ellipse, tex_arc, tex_line(pts, smooth=True, dash=[6,4]), tex_text(text, x, y, size, align).
   - Painterly PBR primitives:
     tex_brush(x, y, len, width, angle_deg, ...) -> organic gouache brushstroke
     tex_blade(x, y, len, width, angle_deg, bend, colors=[c0,c1,c2], height_range=[0.3,0.8], rough=0.7) -> curved grass/fur blade w/ 3D ridge
     tex_crack(pts, width=[3.0, 0.4], color='#1a120a', depth=0.55, rough=0.94) -> razor-tip tapered V-groove fracture across Albedo+Height+Rough
     tex_scatter(kind='blade'|'brush'|'moss_tuft'|'pebble'|'leaf'|'clover'|'circle', grid=26|count=400|centers=[[x,y,rx,ry]], wind_freq=4, wind_amp=100, colors=[...], len=[16,30], width=[4,8], height=[0.4,0.85], rough=[0.6,0.95], seed=1) -> fast Rust-side dense scattering!
   - Procedural periodic noise & pixel formula shader (runs in ~10ms in Rust — never write 512x512 pixel loops in Python!):
     tex_noise(kind='fbm'|'ridged'|'voronoi_dist'|'voronoi_edge'|'voronoi_cell'|'wood'|'weave'|'waves'|'checker'|'bricks', channel='albedo'|'height'|'rough'|'metallic'|'ao'|'emissive'|'alpha', freq, octaves, warp_amp, ramp=[...], blend, preserve_alpha=auto)
     tex_expr(channel='albedo'|'height'|'rough'|..., expr='mix(#244c12, #729e1c, clamp(fbm(u,v,4,4,1)*1.15, 0, 1))', preserve_alpha=auto) -> auto-preserves cutout alpha on transparent canvases unless rgba()/#rrggbbaa is used! Vars: u,v,x,y,w,h,r,g,b,a,height,rough,metallic,ao,curv,grad_y; fns: fbm, ridged, voronoi_edge/dist/cell, sd_circle/box/round_box/segment, mix/lerp, smoothstep, clamp, rgb, rgba, hsl, #hex!
     tex_fbm(u, v, freq, octaves, seed) / tex_voronoi(u, v, freq, seed) -> scalar helpers for Python loops.
   - 3D Mesh Baking & Direct 2D-to-UV Decal Projection (Substance-style smart materials & decals!):
     karv.uv_unwrap('chestplate', mode='atlas') -> clean non-overlapping 6-face UV atlas!
     karv.tex_bake_mesh('armor', part='chestplate', ao_rays=24, padding=8) -> bakes raytraced 3D Ambient Occlusion (into ao), welded 3D Curvature (curv: 0.5 flat, >0.5 convex edge, <0.5 concave crevice), and vertical height gradient (grad_y: 0..1) into UV space! Immediately powers tex_expr ('curv', 'grad_y', 'ao') and upgrades tex_filter('edge_wear' / 'cavity_tint')!
     karv.tex_project('armor', decal='guild_crest', part='chestplate', view='front'|dir=[0,0,-1], origin?, width?, height?, max_angle_deg=75, opacity=1.0, padding=4) -> stamps any 2D decal canvas (eyes, makeup, scars, tattoos, runes, emblems) directly onto 3D mesh UVs with smooth grazing fade & gutter padding (auto-projects painted height/rough/metallic/emissive too)!
   - Clipping, layers & filters:
     tex_clip / tex_unclip, tex_transform / tex_pop_transform / tex_reset_transform, tex_layer_begin / tex_layer_end(opacity, blend, blur),
     tex_filter(filter='blur'|'sharpen'|'invert'|'levels'|'hsv'|'grain'|'edge_wear'|'cavity_tint', channel, radius, strength, color).
3. Bake & visually inspect in 1 sheet:
   karv.tex_bake('roof', normal_strength=2.9, normal_format='opengl'|'directx', smooth_height=1, ao_strength=0.55, ao_to_albedo=0.15, alpha_bleed=8) -> auto-pads cutout alpha edges (RGB + height) to eliminate bilinear/mipmap halos and cliff normals!
   karv.tex_inspect('roof', view='sheet'|'lit'|'albedo'|'normal'|'height'|'rough', tile_2x2=True, light='sun'|'torch'|'moon'|'magic', out='roof_sheet.png') -> 4-panel sheet + seam_error!
4. Export standalone PNGs OR apply directly to 3D parts (renders normal maps live in shaded, toon, studio, pathtrace & embeds into .glb!):
   karv.tex_export('roof', dir='out_tex', prefix='roof', maps=['albedo','normal','roughness','height','ao','orm'], size=1024, normal_format='directx')
   karv.tex_apply('roof', part='house_roof', normal_scale=1.2, uv_mode='slope', tile_size=1.4)
   karv.inspect(mode='uv', view='hero') -> verify roof shingle direction & brick scale!
   karv.tex_load('custom', path='my_tex.png', channel='albedo'|'normal'|'rough'|'height'|'orm') -> import external PNG maps!
   karv.tex_uv_guide('head', size=512, out='head_uv.png') -> wireframe guide for UV-exact painting!"),

    ("lighting", "Inspection, Studio Raytracer, Monte Carlo Path Tracer & Physical Lighting:
- inspect(mode='shaded'|'toon'|'studio'|'pathtrace'|'clay'|'flat'|'wire'|'normal'|'depth'|'zones'|'diff', sheet=bool, view='hero'|'front'|'back'|'left'|'right'|'top'|'angle'|'ref', yaw?, pitch?, fov_deg?, target?, dist?, region=[x0,y0,x1,y1]?, transparent_bg=false, outline_px=0, outline_color='#101218', samples=32, bounces=5, denoise=true, exposure?, aperture?, focus_dist?, zoom_part?, zoom_box?, only_part?, parts[]?, exclude_groups[]?, skeleton=bool, width, height, out?).
  TIP: Pass region=[x0,y0,x1,y1] (normalized 0..1 or pixels) to render only a small sub-frame crop at full camera density (5-15x faster surgical 64SPP pathtrace checks!).
  TIP: Pass transparent_bg=True (plus optional outline_px=2, outline_color='#141820') to render clean straight-alpha transparent PNGs for game inventory icons, UI cards, and sprites (works in pathtrace, studio, shaded, toon).
- Cel/Anime Toon Renderer (mode='toon'): crisp 2-tone cel shading with chromatic colored shadows (rosy skin, cool lavender white cloth, deep indigo darks), anime shine band, Fresnel rim, and constant-pixel tinted ink outline — works in inspect, anim_sheet, and anim_video!
- Monte Carlo Path Tracer (mode='pathtrace'): full multi-bounce GI, GGX VNDF, NEE + Veach MIS, physical glass/water Snell refraction + Beer-Lambert absorption, thin-lens DoF, SVGF wavelet + temporal denoiser, AgX-neutral tone map.
- Custom physical lighting for pathtrace: light_add(name, kind='area'|'disk'|'point'|'sun', pos, target?, color?, intensity, size, height?, visible?), light_list(), light_delete(name), light_clear(), set_environment(env_top?, env_bot?, env_strength?, floor_enabled?, floor_y?, floor_color?, floor_roughness?, floor_metallic?, exposure?, aperture?, focus_dist?).
- Studio PBR raytracer (mode='studio', single views & sheet=true 6-panel turnarounds): fast cross-part AO, soft shadows, GGX + clearcoat, 1-bounce reflections, footprint-filtered 3D procedural bump, ACES tone mapping.
- lighting presets: 'studio' (default Cycles softbox), 'daylight'/'miami' (coastal sun + azure sky), 'sunset' (golden hour), 'night_neon' (dark cyan+magenta neon rim + glowing emissives), 'dramatic' (high-contrast dark hero showcase).
- Resolution: up to 2048x2048 inline, or up to 4096x4096 when saving to disk via out. Aspect-preserving clamps emit warnings."),

    ("reference", "Reference Image Measurement, Camera Solving & Comparison:
- ref_set(path) -> ref_measure() + ref_palette(count=16) + ref_grid(divisions=10) + ref_pick(x, y).
- ref_calibrate(height=2.0) -> ref_analyze() [4-panel: grid|edges|normals|depth] -> ref_ruler(p0, p1 | spans, bg='photo'|'quad').
- ref_solve_camera(pairs[[u,v,x,y,z]] | part_pairs[[u,v,part]] | ground_ellipse[cx,cy,rx,ry] | auto silhouette fit) saves scene.ref_camera.
- ref_unproject(x, y, plane_z|plane_y|plane_x|depth|part) converts reference pixels to 3D world coords.
- Vector traces: ref_trace_seed -> ref_trace_set / ref_trace_edit(move, delete, insert, verified=true) -> ref_trace_view -> ref_trace_to_3d(kind='loft_sym'|'extrude'|'strand', build=true).
- Compare: part_compare(only_part|parts[], ref_crop?) and ref_compare(align='camera'|'bbox', overlay='anaglyph'|'blend', ref_marks[x1,y1,x2,y2]?, render_marks[x1,y1,x2,y2]?, mask?, shadow_reject=true) -> Cyan=Ref / Red=3D internal-line overlay + internal_edge_agree + silhouette IoU + regional IoU + color_score."),

    ("rigging", "Two-Tier Game-Ready Skeletal Rigging:
- rig_template(preset='humanoid'|'chibi'|'biped'|'quadruped'|'humanoid_fingers'|'chibi_fingers', auto_fit=true, fingers=false, floor_y?) creates skeleton fitted to the character's primary body cluster (auto-excludes ground slabs & floating side props, works at any character scale, measures real arm/leg stance; fingers=true adds 20 articulated finger bones on L/R hands).
- TIP: Always give parts descriptive names or groups (head, torso, boots, goggles, island) for 100% deterministic auto-binding and pedestal separation. Rig uses anatomical standard left/right (+X = _L character left, -X = _R character right; matches Blender/Mixamo/Unity).
- Custom bones & attachment sockets: rig_add_bone(name, parent?, head[x,y,z], tail[x,y,z]), rig_remove_bone(name), rig_add_socket(name, bone, pos?|offset?, rot_deg?) (exports named glTF attachment node under bone for swords/shields/hats/torches & draws XYZ triad in inspect(skeleton=true)!), rig_remove_socket(name), rig_list().
- Tier 1 (Rigid per-part binding — ideal for hair, goggles, eyes, boots, props, armor):
  rig_bind_part(part|parts[]|group, bone) OR rig_auto_bind(mode='rigid'|'auto', only_unbound=false, floating_parts[]?).
- Tier 2 (Smooth skinning focused at joints — shoulder/elbow/hip/knee/neck/waist for continuous meshes):
  rig_skin_part(part, mode='joints'|'smooth', joint_radius=0.18, bones[]?) + surgical rig_set_weights(part, bone, verts[]|center+radius, weight).
- Modular Equipment / Clothing Weight Transfer (armor, tunics, capes sharing a base body rig):
  rig_transfer_weights(part|parts[]|group, source='body'|sources[]|source_group?, k=6, smooth_iters=2, max_dist?) transfers smooth skin weights from a rigged body mesh onto modular gear with normal-aware proximity and seam-safe smoothing.
- Verify visually: inspect(skeleton=true) draws posed bones & joints on top of mesh (works in shaded & studio).
- Posing: pose_set(bone, rot_deg, pos?, scale? | poses:{...}), pose_reset()."),

    ("animation", "Animation Cycles, Visual Contact Sheets & Automated 3D QA:
- Ready parametric cycles: anim_preset(preset='idle'|'walk'|'run'|'jump'|'wave'|'attack'|'celebrate', name?, duration?, stride=1.0, arm_swing=1.0, bounce=1.0, lean=0.0, fps=24).
- Custom clips & 2-Bone IK: anim_create(name, duration, fps=24, looping=true) -> anim_keyframe(clip, time, bone, rot_deg, pos?, scale? | keyframes:[...]) AND anim_ik(clip?, target=bone|socket, keys=[[t,x,y,z],...], pole?, keep_end_orient=false, end_rot_deg?, ease='smooth'|'linear', samples?, weight=1.0, apply_pose=false) (analytic 2-bone IK solver pinning feet to the ground or hands to weapons/props with zero sliding!). Manage via anim_list() / anim_delete(clip).
- Visual Contact Sheet (never animate blind!): anim_sheet(clip, frames=8..12, view='hero'|'right', yaw?, pitch?, mode='shaded'|'toon'|'studio'|'pathtrace', skeleton=bool, floor_y?, width=260, height=260, out?) renders all frames in ONE PNG with timestamps, red error badges, and full diagnostics.
- Fast Video Export (100% self-contained compressed H.264 Constrained Baseline MP4 with BT.601 VUI or GIF89a, zero external ffmpeg): anim_video(clip?, turntable=bool, frames=24..600, fps=24..60, speed=1.0, qp=22, mode='shaded'|'toon'|'studio'|'pathtrace', samples=24, bounces=5, denoise=true, temporal=true, lighting='studio', yaw?, pitch?, fov?, target?, dist?, exposure?, aperture?, focus_dist?, skeleton=bool, width=480..1920, height=480..1920, out='walk.mp4'|'walk.gif') plays clips at real-time speed (looping clips repeat automatically!) and returns path + MCP resource_link.
- Automated QA (anim_diagnose / anim_sheet): checks FLOOR_PENETRATION (exact frame, part & cm depth), FLOATING_CYCLE, LOOP_SEAM_POP, EXTREME_JOINT_ANGLE, KNEE_HYPEREXTENSION, MESH_SELF_CLIP."),

    ("morphs", "Morph Targets / Blendshapes (Facial Expressions, Damage, Muscle Flex):
- Workflow A (snapshot): snapshot('rest') -> sculpt/move_verts expression on part -> morph_save(part, name='smile', base_snapshot='rest', restore_base=true).
- Workflow B (target part): morph_save(part, name='smile', target_part='head_smile').
- Activate: morph_set(part, name='smile', weight=0.8) or morph_set(part, weights={'smile':0.8, 'blink':0.5}).
- Inspect: morph_list(part). Active weights render automatically in shaded/studio AND export to glTF 2.0 primitives[0].targets + weights."),

    ("export", "External Import & Game-Engine Export (.glb / .gltf / .obj / .stl):
- Import external 3D models to inspect, repair, sculpt, retexture, rig & animate:
  * import_mesh(path='model.glb'|'model.gltf'|'model.obj'|'model.stl', replace=false, name?, group?, normalize_height?, scale=1.0, ground=false, center=false, rotate_deg?, merge_primitives=false, import_rig=true, import_animations=true, import_textures=true, bake_vertex_colors=false, split_islands=false).
  * Preserves embedded glTF/GLB PBR textures (albedo, metallicRoughness, normal, emissive, alpha MASK/BLEND), UVs, morph targets, skins/bones & animations across render and re-export!
  * External cleanup toolkit: mesh_diagnose(part?) -> islands/holes/non-manifold/winding/signed_volume report; mesh_repair(part?, weld=true, remove_degenerate=true, fix_normals=true, fill_holes=false, max_hole_edges=64, ground=false, recenter=false); split_islands(part, min_tris=1, prefix?, group?, delete_source=true) -> separates multi-island imports into editable parts; bake_textures(part?, clear_all_maps=false) -> bakes albedo_tex to vertex colors for free repainting/remeshing.
- export(path='model.glb'|'model.obj'|'model.stl', format?, bake_pose=false).
- Active poses: by default `.glb` exports rest-pose geometry with the skeletal rig and animations (warning if a pose is active). Pass `bake_pose=true` to freeze the current active pose into static `.glb` geometry (rig stripped to prevent double-transform).
- glTF 2.0 (.glb) exports:
  * Deduplicated PBR materials (baseColorFactor, metallic, roughness, alphaMode OPAQUE/MASK/BLEND, emissiveFactor) + preserved embedded textures OR baked 256x256 procedural normal/metallicRoughness maps + Khronos extensions (KHR_materials_clearcoat, KHR_materials_sheen, KHR_materials_ior, KHR_materials_anisotropy, KHR_materials_emissive_strength).
  * Morph targets (primitives[0].targets + weights + targetNames), TEXCOORD_0, full skeletal rig & animations[]."),

    ("script", "In-Process Python 3 Scripting (`karv_script` / `karv run file.py` / `karv eval`):
- `import karv` exposes every command as `karv.<cmd>(...)` plus `karv.exec({...})`, `karv.docs(...)`, `karv.schema(cmd)`.
- Use set_prelude(code) / get_prelude() to persist reusable Python helper functions across calls (skip with no_prelude=true).
- Isolated sandbox (no OS/file/net access; reflection builtins like dir()/vars() are omitted — use karv.schema()/karv.docs() for introspection). Limits: 512 MB RAM, 256 recursion depth, 250k `karv.*` engine calls, 120s turn. Atomic scene rollback on any error."),
];

/// Progressive-disclosure documentation lookup & search (returns compact targeted results).
pub fn query_docs(topic: Option<&str>, query: Option<&str>, cmd: Option<&str>) -> Value {
    let schemas = schema_json();
    let smap = schemas.as_object().unwrap();

    if let Some(c) = cmd.filter(|s| !s.is_empty()) {
        let key = c.trim();
        if let Some(v) = smap.get(key) {
            return json!({ "ok": true, "cmd": "docs", "command": key, "schema": v });
        }
        // Fallback substring match on command name & topics (consistent shape with docs --query)
        let q = key.to_ascii_lowercase();
        let mut hits = serde_json::Map::new();
        for (k, v) in smap {
            if k.to_ascii_lowercase().contains(&q) {
                hits.insert(k.clone(), v.clone());
            }
        }
        let topic_hits: Vec<String> = TOPIC_DOCS.iter()
            .filter(|&&(tn, _)| tn.to_ascii_lowercase().contains(&q))
            .map(|&(tn, _)| tn.to_string())
            .collect();
        if hits.is_empty() && topic_hits.is_empty() {
            return json!({
                "ok": false,
                "cmd": "docs",
                "error": format!("unknown command '{key}'"),
                "query": key,
                "matching_topics": topic_hits,
                "matching_commands": hits
            });
        }
        return json!({
            "ok": true,
            "cmd": "docs",
            "query": key,
            "matching_topics": topic_hits,
            "matching_commands": hits
        });
    }

    if let Some(q_raw) = query.filter(|s| !s.is_empty()) {
        let q = q_raw.trim().to_ascii_lowercase();
        let terms: Vec<&str> = q.split_whitespace().collect();
        let mut cmd_hits = serde_json::Map::new();
        for (k, v) in smap {
            let hay = format!("{} {}", k, v.as_str().unwrap_or("")).to_ascii_lowercase();
            if terms.iter().all(|t| hay.contains(t)) {
                cmd_hits.insert(k.clone(), v.clone());
            }
        }
        let mut topic_hits: Vec<String> = Vec::new();
        for &(tn, body) in TOPIC_DOCS {
            let hay = format!("{tn} {body}").to_ascii_lowercase();
            if terms.iter().all(|t| hay.contains(t)) {
                topic_hits.push(tn.to_string());
            }
        }
        return json!({
            "ok": true,
            "cmd": "docs",
            "query": q_raw,
            "matching_topics": topic_hits,
            "matching_commands": cmd_hits,
            "hint": "Call docs(topic='<name>') for full topic guide."
        });
    }

    let t = topic.unwrap_or("index").trim().to_ascii_lowercase();
    if t.is_empty() || t == "index" || t == "list" || t == "topics" {
        let topics: Vec<&str> = TOPIC_DOCS.iter().map(|&(k, _)| k).collect();
        return json!({
            "ok": true,
            "cmd": "docs",
            "topics": topics,
            "command_count": smap.len(),
            "usage": "Call docs(topic='<topic>') for focused guide, docs(query='<keyword>') to search, or docs(cmd='<name>') for exact parameters."
        });
    }
    for &(tn, body) in TOPIC_DOCS {
        if tn == t {
            return json!({ "ok": true, "cmd": "docs", "topic": tn, "doc": body });
        }
    }
    // Check if user passed a command name into `topic`
    if let Some(v) = smap.get(&t) {
        return json!({ "ok": true, "cmd": "docs", "command": t, "schema": v });
    }
    let topics: Vec<&str> = TOPIC_DOCS.iter().map(|&(k, _)| k).collect();
    json!({ "ok": false, "error": format!("unknown topic '{t}'"), "available_topics": topics })
}

pub fn schema_json() -> Value {
    let entries: &[(&str, &str)] = &[
        ("docs", "topic?('index'|'workflow'|'modeling'|'hardsurface'|'sculpt'|'materials'|'lighting'|'reference'|'rigging'|'animation'|'morphs'|'export'|'script'), query?, cmd? -> progressive-disclosure docs & search"),
        ("guide", "no args -> workflow, coordinates, overview"),
        ("schema", "filter? (aliases: cmd, command, name) -> parameter schema map or single entry"),
        ("set_prelude", "code, append(false) -> save persistent Python helper prelude prepended to subsequent script runs"),
        ("get_prelude", "no args -> returns current saved Python prelude"),
        ("new", "name (positional or --name), clear_ref(false), clear_prelude(false)"),
        ("open", "path (.karv.json) -> loads scene"),
        ("save", "path? -> writes .karv.json (relative paths resolve inside projects_dir under MCP)"),
        ("list_projects", "no args -> projects[] in projects_dir"),
        ("stats", "no args -> scene stats, bbox, part counts, undo_depth, redo_depth, snapshots[]"),
        ("undo", "steps(1) -> restores previous undo snapshot"),
        ("redo", "steps(1) -> reapplies undone state"),
        ("snapshot", "name -> saves named in-memory checkpoint"),
        ("restore", "name -> restores named checkpoint"),
        ("snapshots", "no args -> saved checkpoint names[]"),
        ("list_parts", "no args -> {ok, count, parts: [{name, group, verts, tris, approved, min, max}]}"),
        ("delete", "part (rejected if locked)"),
        ("rename", "part, to, overwrite(false) (rejected if locked)"),
        ("visible", "part, visible(bool)"),
        ("shade", "part ('all'|'*'|name), flat(bool) | smooth(bool) | mode('flat'|'smooth'), normal_target('auto'|'none'|'ellipsoid'|'sphere'), normal_blend(0..1)"),
        ("lock_part", "part, lock(true|false) -> locks/unlocks part"),
        ("group_visible", "group, visible(bool), solo(bool)"),
        ("solo_group", "group"),
        ("bake_ao", "part('all'|name), strength(0.03), radius?"),
        ("approve_part", "part, iou?, advance(true), lock(false)"),
        ("stage_status", "no args -> current_stage, stages[], approved_parts{}"),
        ("plan_set", "stages[]"),
        ("measure_gap", "part, target -> BVH-accelerated min_gap_m, p10_gap_m, max_gap_m, penetrating_ratio, status (alias: contact)"),
        ("contact", "part, target -> alias for measure_gap: BVH-accelerated min_gap_m, p10_gap_m, max_gap_m, penetrating_ratio, status"),
        ("clay_init", "part"),
        ("clay_add", "part, id, shape(sphere|ellipsoid|capsule|rbox|cylinder|torus|tube|plane), op(smooth_union|union|smooth_subtract|subtract|smooth_intersect|intersect|keep_above|keep_below), center/pos/point, radii, half(half-extents), size(full-extents), radius, major, minor/thickness, bevel, rot/rotate_deg, a, b, r_a, r_b, normal, points[[x,y,z,r]], blend, mirror_x, color, noise_amp, noise_freq, build?, res?"),
        ("clay_remove", "part, id"),
        ("clay_build", "part, res(12..192), project_iters(2), smooth_iters(0), decimate_tris?, flat(true)"),
        ("add_part", "name, kind(icosphere|box|cylinder|cone|torus|strand|lathe|extrude|hollow_frame|gem|loft|card), pos, rot, scale, size, half, radius, major/radius & minor/thickness (torus), r_bot, r_top, height, width, length, depth, bevel, thickness, sides, segs, segs_u, segs_v, subdiv, bend_deg, arch, cup, taper_base, taper_tip, pivot, axis, rings, points, profile, polygon, cap_bottom, cap_top, samples, closed, flat_front, twist_deg, up_hint, group, flat, color, mirror_x"),
        ("card", "name, width(0.35), length(0.55), segs_u(4), segs_v(6), bend_deg(24), arch(0.08), cup(0.06), twist_deg(0), taper_base(1.0), taper_tip(1.0), pivot('base'|'center'), axis('z'|'y'|'-y'), pos, rot, scale, color, group, flat(false), mirror_x(false) -> double-sided curved foliage/decal card with exact [0..1]^2 parametric UVs"),
        ("loft", "name, rings[[y,rx,rz,cx?,cz?,flat_front?,twist_deg?,sq?]] OR rings[[[x,y,z],...]], sides(16), cap_bottom(true), cap_top(true), color, group, flat(true)"),
        ("extrude", "name, polygon|points[[x,y],...], depth(0.06), bevel(0.01), pos, rot, color, group, flat(true)"),
        ("lathe", "name, profile[[r,y],...], sides(16), cap_bottom(true), cap_top(true), pos, rot, color, group, flat(true)"),
        ("hollow_frame", "name, width, height, thickness, depth, sides(4|8), pos, rot, color, group, flat(true)"),
        ("gem", "name, radius, height, sides(8), rings(2), pos, rot, color, group, flat(true)"),
        ("tube", "name, points[[x,y,z]|[x,y,z,r]|[x,y,z,rx,ry,twist?]], radius(0.025), rx?, ry?, sides(8), samples?, profile('circle'), closed(false), cap_start, cap_end, up_hint?, color, group, flat(true), mirror_x(false)"),
        ("ribbon", "name, points[[x,y,z]|[x,y,z,w,t,twist?]], width(0.05), thickness(0.012), samples?, twist_deg(0), closed(false), up_hint?, color, group, flat(true), mirror_x(false)"),
        ("spike", "name, base[x,y,z], tip[x,y,z], r_base(0.045), r_mid?, r_tip(0.002), width?, thickness?, mid[x,y,z]?, bend[dx,dy,dz]?, samples(6), sides(5), profile('blade'), twist_deg(0), up_hint?, color, group, flat(true), mirror_x(false)"),
        ("sweep", "name, path[[x,y,z]|[x,y,z,scale]], profile[[x,y],...]? | profile_preset('diamond'|'blade'|'hair_v'|'ribbon'|'channel'|'bevel_rect'|'square'|'hex'), width(0.06), height(0.025), samples?, smooth(true), sag(0.0), closed_path(false), closed_profile?, scale_start(1.0), scale_end(1.0), twist_deg(0.0), taper(0.0), cap?, color, flat(false), group, mirror_x(false), overwrite(true) -> sweeps any 2D profile along a 3D curve with Bishop frames & continuous UVs"),
        ("body", "name, plan[[s,full_width],...], top[[s,y],...]|scalar, bottom[[s,y],...]|scalar(0.0), power(2.0)|powers[[s,p],...], axis('z'|'x'|'y'), samples(24), sides(20), smooth(true), cap(true), color, flat(false), group, mirror_x(false), overwrite(true) -> builds smooth superellipse solid from 3 orthogonal silhouettes (boats, boots, cars, helmets, creatures)"),
        ("align_part", "part|parts[]|group, target('ground'|'origin'|part_name), my('bottom'|'top'|'left'|'right'|'front'|'back'|'center'|'-y+z'), to?(auto opposite face), axes?('y'|'xz'|'xyz'), match_center(false), offset[dx,dy,dz]|scalar(0.0), move_rig(false) -> snaps part(s) flush to target face or ground"),
        ("mirror_part", "part, to?(auto _L<->_R or _mirror), axis('x'|'y'|'z'), color?, group?, overwrite(true)"),
        ("set_material", "part|parts[]|group|'all', preset?(matte|metal|steel|chrome|gold|brass|brushed_metal|car_paint|metallic_paint|carbon_fiber|fabric|silk|satin|fur|leather|skin|realistic_skin|wax|marble|jade|hair|plastic|porcelain|rubber|tire|wood|stone|concrete|asphalt|wet_asphalt|brick|foliage|glass|water|gem|eye|emissive), color?, use_preset_color?(false), clear_textures?(false), metallic?, roughness?, roughness_var?, clearcoat?, clearcoat_roughness?, subsurface?, subsurface_color?, anisotropy?(-0.95..0.95), anisotropy_rotation?(0..360), sheen?, opacity?, ior?, emissive?, emissive_strength?, bump_type?(none|skin_pores|fabric_weave|leather_grain|wood_grain|brushed_metal|concrete|rock|carbon_fiber|asphalt|brick|water_ripples|scales), bump_scale?, bump_strength?, double_sided? (presets preserve imported PBR textures unless clear_textures=true; pass use_preset_color=true or color to tint albedo)"),
        ("boolean", "part (or a), other (or b), op('union'|'subtract'|'intersect'), to? (keeps source part when to != part), res(48), smooth_k(0.0), decimate_tris?, keep_dense(false), keep_other(false), flat?, color?, group?"),
        ("bevel", "part, width(0.015), segments(2; 1..4), angle_deg(32.0), clamp_overlap(true)"),
        ("shell", "part, thickness(0.02), offset(0.0; -1 inward..+1 outward) -> solidifies thin panels with stitched rim"),
        ("inset_extrude", "part, faces[]? | (dir[x,y,z]?, angle_deg(35), center?, radius?), inset(0.15), extrude(0.04), individual(false)"),
        ("array", "part, to?, count(4; 1..256), offset[dx,dy,dz]?, rotate_deg[rx,ry,rz]?, radial_axis('x'|'y'|'z')?, radial_center[x,y,z]?, radial_angle_deg(360)"),
        ("array_curve", "part, path[[x,y,z]|[x,y,z,scale]], count(12)|spacing?, smooth(true), sag(0.0), closed_path(false), align_tangent(true), up_axis('y'|'-y'|'x'|'-x'|'z'|'-z'), roll_step_deg(0.0; 90 + up_axis='x' for interlocking torus chains!), scale_range[1,1], jitter_deg(0.0), tint_colors[]?, color_jitter(0.0), merge(true; <=2000 else <=500), prefix?(auto '{part}_curve'), group?, seed(1) -> instances parts uniformly along 3D curves & hanging catenaries"),
        ("uv_unwrap", "part|parts[]|group|'all', mode('atlas'|'world_box'|'slope'|'roof'|'box'|'planar'|'planar_x'|'planar_y'|'planar_z'|'cylindrical'|'spherical'), tile_size(1.0), uv_scale[su,sv]|scale(1.0), uv_offset[ou,ov], uv_rotate_deg(0), flip_u(false), flip_v(false) -> seam-split zero-smear TEXCOORD_0"),
        ("uv_transform", "part|parts[]|group|'all', uv_scale[su,sv]|scale, uv_offset[ou,ov], uv_rotate_deg, flip_u, flip_v -> transforms existing UVs in place"),
        ("tex_new", "name, size(512) | width+height (16..2048), tile(true), bg('#1f242e'), alpha(1.0), bg_height(0.05), rough(0.78), metallic(0.0), emissive? -> creates 6-channel PBR texture canvas"),
        ("tex_load", "name, path(.png|.jpg), channel('albedo'|'normal'|'height'|'rough'|'metallic'|'orm'|'ao'|'emissive'), tile(true) -> loads external PNG/JPG into a texture set"),
        ("tex_list", "no args -> lists active PBR texture canvases and scene embedded textures"),
        ("tex_delete", "name -> removes a texture canvas"),
        ("tex_transform", "name, translate[dx,dy]?, rotate_deg(0), scale[sx,sy]|scalar(1.0) -> pushes 2D transform"),
        ("tex_pop_transform", "name -> pops 2D transform"),
        ("tex_reset_transform", "name -> resets 2D transform stack"),
        ("tex_layer_begin", "name -> pushes temporary Photoshop compositing layer"),
        ("tex_layer_end", "name, opacity(1.0), blend('normal'|'multiply'|'screen'|'overlay'|'add'|'darken'|'lighten'|'hard_light'|'soft_light'|'erase'|'source_atop'), blur(0.0)"),
        ("tex_clip", "name, points[[x,y],...] | d(svg path) | cx+cy+r | cx+cy+rx+ry | x+y+w+h -> pushes tiled clip mask"),
        ("tex_unclip", "name, all(false) -> pops clip mask"),
        ("tex_fill", "name, color|grad, alpha, blend, height|height_grad, rough|rough_grad, metallic, emissive, ao"),
        ("tex_poly", "name, points[[x,y],...], color|grad, stroke, shadow[dx,dy,blur,col,alpha], blur, height|height_grad, height_blend, bevel(0.0), bevel_steps(9), bevel_edge_h(0.22), bevel_highlight?, tilt[tx,ty]?, rough, metallic, emissive, clip_next(false)"),
        ("tex_path", "name, d('M..L..Q..C..Z'), color|grad, stroke, dash, shadow, blur, height, rough, metallic, emissive, stroke_only(false), clip_next(false)"),
        ("tex_rect", "name, x, y, w, h, radius(0.0), color|grad, stroke, shadow, blur, height, rough, metallic, emissive, clip_next(false)"),
        ("tex_circle", "name, cx, cy, r, color|grad, stroke, shadow, blur, height, rough, metallic, emissive, clip_next(false)"),
        ("tex_ellipse", "name, cx, cy, rx, ry, angle_deg(0), color|grad, stroke, shadow, blur, height, rough, metallic, emissive, clip_next(false)"),
        ("tex_arc", "name, cx, cy, r, start_deg, end_deg, pie(false), color|grad, stroke, height, rough"),
        ("tex_line", "name, points[[x,y],...] | x0+y0+x1+y1, smooth(false), color, width(2.0), dash?, height, rough, emissive"),
        ("tex_brush", "name, x, y, len, width, angle_deg(0), color|grad, alpha, height, rough, metallic, emissive -> organic gouache brushstroke"),
        ("tex_blade", "name, x, y, len, width, angle_deg(-90), bend(0), colors[c0,c1,c2], height_range[0.35,0.75], rough(0.72), shadow? -> curved grass/fur blade with 3D ridge"),
        ("tex_crack", "name, points[[x,y],...], width[3.0,0.4], color('#1a120a'), depth(0.55), rough(0.94) -> tapered V-groove fracture across Albedo+Height+Rough"),
        ("tex_scatter", "name, kind('blade'|'brush'|'moss_tuft'|'pebble'|'leaf'|'clover'|'circle'), count(100) | grid(24) | centers[[x,y,rx,ry]], region?, colors[], len[16,28], width[5,9], height[0.45,0.8], rough[0.65,0.9], angle[0,360], alpha[0.75,0.95], bend(8), wind_freq(0), wind_amp(95), wind_base_deg(-90), shadow?, seed(1)"),
        ("tex_text", "name, text, x, y, size(36), align('center'|'left'|'right'), letter_spacing(1.5), color, thickness, shadow, height, rough, metallic, emissive -> crisp scalable vector text with 3D emboss/engrave"),
        ("tex_noise", "name, kind('fbm'|'ridged'|'voronoi_dist'|'voronoi_edge'|'voronoi_cell'|'wood'|'weave'|'waves'|'checker'|'bricks'), channel('albedo'|'height'|'rough'|'metallic'|'ao'|'emissive'|'alpha'), freq(6), octaves(4), seed(1), warp_amp(0), warp_freq(4), min(0), max(1), ramp[], blend('replace'|'add'|'sub'|'mul'|'max'|'min'), alpha(1.0), preserve_alpha?(auto-true on transparent albedo canvases), cols(4), rows(8), mortar(0.05)"),
        ("tex_expr", "name, channel('albedo'|'height'|'rough'|'metallic'|'ao'|'emissive'|'alpha'), expr('...'), blend('replace'), alpha(1.0), preserve_alpha?(auto-true on cutout albedo canvases unless rgba()/#rrggbbaa is used) -> fast compiled Rust per-pixel math/noise/SDF shader"),
        ("tex_filter", "name, filter('blur'|'sharpen'|'invert'|'levels'|'hsv'|'grain'|'edge_wear'|'cavity_tint'), channel('albedo'|'height'|'rough'|'metallic'|'ao'), radius, strength, min, max, gamma, hue, sat, light, color, freq, seed"),
        ("tex_bake", "name, normal_strength(2.5), normal_format('opengl'|'directx'), smooth_height(1), ao_strength(0.55), ao_radius(5), ao_to_albedo(0.0), micro_grain(0.0), alpha_bleed(8) -> bakes Scharr Normal Map, Height AO, ORM, cutout alpha-bleed edge padding & registers into scene"),
        ("tex_bake_mesh", "name, part|parts[]|group, ao_rays(24), ao_dist?, self_only(false), write_ao(true), curvature_channel?, gradient_channel?, padding(8), curvature_contrast(1.0), seed(1) -> bakes 3D raytraced AO, welded mesh curvature (curv) & vertical gradient (grad_y) into UV space for smart materials"),
        ("tex_project", "name, decal, part|parts[]|group, view('front'|'back'|'left'|'right'|'top'|'bottom') | dir[x,y,z], origin[x,y,z]?, up[x,y,z]?, width?|height?|size?, max_angle_deg(75), opacity(1.0), blend('replace'), project_height?, project_rough?, project_metallic?, project_emissive?, padding(4) -> stamps 2D decal canvas orthographically onto 3D mesh UVs with grazing fade & UV-gutter padding"),
        ("tex_inspect", "name, view('sheet'|'lit'|'albedo'|'normal'|'height'|'rough'|'metallic'|'ao'|'emissive'), tile_2x2(true), light('sun'|'torch'|'moon'|'magic'), light_pos[0.35,0.28,0.28], spec(0.38), normal_strength?, size(384), out? -> 4-panel diagnostic PNG + seam_error"),
        ("tex_apply", "name, part|parts[]|group, normal_scale(1.0), roughness_scale|roughness(1.0; MULTIPLIER on canvas ORM roughness map — leave 1.0 to use painted roughness directly!), metallic_scale|metallic(1.0; MULTIPLIER on ORM metallic map), emissive_strength(1.2), alpha_mode?, tint?, keep_vertex_color(false), uv_mode?, tile_size(1.0), uv_scale?, uv_offset?, uv_rotate_deg?, flip_u?, flip_v?, render? -> binds PBR texture set to 3D mesh(es)"),
        ("tex_export", "name, dir?+prefix?+maps[]? | path+map?, size?, normal_format('opengl'|'directx')? -> exports standalone PNGs (albedo, normal, roughness, height, metallic, ao, orm, emissive)"),
        ("tex_uv_guide", "part, size(512), out? -> renders UV triangle wireframe guide PNG for UV-exact painting"),
        ("tex_fbm", "u, v, freq(4), octaves(4), seed(1) -> periodic tileable FBM value in [0..1]"),
        ("tex_voronoi", "u, v, freq(6), jitter(0.9), seed(1) -> {dist, edge, cell}"),
        ("paint_wear", "part|'all', cavity_color('#100d0d'), cavity_strength(0.38), edge_color('#d1d6db'), edge_strength(0.28) -> curvature edge-wear & crevice grime"),
        ("displace_detail", "part, detail_type(skin_pores|fabric_weave|leather_grain|wood_grain|brushed_metal|concrete|rock|carbon_fiber|asphalt|brick|water_ripples|scales), scale(12.0), strength(0.012), seed(1)"),
        ("place_on", "part, target, point[x,y,z]? | (ray_from[x,y,z]+ray_dir[x,y,z]), align_normal(true), up_axis('y'|'-y'|'z'|'-z'|'x'|'-x'), sink(0.0), offset(0.0), scale(1.0), spin_deg(0.0)"),
        ("scatter_on", "part(template), target, prefix?(auto '{part}_scattered' when merge=true), count(12; <=2000 when merge=true else <=500), merge(false), seed(1), min_dist(0.05), scale_range[0.85,1.15], yaw_jitter_deg(180), pitch_range[0,0], roll_range[0,0], align_normal(true), up_axis('y'|'-y'|'z'|'-z'|'x'|'-x'), up_blend(0.0), normal_min_y(0.35), normal_max_y(1.0), y_range[min,max]?, tint_colors[]?, color_jitter(0.0), sink(0.0), offset(0.0), group?"),
        ("morph_save", "part, name, target_part? | base_snapshot?, restore_base(true) -> stores named blendshape delta"),
        ("morph_set", "part, name+weight(typical 0..1; overshoot/negative allowed) OR weights:{'name':w}"),
        ("morph_list", "part -> morph target names and current weights"),
        ("rig_template", "preset('humanoid'|'chibi'|'biped'|'quadruped'|'humanoid_fingers'|'chibi_fingers'), auto_fit(true), fingers(false), floor_y? -> creates skeleton fitted to primary body cluster (fingers=true adds 5-finger articulated hands)"),
        ("rig_add_bone", "name, parent?, head[x,y,z], tail[x,y,z], roll_deg(0.0)"),
        ("rig_remove_bone", "name"),
        ("rig_add_socket", "name, bone, pos[x,y,z]? | offset[dx,dy,dz]? (defaults to bone tail), rot_deg[rx,ry,rz]? -> adds named weapon/shield/hat attachment socket parented to bone (exported as glTF child node + triad overlay)"),
        ("rig_remove_socket", "name -> removes attachment socket"),
        ("rig_list", "no args -> bones[], sockets[], part_bindings{}, skinned_parts[], animations[]"),
        ("rig_transform", "translate?, rotate_deg?, scale?, pivot? -> move/rotate/scale all rig bones together"),
        ("rig_bind_part", "part|parts[]|group, bone('' to unbind) -> rigid per-part attachment"),
        ("rig_auto_bind", "mode('rigid'|'auto'), joint_blend(0.14), include_base(false), only_unbound(false), floating_parts[]? -> semantic + spatial auto-binding"),
        ("rig_skin_part", "part, mode('joints'|'smooth'), joint_radius(0.18), bones[]? -> smooth skinning weights (JOINTS_0/WEIGHTS_0)"),
        ("rig_transfer_weights", "part|parts[]|group, source?|sources[]?|source_group?, k(6), smooth_iters(2), max_dist? -> transfers smooth skin weights from rigged body/source parts onto modular armor/clothing (seam-safe)"),
        ("rig_set_weights", "part, bone, verts[]? | (center+radius), weight(1.0)"),
        ("pose_set", "bone+rot_deg/pos/scale OR poses:{'bone':{'rot_deg':[...]}}, clear(false)"),
        ("pose_reset", "no args -> clears active pose back to rest"),
        ("anim_create", "name, duration(1.0), fps(24.0), looping(true)"),
        ("anim_keyframe", "clip, time, bone, rot_deg[rx,ry,rz], pos?, scale? OR keyframes:[...]"),
        ("anim_ik", "clip?, target(bone or socket name), keys[[time,x,y,z,(weight?)] | {time,pos,weight?,end_rot_deg?}], pole[x,y,z]?, keep_end_orient(false), end_rot_deg?, ease('smooth'|'linear'), samples?, weight(1.0), use_tail(false), extend(false), apply_pose(false)+pos[x,y,z]? -> analytic 2-bone IK solver writing exact bone keyframes (foot locking, weapon grips, squats)"),
        ("anim_preset", "preset('idle'|'walk'|'run'|'jump'|'wave'|'attack'|'celebrate'), name?, duration?, stride?, arm_swing?, bounce?, lean?, height?, fps(24)"),
        ("anim_list", "no args -> clips[]"),
        ("anim_delete", "clip"),
        ("anim_diagnose", "clip, floor_y? -> checks FLOOR_PENETRATION, FLOATING_CYCLE, LOOP_SEAM_POP, EXTREME_JOINT_ANGLE, KNEE_HYPEREXTENSION, MESH_SELF_CLIP"),
        ("anim_sheet", "clip, frames(8; 4..16), view('hero'|'right'|...), yaw?, pitch?, mode('shaded'|'toon'|'studio'|'pathtrace'), skeleton(false), floor_y?, width(260), height(260), out? -> multi-frame PNG + diagnostics"),
        ("anim_video", "clip? | turntable(false), frames(2..600; default 24), fps(24; 4..60), speed(1.0), qp(22), view('hero'), yaw?, pitch?, fov?, target?, dist?, mode('shaded'|'toon'|'studio'|'pathtrace'), lighting('studio'), samples(24), bounces(5), denoise(true), temporal(true), exposure?, aperture?, focus_dist?, skeleton(false), ao_rays(8), width(480; up to 1920), height(480; up to 1920), out('clip.mp4'|'clip.gif') -> compressed pure-Rust faststart H.264 MP4 or GIF89a"),
        ("turntable", "out('turntable.mp4'|'.gif'), frames(36), fps(24), mode('shaded'|'toon'|'studio'|'pathtrace'), samples(24), lighting, yaw?, pitch?, width(480), height(480) -> 360-degree constant-radius orbit video"),
        ("light_add", "name, kind('area'|'disk'|'point'|'sun'), pos[x,y,z], target[x,y,z]?, color?, intensity(12.0), size(1.5), height?, visible(true) -> custom physical light for mode='pathtrace'"),
        ("light_list", "no args -> lists custom scene lights"),
        ("light_delete", "name -> removes a scene light"),
        ("light_clear", "no args -> removes all custom scene lights (reverts to preset softbox rig)"),
        ("set_environment", "env_top?, env_bot?, env_strength(1.0), floor_enabled?, floor_y?, floor_color?, floor_roughness?, floor_metallic?, exposure(1.0), aperture(0.0), focus_dist(0.0) -> physical studio floor, sky dome & camera DoF for mode='pathtrace'"),
        ("duplicate", "part, to, offset[dx,dy,dz]?, rot?, scale?, mirror_x?, mirror_y?, mirror_z?, color?, group?, overwrite(false)"),
        ("merge", "into, parts[], keep(false), weld(0.0)"),
        ("mirror", "part, axis('x'|'y'|'z')"),
        ("symmetrize", "part, axis('x'|'y'|'z')"),
        ("transform", "part, translate|delta|offset[dx,dy,dz], rotate_deg|rot[rx,ry,rz], scale[sx,sy,sz]|scalar"),
        ("recolor", "part, color"),
        ("subdivide", "part, levels(1), smooth(true), crease_angle_deg? (preserves sharp creases + face_colors + skin weights)"),
        ("decimate", "part, target_tris(200) -> QEM simplification preserving UVs, textures & skin weights"),
        ("make_lods", "part?|parts[]?|group?, ratios([1.0,0.5,0.2]), out_dir?, prefix?, tex_max_sizes?, keep_in_scene?, export_glb? -> generates multi-level LODs preserving UVs, textures, rig & skinning + optional downscaled LOD GLB export"),
        ("game_budget", "part?|parts[]?|group? -> reports tris, verts, unique materials/draw calls, texture count, estimated RGBA/BC7 VRAM MB, tier & optimization hints"),
        ("move_verts", "part, ids[], delta[dx,dy,dz], sym_x(bool)"),
        ("conform", "part, target, mode(decal|project|closest), dir([0,0,-1]), surface_offset|offset(scalar), strength(1.0)"),
        ("conform_group", "parts[], target, dir([0,0,-1]), surface_offset|offset(scalar), layer_step"),
        ("wrap_band", "name, target, y, height, thickness, sides, surface_offset|offset(scalar), tilt_x_deg, color"),
        ("group_transform", "group|parts[], translate, rot, scale, pivot"),
        ("lattice_init", "part, nx(3), ny(3), nz(3)"),
        ("lattice_move", "part, id+delta[dx,dy,dz] OR moves:[{id,delta}], sym_x(bool)"),
        ("lattice_bake", "part"),
        ("handles_init", "part, count(12)"),
        ("handles_list", "part"),
        ("handle_move", "part, id, along_normal|delta[dx,dy,dz], radius, sym?, falloff?"),
        ("sculpt", "part, brush(grab|inflate|deflate|smooth|flatten|pinch|crease|stroke|noise|paint|paint_fill|paint_faces|bend|twist|taper|squash|shear), pos, radius, delta, amount, strength, angle_deg, axis, iters, points, sym(x|y|z), falloff (stroke/crease: +strength carves inward, -strength raises outward)"),
        ("paint_fill", "part|parts[]|'all', color, color2, mix_mode(random|noise|height|radial|normal|checker), jitter, hue_jitter, sat_jitter, noise_freq, seed, strength, faces[], per_face?, pos+radius, box_min+box_max, normal_dir+min_dot+max_dot"),
        ("ref_set", "path -> loads PNG/JPEG reference"),
        ("ref_pick", "x, y, [x1, y1], radius -> hex, rgb, suggested_color2_dark/light, suggested_jitter"),
        ("ref_grid", "out?, crop[x0,y0,x1,y1]?, divisions(10), width, height, palette(bool)"),
        ("ref_crop", "crop[x0,y0,x1,y1], out?, divisions(8), width, height"),
        ("ref_palette", "count(12) -> chroma-aware diverse foreground colors[]"),
        ("ref_measure", "crop? -> unified shadow-rejected fg_bbox_norm, fg_bbox_px, aspect_w_over_h, horizontal_slices[]"),
        ("ref_contour", "crop[x0,y0,x1,y1], color?, tolerance(42), samples(24), map_box?"),
        ("ref_calibrate", "height(2.0 meters), crop?, center_x?, unit_height?, unit_y?, reset?"),
        ("ref_solve_camera", "pairs | part_pairs | ground_ellipse | ellipse_ratio | manual(yaw, pitch, dist, target) | auto silhouette fit(auto=true|fit_silhouette=true); optional fov_deg, ortho, fix_fov, mask, shadow_reject, apply(true), reset(false)"),
        ("ref_unproject", "x, y (or u, v, or points) + plane_z|plane_y|plane_x|depth|part('scene'|part_name) -> 3D world [x,y,z]"),
        ("ref_ruler", "p0, p1, label? OR spans([[x0,y0,x1,y1,label?],...] or [{p0,p1,label?}]), bg(photo|edges|normals|depth|split|quad), out?, crop?, width, height"),
        ("ref_point", "x, y -> world [x, y]"),
        ("ref_measure_feature", "crop, color?, tolerance(42), slices(8) -> bbox, center, radii, suggested_loft_rings[]"),
        ("ref_analyze", "out?, crop?, width, height -> 4-panel [grid | edges | normals | depth]"),
        ("ref_trace_seed", "name, crop, color?, tolerance(42), samples(12), closed(true), bg, out?"),
        ("ref_trace_set", "name, points, closed(false), line_color?, verified(false), bg, crop?, width, height, out?"),
        ("ref_trace_edit", "name, move({'0':[x,y]} | {'index':i,'point':[x,y]} | [[i,x,y],...]), insert([[i,x,y],...] | {'index':i,'point':[x,y]}), delete([i,...]), verified?, closed?, bg, crop?, width, height, out?"),
        ("ref_trace_view", "names[]?, active?, bg, crop?, width, height, out?"),
        ("ref_trace_to_3d", "name, kind(loft_sym|extrude|strand), z_ratio(0.88), z(0), rings(8), center_on_trace(true), build(false), part?, depth?, bevel?, radius?, profile?, sides?, flat_front?, flat?, color?"),
        ("fit_to_ref", "part, ref_crop, color?, tolerance(42), strength(1.0), sym_x(true), scale_z(true)"),
        ("part_compare", "only_part|parts[], ref_crop, mask?, shadow_reject(true), out?, yaw?, pitch?, fov_deg?, width, height"),
        ("ref_compare", "align('auto'|'camera'|'bbox'), overlay('anaglyph'|'blend'), ref_marks[x1,y1,x2,y2]?, render_marks[x1,y1,x2,y2]?, mask?, shadow_reject(true), out?, yaw?, pitch?, fov_deg?, exclude_groups[]?, exclude_parts[]?, parts[]?, width, height"),
        ("cut_mesh", "part, to?, group?, overwrite(false), x_min/x_max/y_min/y_max/z_min/z_max?, plane[nx,ny,nz,d]? | plane_point+plane_normal?, sphere_center+sphere_radius+sphere_inside(false)?, cyl_center+cyl_radius+cyl_axis+cyl_inside(true)?, invert(false), offset(0.0), thickness(0.0), hem_radius(0.0), hem_sides(8), hem_color?, hem_part?, hem_merge(true) -> exact sequential triangle-bisection tailoring + automatic smooth hem piping"),
        ("inspect", "out?, sheet, view(hero|front|back|left|right|top|angle|ref), use_ref_camera(false), yaw?, pitch?, fov_deg?, target?, dist?, region|crop[x0,y0,x1,y1]?(fast sub-frame crop at full-frame camera density, normalized 0..1 or px), zoom_part, zoom_box[6], only_part|only, parts[], exclude_groups[], exclude_parts[], mode(shaded|toon|studio|pathtrace|clay|flat|wire|normal|uv|depth|zones|diff), lighting(studio|daylight|miami|sunset|night_neon|dramatic), samples(32), bounces(5), denoise(true), exposure?, aperture?, focus_dist?, ao_rays(4..32), skeleton(false), wire, bbox, grid, rulers, handles, lattice, faces, verts, ssaa, width(<=4096 w/ out, <=2048 inline), height, verbose(false)"),
        ("diff", "snapshot?|baseline?, out?, width, height -> before/after displacement heatmap vs last op or named snapshot"),
        ("batch", "commands[], atomic(true), render?, sheet?, mode?, out?"),
        ("script", "code, no_prelude(false), render?, out? (isolated Python 3 sandbox; `import karv`; 512MB, 250k karv.* calls, 120s; rolls back on error)"),
        ("export", "path (.glb|.obj|.stl), format?, bake_pose(false) (GLB exports rest-pose + rig/skins/animations by default; bake_pose=true freezes active pose into static geometry; preserves imported PBR textures OR bakes procedural normal/roughness maps + UVs + morph targets)"),
        ("import_mesh", "path (.glb|.gltf|.obj|.stl), replace(false), name?/prefix?, group?, normalize_height?|height?, scale(1.0), ground(false), center(false), rotate_deg[rx,ry,rz]?, merge_primitives(false), import_rig(true), import_animations(true), import_textures(true), bake_vertex_colors(false), split_islands(false) -> imports external 3D asset with PBR textures, UVs, morphs, skeleton & animations"),
        ("mesh_diagnose", "part? -> topology & health report (islands, boundary holes, non-manifold edges, winding conflicts, degenerate tris, duplicate verts, signed volume / inside-out, UVs, textures, skinning, actionable warnings)"),
        ("mesh_repair", "part?, weld(true), weld_eps?, remove_degenerate(true), fix_normals(true), fill_holes(false), max_hole_edges(64), ground(false), recenter(false) -> welds duplicate verts, removes degenerate tris, fixes face winding/orientation, caps open boundary holes via centroid fan (warns if hole loop is strongly non-planar)"),
        ("split_islands", "part, min_tris(1), prefix?, group?, delete_source(true), weld_check(true) -> splits disconnected islands into individual editable parts preserving UVs, textures, skinning & morphs"),
        ("bake_textures", "part?, clear_all_maps(false) -> samples albedo_tex into per-vertex colors and detaches texture map for free vertex painting/remeshing"),
    ];
    let mut map = serde_json::Map::with_capacity(entries.len());
    for &(k, v) in entries {
        map.insert(k.to_string(), json!(v));
    }
    Value::Object(map)
}
