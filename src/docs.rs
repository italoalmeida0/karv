use serde_json::{Value, json};

/// Compact startup instructions (< 1,300 chars — fits well inside Claude Code's 4,096-char Contract Zone).
pub const MCP_INSTRUCTIONS: &str = "karv real-time 3D sculpting, PBR, rigging, animation & asset-repair studio (low-poly to AAA models & dioramas).

Why work iteratively here: edits, sculpts & renders run in milliseconds with pre-digested visual feedback (orthographic sheets, rulers, silhouettes, contact strips, diagnostics) and zero tool friction. Don't try to blind-dump a complex model in one script — sculpt part-by-part, inspect visually, critique, and refine fast. 5-10x faster iteration loops yield dramatically better final art.

Coordinates: right-handed Y-up, meters, +Z faces camera, +X=viewer right, -X=viewer left, Y=0 ground, yaw>0 orbits toward +X.
Batch modeling runs fastest via karv_script (`import karv`; isolated Python 3, 512MB/120s, atomic rollback on error).
Relative paths in save/export/out resolve inside projects_dir under MCP.

Progressive wiki-style docs (call on demand — batch multiple lookups in 1 call!):
- karv_docs(topic='index') -> list topics (workflow, modeling, hardsurface, sculpt, materials, textures, lighting, reference, rigging, animation, morphs, export, script)
- karv_docs(topics=['sculpt', 'rigging'], cmds=['uv_unwrap', 'tex_uv_guide', 'rig_inspect']) -> fetch multiple guides & schemas + related suggestions in ONE call!
- karv_docs(query='cloth | hair | rig_xray') or karv_docs(query='/^tex_(bake|project)/', regex=true) -> ranked OR/regex/glob/synonym search with wiki cross-links!
- Inside Python scripts: karv.docs(topics=..., cmds=..., query=..., regex=...) or karv.schema(cmd).";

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
- Parametric Queries: bbox(part|parts[]|group|'all'), part_info(part), bone_pos(bone, posed=true), socket_pos(socket, posed=true), surface_point(part, point|ray_from+ray_dir), set_group(part|parts[], group).
- Live Topology & Detail Control: subdivide(part, levels=1..4) and subdivide_zone(part, zone|box|sphere|radius, levels=1..2) (crack-free Red-Green local subdivision with zero T-junctions); decimate(part, target_tris? | ratio=0.4) converts any mesh proportionally to low-poly live in the scene while preserving UVs, textures, skin weights, and zones!
- 2D-to-3D Volume Inflation, Hair/Fur Grooming & Cloth Draping (universal for characters, creatures, props & garments):
  * inflate_2d_shape(name, mask_canvas|points, size=[w,h], thickness_m=0.02, profile='pillow'|'lenticular'|'flat_bevel', res=48, bend_curve?) turns any 2D alpha mask or polygon into a watertight 3D sculpted volume with clean UVs (ornaments, armor plates, wings, badges, leaves, hair locks).
  * hair_groom / fur_groom(name, scalp_part, guides=[{points, width, clump, layers, curl},...], card_count=96, style='cards'|'tubes', gravity, flyaways, transfer_rig=true) interpolates dense multi-layer hair/fur cards or tubes rooted on any mesh surface with standardized UVs and automatic skin weights.
  * cloth_fit / cloth_drape(part, target|targets[], offset_mm=3.5, stiffness=0.5, drape_steps=24, gravity=0.008, pin_zone?, pin_top_pct=0.12, transfer_rig=true) pushes garments cleanly outside body surfaces (zero clipping) with PBD gravity/bend relaxation and rig transfer.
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

    ("sculpt", "Sculpting, Semantic Zones, Curve Creases, ARAP, 2D Silhouette Fit & Micro-Detail:
- Semantic Zones & Feathered Masks: zone_set(part, zone, verts[] | box_min/max | center+radius | x/y/z_range, mode='replace'|'add'|'remove'|'clear', sym?), zone_from_bones(part, min_weight=0.25), zone_list(part). Almost all sculpt/transform/paint/deform commands accept mask_zone='name' + mask_feather=2 (ring hops) for smooth localized edits!
- Standard Brushes: sculpt(part, brush='grab'|'inflate'|'deflate'|'smooth'|'flatten'|'pinch'|'crease'|'stroke'|'noise'|'paint'|'paint_fill'|'paint_faces'|'bend'|'twist'|'taper'|'squash'|'shear', pos, radius, delta/amount/strength, sym='x'|'y'|'z', falloff, mask_zone?, mask_feather?).
- Curve-Driven Sculpting: sculpt_curve(part, points[[x,y,z],...], mode='crease_clean'|'tuck_inward'|'muscle_ridge'|'flatten_plane', width_m=0.015, depth_m=0.005, pinch=0.2, sym='x', mask_zone?) — razor-clean lip clefts, eyelid creases, nasolabial/garment folds, muscle ridges, and planar nose/jaw bridges.
- Volume-Preserving ARAP Deformation: deform_arap(part, handles=[{pos, target|delta, radius, fixed?}, ...], iterations=6, rigidity=0.85, sym?, mask_zone?) — Sorkine-Alexa local-global ARAP reshaping (adjust proportions, musculature, silhouettes, or creature anatomy without pinching or tearing!).
- 2D Ortho Silhouette & Landmark Fit: fit_2d(part, landmarks={name:{src?, front?:[x,y], side?:[z,y]}}, front_silhouette?, side_silhouette?, preserve_details=0.85, strength=1.0, sym='x', mask_zone?) — Multi-Quadric RBF warping matching Front (X/Y) & Side (Z/Y) contours simultaneously.
- Real 2D-to-3D Texture Displacement: tex_displace(part, canvas, channel='height'|'vector_disp', strength_m=0.005, mid_level=0.5, adaptive_subdiv=false, max_levels=1, mask_zone?) — displaces actual 3D vertices from any 2D PBR canvas height/vector map (optionally auto-subdividing high-gradient zones first).
- paint / paint_fill / paint_faces(part|parts[]|'all', color, color2?, mix_mode='random'|'noise'|'height'|'radial'|'normal'|'checker', jitter, faces[]?, pos+radius?, box_min/max?, normal_dir?, mask_zone?).
- displace_detail(part, detail_type='rock'|'concrete'|'skin_pores'|'fabric_weave'|'leather_grain'|'wood_grain'|'brushed_metal'|'carbon_fiber'|'asphalt'|'brick'|'water_ripples'|'scales', scale, strength, seed, mask_zone?): geometric 3D micro-displacement.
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
- Named Reusable Materials: define_material(name, preset=..., roughness=..., ...) registers a scene material library entry so any part creation command (add_part/loft/sweep/body/card/clay_build/etc.) can pass material='name' directly! Rebuilding an existing part name automatically preserves its material, UVs, and normals unless reset_meta=true.
- uv_unwrap(part|'all', mode='head_cyl'|'face'|'lscm'|'conformal'|'zone_atlas'|'zones'|'atlas'|'world_box'|'slope'|'roof'|'box'|'planar'|'planar_x'|'planar_y'|'planar_z'|'cylindrical'|'spherical', tile_size=1.0, uv_scale=[1,1], uv_offset=[0,0], uv_rotate_deg=0, flip_u=false, flip_v=false): seam-split zero-smear TEXCOORD_0. Use mode='head_cyl'/'face' for uninterrupted centered face/head unwraps (rear seam at -Z), mode='lscm'/'conformal' for low-distortion conformal unwrap on open patches/limbs/garments, mode='zone_atlas'/'zones' to pack each semantic zone (from zone_set/zone_from_bones) as its own clean UV island, mode='atlas' for non-overlapping 6-face unique baking, mode='world_box' for constant wall scale, and mode='slope'/'roof' for downhill shingles! Check alignment with inspect(mode='uv').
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
     tex_expr(channel='albedo'|'height'|'rough'|..., expr='mix(#244c12, #729e1c, clamp(fbm(u,v,4,4,1)*1.15, 0, 1))', preserve_alpha=auto) -> auto-preserves cutout alpha on transparent canvases unless rgba()/#rrggbbaa is used! Vars: u,v,x,y,w,h,r,g,b,a,height,rough,metallic,ao,curv,grad_y,thick,zmask; fns: zone('name'), fbm, ridged, voronoi_edge/dist/cell, sd_circle/box/round_box/segment, mix/lerp, smoothstep, clamp, rgb, rgba, hsl, #hex!
     tex_fbm(u, v, freq, octaves, seed) / tex_voronoi(u, v, freq, seed) -> scalar helpers for Python loops.
   - 3D Mesh Baking, Semantic Zone Masks & Multi-View Projection (Substance-style smart materials & decals!):
     karv.uv_unwrap('head', mode='head_cyl') -> centered face unwrap (or mode='zone_atlas' / 'lscm' / 'atlas')!
     karv.tex_bake_mesh('skin', part='head', ao_rays=24, bake_thickness=True, padding=8) -> bakes raytraced 3D Ambient Occlusion (ao), welded 3D Curvature (curv: >0.5 convex edge, <0.5 crevice), vertical gradient (grad_y: 0..1), and raytraced Subsurface Thickness (thick: 0 thin ears/nostrils/fingers .. 1 dense core) into UV space! Immediately powers tex_expr ('ao', 'curv', 'grad_y', 'thick') and upgrades tex_filter('edge_wear' / 'cavity_tint')!
     karv.tex_zone_mask('skin', part='head', zone='lips', feather=0.015, blur_px=2) -> bakes any semantic mesh zone into a soft UV mask queried in tex_expr via zone('lips') or zmask!
     karv.tex_project('skin', decal='eye_makeup', part='head', view='front'|dir=[0,0,-1], mirror_x=True, max_angle_deg=75, opacity=1.0, padding=4) -> stamps any 2D decal canvas onto 3D UVs with optional automatic X-symmetry mirroring (mirror_x=True), grazing fade & gutter padding!
     karv.tex_project_multiview('skin', part='body', views=[{decal:'front_tex', view:'front'}, {decal:'side_tex', view:'right'}, ...], blend_power=3.0) -> seamless N-view projection weighted by (dot(N,V))^p!
   - Clipping, layers & filters:
     tex_clip / tex_unclip, tex_transform / tex_pop_transform / tex_reset_transform, tex_layer_begin / tex_layer_end(opacity, blend, blur),
     tex_filter(filter='blur'|'sharpen'|'invert'|'levels'|'hsv'|'grain'|'edge_wear'|'cavity_tint', channel, radius, strength, color).
3. Bake & visually inspect in 1 sheet:
   karv.tex_bake('roof', normal_strength=2.9, normal_format='opengl'|'directx', smooth_height=1, ao_strength=0.55, ao_to_albedo=0.15, alpha_bleed=8) -> auto-pads cutout alpha edges (RGB + height) to eliminate bilinear/mipmap halos and cliff normals!
   karv.tex_inspect('roof', view='sheet'|'lit'|'albedo'|'normal'|'height'|'rough', tile_2x2=True, light='sun'|'torch'|'moon'|'magic', out='roof_sheet.png') -> 4-panel sheet + seam_error!
4. Export standalone PNGs OR apply directly to 3D parts (renders normal maps live in shaded, toon, studio, pathtrace & embeds into .glb!):
   karv.tex_export('roof', dir='out_tex', prefix='roof', maps=['albedo','normal','roughness','height','ao','orm'], size=1024, normal_format='directx')
   karv.tex_apply('roof', part='house_roof', normal_scale=1.2, uv_mode='slope', tile_size=1.4)
   karv.tex_from_part('recovered', part='imported_head') -> pulls embedded scene textures back into an editable 6-channel canvas (auto-syncs dirty canvases on save/export)!
   karv.inspect(mode='uv', view='hero') -> verify UV flow & scale!
   karv.tex_load('custom', path='my_tex.png', channel='albedo'|'normal'|'rough'|'height'|'orm') -> import external PNG maps!
   karv.tex_uv_guide('head', background='ao'|'curv'|'thickness'|'albedo'|'zones'|'none', canvas?, show_zones=True, size=1024, out='head_uv.png') -> photographic UV mold guide showing eyes, nostrils, lips, ears, folds & zone labels right underneath the UV wireframe!"),

    ("lighting", "Inspection, Lookdev Strip, X-Ray Rig Sheet, Studio Raytracer & Monte Carlo Path Tracer:
- inspect(mode='shaded'|'toon'|'studio'|'pathtrace'|'unlit'|'lookdev_strip'|'rig_xray'|'clay'|'flat'|'wire'|'normal'|'depth'|'zones'|'diff', sheet=bool, view='hero'|'front'|'back'|'left'|'right'|'top'|'angle'|'ref', yaw?, pitch?, fov_deg?, target?, dist?, region=[x0,y0,x1,y1]?, transparent_bg=false, outline_px=0, outline_color='#101218', samples=32, bounces=5, denoise=true, exposure?, aperture?, focus_dist?, zoom_part?, zoom_bone?, zoom_box?, only_part?, parts[]?, exclude_groups[]?, skeleton=bool, width, height, out?).
  TIP: mode='unlit' renders pure raw texture/vertex albedo without shading; mode='lookdev_strip' renders a calibrated 4-panel [UNLIT ALBEDO | NORMAL MAP | NEUTRAL STUDIO | DRAMATIC LIT] strip in one call to separate texture bugs from lighting bugs!
  TIP: mode='rig_xray' (or rig_inspect(zoom_bone='hand_L')) renders a 2D Orthographic X-Ray Rig Sheet ([FRONT X/Y | RIGHT SIDE Z/Y | TOP X/Z] + optional zoom) with a centimeter grid, translucent silhouette, red markers on joints outside the mesh, and exact per-joint coordinates + surface_dist_mm JSON!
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
- Compare: part_compare(only_part|parts[], ref_crop?) and ref_compare(align='camera'|'bbox', overlay='anaglyph'|'blend', ref_marks[x1,y1,x2,y2]?, render_marks[x1,y1,x2,y2]?, mask?, shadow_reject=true) -> Cyan=Ref / Red=3D internal-line overlay + internal_edge_agree + silhouette IoU + regional IoU + per-height-band numerical silhouette_deltas (left/right/width mm errors!) + color_score."),

    ("rigging", "Two-Tier Game-Ready Skeletal Rigging & 2D Ortho X-Ray Verification:
- rig_template(preset='humanoid'|'chibi'|'biped'|'quadruped'|'humanoid_fingers'|'chibi_fingers', auto_fit=true, fit_mode='auto'|'bbox'|'topology', fingers=false, floor_y?, preserve_custom=true, keep_sockets=true) creates skeleton fitted to the character's primary body cluster (fit_mode='topology' uses geodesic BFS limb skeletonization to detect arms/legs/head in arbitrary poses — A-pose, T-pose, seated, or heroic!; preserve_custom preserves extra custom bones/sockets on re-run!).
- TIP: Always give parts descriptive names or groups (head, torso, boots, goggles, island) for 100% deterministic auto-binding and pedestal separation. Rig uses anatomical standard left/right (+X = _L character left, -X = _R character right; matches Blender/Mixamo/Unity).
- Custom bones & attachment sockets: rig_add_bone(name, parent?, head[x,y,z], tail[x,y,z]), rig_remove_bone(name), rig_add_socket(name, bone, pos?|offset?, rot_deg?) (exports named glTF attachment node under bone for swords/shields/hats/torches & draws XYZ triad in inspect(skeleton=true)!), rig_remove_socket(name), attach_to_socket(part|parts[]|group, socket, offset?, rot_deg?), bone_pos(bone, posed=true), socket_pos(socket, posed=true), rig_list().
- Bake Pose as New Rest Pose: rig_apply_pose_as_rest() / pose_to_rest() freezes the current posed mesh & skeleton into the new rest pose (e.g. convert T-pose <-> A-pose cleanly!) while resetting active_pose and updating inverse bind matrices.
- Tier 1 (Rigid per-part binding — ideal for hair, goggles, eyes, boots, props, armor):
  rig_bind_part(part|parts[]|group, bone) OR rig_auto_bind(mode='rigid'|'auto', only_unbound=false, floating_parts[]?).
- Tier 2 (Smooth skinning focused at joints — shoulder/elbow/hip/knee/neck/waist for continuous meshes):
  rig_skin_part(part, mode='joints'|'smooth', joint_radius=0.18, bones[]?) + surgical rig_set_weights(part, bone, verts[]|center+radius, weight).
- Modular Equipment / Clothing Weight Transfer (armor, tunics, capes sharing a base body rig):
  rig_transfer_weights(part|parts[]|group, source='body'|sources[]|source_group?, k=6, smooth_iters=2, max_dist?) transfers smooth skin weights from a rigged body mesh onto modular gear with normal-aware proximity and seam-safe smoothing.
- Verify visually in 2D Orthographic X-Ray (zero perspective parallax!): rig_inspect(zoom_bone='hand_L'|'head', out=...) or inspect(mode='rig_xray') renders [FRONT X/Y | RIGHT SIDE Z/Y | TOP X/Z] + optional close-up with centimeter grid, translucent silhouette, red rings on any joint protruding outside the mesh, and exact per-joint coordinates + surface_dist_mm JSON! Also works with inspect(skeleton=true).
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

    ("script", "Script-First & Multi-Script Architecture (`karv_script` / `karv run` / `karv eval`):
- Run single scripts OR multi-file modular pipelines directly from disk without pasting giant code strings:
  * karv_script(path='head.py', params={'scale': 1.1}) OR karv_script(paths=['00_materials.py', '01_body.py', '02_head.py', '03_rig.py'], params={...}, rollback=true).
  * Local sibling imports work cleanly inside scripts (`import common_utils` or `from helpers import make_ring` resolves `.py` modules in the script's directory), AND `karv.include('02_head.py', params={...})` runs another script in-process!
  * Persistent cross-script state: `karv.set_var('hip_y', 0.92)` / `karv.get_var('hip_y')` / `karv.vars()`, plus `karv.params` dict for run-time parameter overrides!
- Instant Sub-Second Re-Runs via Stage Checkpoints & Module Ownership:
  * `if karv.stage('body', key=[karv.params.get('height', 1.75)]): ...; karv.stage_end()` caches scene state by SHA-256 fingerprint — when tweaking only the head or textures, unchanged stages restore in ~2ms instead of rebuilding!
  * `karv.module_begin('head')` ... `karv.module_end()` tracks which parts belong to that module and automatically prunes stale/renamed parts when the module re-runs!
- `import karv` exposes every command as `karv.<cmd>(...)` plus `karv.exec({...})`, `karv.docs(...)`, `karv.schema(cmd)`.
- Use set_prelude(code) / get_prelude() to persist reusable Python helper functions across inline calls (skip with no_prelude=true).
- Isolated sandbox (no OS/file/net access beyond read-only local module imports; reflection builtins like dir()/vars() are omitted — use karv.schema()/karv.docs()). Limits: 512 MB RAM, 256 recursion depth, 250k `karv.*` calls, 120s turn. Atomic scene rollback on error (pass rollback=false to keep partial state for debugging; errors include last 20 stdout lines!)."),
];

/// Compact Levenshtein edit distance for fuzzy command/topic suggestions.
fn docs_levenshtein(a: &str, b: &str) -> usize {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=bc.len()).collect();
    let mut curr = vec![0usize; bc.len() + 1];
    for (i, &ca) in ac.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bc.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (curr[j] + 1).min(prev[j + 1] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bc.len()]
}

// ---------- Zero-dependency bounded mini-regex & glob engine (ReDoS-proof) ----------

#[derive(Clone, Debug)]
enum RxNode {
    Alt(Vec<Vec<RxNode>>),
    Seq(Vec<RxNode>),
    Repeat { inner: Box<RxNode>, min: usize, max: Option<usize> },
    Any,
    Lit(char),
    Class { neg: bool, chars: Vec<char>, ranges: Vec<(char, char)> },
    AnchorStart,
    AnchorEnd,
}

fn parse_rx_alt(chars: &[char], pos: &mut usize, depth: usize) -> Result<RxNode, String> {
    if depth > 16 {
        return Err("regex nesting depth limit (16) exceeded".into());
    }
    let mut branches = Vec::new();
    branches.push(parse_rx_seq(chars, pos, depth)?);
    while *pos < chars.len() && chars[*pos] == '|' {
        *pos += 1;
        branches.push(parse_rx_seq(chars, pos, depth)?);
    }
    if branches.len() == 1 {
        Ok(RxNode::Seq(branches.into_iter().next().unwrap()))
    } else {
        Ok(RxNode::Alt(branches))
    }
}

fn parse_rx_seq(chars: &[char], pos: &mut usize, depth: usize) -> Result<Vec<RxNode>, String> {
    let mut seq = Vec::new();
    while *pos < chars.len() && chars[*pos] != '|' && chars[*pos] != ')' {
        let mut atom = match chars[*pos] {
            '^' => { *pos += 1; RxNode::AnchorStart }
            '$' => { *pos += 1; RxNode::AnchorEnd }
            '.' => { *pos += 1; RxNode::Any }
            '(' => {
                *pos += 1;
                let inner = parse_rx_alt(chars, pos, depth + 1)?;
                if *pos >= chars.len() || chars[*pos] != ')' {
                    return Err("unclosed '(' in regex".into());
                }
                *pos += 1;
                inner
            }
            '[' => {
                *pos += 1;
                let neg = if *pos < chars.len() && chars[*pos] == '^' { *pos += 1; true } else { false };
                let mut cls_chars = Vec::new();
                let mut cls_ranges = Vec::new();
                let mut closed = false;
                while *pos < chars.len() {
                    if chars[*pos] == ']' && (!cls_chars.is_empty() || !cls_ranges.is_empty()) {
                        *pos += 1;
                        closed = true;
                        break;
                    }
                    if chars[*pos] == '\\' && *pos + 1 < chars.len() {
                        let esc = chars[*pos + 1];
                        *pos += 2;
                        match esc {
                            'd' => { cls_ranges.push(('0', '9')); continue; }
                            'w' => { cls_ranges.push(('a', 'z')); cls_ranges.push(('0', '9')); cls_chars.push('_'); continue; }
                            's' => { cls_chars.extend_from_slice(&[' ', '\t', '\n', '\r']); continue; }
                            other => {
                                let c1 = other.to_ascii_lowercase();
                                if *pos + 1 < chars.len() && chars[*pos] == '-' && chars[*pos + 1] != ']' {
                                    *pos += 1;
                                    let c2 = if chars[*pos] == '\\' && *pos + 1 < chars.len() {
                                        *pos += 2; chars[*pos - 1].to_ascii_lowercase()
                                    } else {
                                        let c = chars[*pos].to_ascii_lowercase(); *pos += 1; c
                                    };
                                    cls_ranges.push((c1.min(c2), c1.max(c2)));
                                } else {
                                    cls_chars.push(c1);
                                }
                                continue;
                            }
                        }
                    }
                    let c1 = chars[*pos].to_ascii_lowercase();
                    *pos += 1;
                    if *pos + 1 < chars.len() && chars[*pos] == '-' && chars[*pos + 1] != ']' {
                        *pos += 1;
                        let c2 = if chars[*pos] == '\\' && *pos + 1 < chars.len() {
                            *pos += 2; chars[*pos - 1].to_ascii_lowercase()
                        } else {
                            let c = chars[*pos].to_ascii_lowercase(); *pos += 1; c
                        };
                        cls_ranges.push((c1.min(c2), c1.max(c2)));
                    } else {
                        cls_chars.push(c1);
                    }
                }
                if !closed {
                    return Err("unclosed '[' in regex".into());
                }
                RxNode::Class { neg, chars: cls_chars, ranges: cls_ranges }
            }
            '\\' => {
                *pos += 1;
                if *pos >= chars.len() {
                    return Err("trailing '\\' in regex".into());
                }
                let esc = chars[*pos];
                *pos += 1;
                match esc {
                    'd' => RxNode::Class { neg: false, chars: vec![], ranges: vec![('0', '9')] },
                    'D' => RxNode::Class { neg: true, chars: vec![], ranges: vec![('0', '9')] },
                    'w' => RxNode::Class { neg: false, chars: vec!['_'], ranges: vec![('a', 'z'), ('0', '9')] },
                    'W' => RxNode::Class { neg: true, chars: vec!['_'], ranges: vec![('a', 'z'), ('0', '9')] },
                    's' => RxNode::Class { neg: false, chars: vec![' ', '\t', '\n', '\r'], ranges: vec![] },
                    'S' => RxNode::Class { neg: true, chars: vec![' ', '\t', '\n', '\r'], ranges: vec![] },
                    other => RxNode::Lit(other.to_ascii_lowercase()),
                }
            }
            '*' | '+' | '?' => {
                return Err(format!("unexpected quantifier '{}' in regex", chars[*pos]));
            }
            other => {
                *pos += 1;
                RxNode::Lit(other.to_ascii_lowercase())
            }
        };
        while *pos < chars.len() && matches!(chars[*pos], '*' | '+' | '?') {
            let q = chars[*pos];
            *pos += 1;
            let (min, max) = match q {
                '*' => (0, None),
                '+' => (1, None),
                _ => (0, Some(1)),
            };
            atom = RxNode::Repeat { inner: Box::new(atom), min, max };
        }
        seq.push(atom);
    }
    Ok(seq)
}

fn compile_mini_regex(pattern: &str) -> Result<RxNode, String> {
    let chars: Vec<char> = pattern.chars().collect();
    if chars.len() > 256 {
        return Err("regex pattern exceeds max length (256 chars)".into());
    }
    let mut pos = 0usize;
    let node = parse_rx_alt(&chars, &mut pos, 0)?;
    if pos < chars.len() {
        return Err(format!("unexpected '{}' in regex", chars[pos]));
    }
    Ok(node)
}

fn rx_match_node(node: &RxNode, text: &[char], idx: usize, steps: &mut usize) -> Vec<usize> {
    if *steps > 400_000 { return Vec::new(); }
    *steps += 1;
    let n_states = text.len() + 1;
    match node {
        RxNode::AnchorStart => if idx == 0 { vec![idx] } else { vec![] },
        RxNode::AnchorEnd => if idx == text.len() { vec![idx] } else { vec![] },
        RxNode::Any => if idx < text.len() { vec![idx + 1] } else { vec![] },
        RxNode::Lit(c) => if idx < text.len() && text[idx] == *c { vec![idx + 1] } else { vec![] },
        RxNode::Class { neg, chars, ranges } => {
            if idx >= text.len() { return vec![]; }
            let ch = text[idx];
            let hit = chars.contains(&ch) || ranges.iter().any(|&(a, b)| ch >= a && ch <= b);
            if hit ^ *neg { vec![idx + 1] } else { vec![] }
        }
        RxNode::Seq(nodes) => rx_match_seq(nodes, text, idx, steps),
        RxNode::Alt(branches) => {
            let mut seen = vec![false; n_states];
            let mut out = Vec::new();
            for b in branches {
                for end in rx_match_seq(b, text, idx, steps) {
                    if !seen[end] { seen[end] = true; out.push(end); }
                }
            }
            out
        }
        RxNode::Repeat { inner, min, max } => {
            let mut states = vec![idx];
            let mut out_seen = vec![false; n_states];
            let mut out = Vec::new();
            if *min == 0 { out_seen[idx] = true; out.push(idx); }
            let limit = max.unwrap_or(text.len().saturating_sub(idx) + 1);
            let mut next_seen = vec![false; n_states];
            for count in 1..=limit {
                if *steps > 400_000 { break; }
                let mut next = Vec::new();
                for &st in &states {
                    for end in rx_match_node(inner, text, st, steps) {
                        *steps += 1;
                        if end == st && count > *min { continue; }
                        if !next_seen[end] {
                            next_seen[end] = true;
                            next.push(end);
                        }
                    }
                }
                for &e in &next { next_seen[e] = false; }
                if next.is_empty() { break; }
                if count >= *min {
                    for &end in &next {
                        if !out_seen[end] { out_seen[end] = true; out.push(end); }
                    }
                }
                states = next;
            }
            out
        }
    }
}

fn rx_match_seq(nodes: &[RxNode], text: &[char], idx: usize, steps: &mut usize) -> Vec<usize> {
    let n_states = text.len() + 1;
    let mut states = vec![idx];
    let mut next_seen = vec![false; n_states];
    for n in nodes {
        let mut next = Vec::new();
        for &st in &states {
            if *steps > 400_000 { return Vec::new(); }
            for end in rx_match_node(n, text, st, steps) {
                *steps += 1;
                if !next_seen[end] {
                    next_seen[end] = true;
                    next.push(end);
                }
            }
        }
        for &e in &next { next_seen[e] = false; }
        if next.is_empty() { return Vec::new(); }
        states = next;
    }
    states
}

fn rx_is_start_anchored(node: &RxNode) -> bool {
    match node {
        RxNode::AnchorStart => true,
        RxNode::Seq(nodes) => nodes.first().map(rx_is_start_anchored).unwrap_or(false),
        RxNode::Alt(branches) => !branches.is_empty() && branches.iter().all(|b| b.first().map(rx_is_start_anchored).unwrap_or(false)),
        _ => false,
    }
}

fn mini_regex_is_match(rx: &RxNode, haystack_lower: &str, steps: &mut usize) -> bool {
    let chars: Vec<char> = haystack_lower.chars().collect();
    let max_start = if rx_is_start_anchored(rx) { 0 } else { chars.len() };
    for start in 0..=max_start {
        if *steps > 400_000 { return false; }
        if !rx_match_node(rx, &chars, start, steps).is_empty() {
            return true;
        }
    }
    false
}

/// Wildcard glob matcher (`*` matches 0+ chars, `?` matches 1 char), case-insensitive.
fn glob_match(pattern_lower: &str, text_lower: &str) -> bool {
    let p: Vec<char> = pattern_lower.chars().collect();
    let t: Vec<char> = text_lower.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' { pi += 1; }
    pi == p.len()
}

// ---------- Wiki-Style Cross-Links, Workflow Tips & Domain Synonyms ----------

/// Domain synonym/intent expansion: maps common concepts to Karv commands & topics.
const SYNONYM_MAP: &[(&[&str], &[&str], &[&str])] = &[
    (&["lowpoly", "low-poly", "simplify", "reduce", "lod", "optimize", "budget", "polycount", "vram"], &["decimate", "make_lods", "game_budget"], &["modeling", "rigging"]),
    (&["uv", "unwrap", "seam", "atlas", "lscm", "conformal", "face_uv", "head_uv", "uv_guide"], &["uv_unwrap", "tex_uv_guide", "uv_transform", "tex_bake_mesh"], &["materials", "textures"]),
    (&["rig", "skeleton", "bone", "joint", "xray", "skin", "weight", "weights", "bind", "tpose", "apose"], &["rig_template", "rig_inspect", "rig_auto_bind", "rig_skin_part", "rig_transfer_weights", "rig_apply_pose_as_rest"], &["rigging"]),
    (&["cloth", "garment", "shirt", "dress", "skirt", "pants", "cape", "jacket", "drape", "armor", "tailor"], &["cloth_fit", "cut_mesh", "shell", "rig_transfer_weights", "measure_gap"], &["modeling", "hardsurface"]),
    (&["hair", "fur", "groom", "strand", "strands", "eyelash", "eyebrow", "beard", "feathers", "ponytail"], &["hair_groom", "sweep", "card", "set_material"], &["modeling", "materials"]),
    (&["deform", "reshape", "proportion", "proportions", "muscle", "muscular", "fat", "curvy", "silhouette", "arap", "morph"], &["deform_arap", "fit_2d", "sculpt_curve", "zone_set", "lattice_init", "morph_save"], &["sculpt", "morphs"]),
    (&["crease", "wrinkle", "fold", "lips", "eyelid", "ridge", "curve", "sculpt"], &["sculpt_curve", "sculpt", "subdivide_zone", "zone_set"], &["sculpt"]),
    (&["zone", "zones", "mask", "region", "selection", "feather"], &["zone_set", "zone_from_bones", "zone_list", "tex_zone_mask", "subdivide_zone"], &["sculpt", "textures"]),
    (&["subdiv", "subdivide", "detail", "highpoly", "displace", "displacement", "bump", "pores"], &["subdivide_zone", "subdivide", "tex_displace", "displace_detail"], &["sculpt", "hardsurface"]),
    (&["2d", "inflate", "pillow", "badge", "ornament", "wing", "emblem", "extrude"], &["inflate_2d_shape", "extrude", "tex_new", "tex_displace"], &["modeling", "textures"]),
    (&["decal", "tattoo", "makeup", "scar", "eye", "eyes", "stamp", "project", "projection", "multiview"], &["tex_project", "tex_project_multiview", "tex_uv_guide", "tex_bake"], &["textures"]),
    (&["thickness", "sss", "subsurface", "translucency", "skin_shader", "anisotropy", "pbr"], &["tex_bake_mesh", "set_material", "define_material", "tex_expr"], &["materials", "textures"]),
    (&["lookdev", "unlit", "albedo", "pathtrace", "raytrace", "toon", "cel", "light", "lighting", "render", "icon", "transparent"], &["inspect", "light_add", "set_environment", "rig_inspect"], &["lighting"]),
    (&["script", "multi", "module", "cache", "stage", "checkpoint", "var", "params", "import", "include", "prelude"], &["script", "stage", "stage_end", "module_begin", "module_end", "define_material", "set_var", "get_var"], &["script"]),
    (&["query", "measure", "bbox", "bounds", "socket", "attach", "align", "snap", "gap", "contact"], &["bbox", "part_info", "bone_pos", "socket_pos", "surface_point", "attach_to_socket", "align_part", "measure_gap"], &["modeling", "rigging"]),
    (&["anim", "animation", "walk", "run", "jump", "ik", "keyframe", "video", "mp4", "gif", "turntable", "pose"], &["anim_preset", "anim_ik", "anim_keyframe", "anim_get", "anim_sheet", "anim_video", "anim_diagnose", "pose_set"], &["animation"]),
    (&["glb", "gltf", "obj", "stl", "export", "repair", "hole", "holes", "island", "islands", "cleanup", "scan"], &["import_mesh", "mesh_diagnose", "mesh_repair", "split_islands", "bake_textures", "tex_from_part", "export"], &["export"]),
    (&["foliage", "tree", "leaf", "leaves", "grass", "plant", "scatter", "chain", "catenary"], &["card", "scatter_on", "array_curve", "sweep", "tex_blade", "tex_scatter"], &["modeling", "textures"]),
    (&["reference", "ref", "photo", "camera", "iou", "compare", "trace", "ruler", "palette"], &["ref_set", "ref_calibrate", "ref_solve_camera", "ref_compare", "part_compare", "ref_unproject", "fit_2d"], &["reference"]),
];

/// Curated wiki cross-links: (command, parent_topic, related_commands, workflow_tip).
fn command_wiki_meta(cmd: &str) -> (&'static str, Vec<&'static str>, Option<&'static str>) {
    match cmd {
        "uv_unwrap" => ("materials", vec!["tex_uv_guide", "uv_transform", "tex_bake_mesh", "tex_apply", "inspect"],
            Some("Use mode='head_cyl' for faces, 'lscm' for open patches, 'zone_atlas' for semantic zones, then inspect via tex_uv_guide(part, background='ao') or inspect(mode='uv').")),
        "tex_uv_guide" => ("textures", vec!["uv_unwrap", "tex_bake_mesh", "tex_zone_mask", "tex_project", "tex_new"],
            Some("Pass background='ao'|'curv'|'thickness'|'albedo'|'zones' to get a photographic 2D mold with eyes/lips/folds and zone labels under the UV wireframe.")),
        "tex_bake_mesh" => ("textures", vec!["uv_unwrap", "tex_uv_guide", "tex_zone_mask", "tex_expr", "tex_filter", "tex_apply"],
            Some("Enable bake_thickness=True to expose 'thick' alongside 'ao', 'curv', and 'grad_y' in tex_expr.")),
        "tex_project" => ("textures", vec!["tex_project_multiview", "tex_uv_guide", "tex_bake", "tex_apply"],
            Some("Pass mirror_x=True for symmetrical eyes/makeup/scars, or use tex_project_multiview for seamless multi-angle projection.")),
        "tex_project_multiview" => ("textures", vec!["tex_project", "uv_unwrap", "tex_uv_guide", "tex_bake", "tex_apply"],
            Some("Blends N directional canvases by (dot(N,V))^blend_power across seams.")),
        "tex_zone_mask" => ("textures", vec!["zone_set", "zone_from_bones", "tex_expr", "tex_uv_guide"],
            Some("Reference baked masks inside tex_expr via zone('name') or zmask.")),
        "tex_from_part" => ("textures", vec!["import_mesh", "tex_expr", "tex_filter", "tex_bake", "tex_apply"],
            Some("Recovers embedded textures from imported/saved parts back into an editable 6-channel canvas; dirty canvases auto-sync on save/export.")),
        "tex_new" | "tex_bake" | "tex_apply" | "tex_inspect" => ("textures", vec!["tex_new", "tex_expr", "tex_noise", "tex_bake_mesh", "tex_bake", "tex_inspect", "tex_apply", "tex_export"],
            Some("Keep roughness=1.0 on tex_apply to use the canvas ORM roughness map directly without multiplying it down.")),
        "zone_set" | "zone_from_bones" | "zone_list" => ("sculpt", vec!["sculpt", "sculpt_curve", "deform_arap", "subdivide_zone", "fit_2d", "tex_zone_mask", "uv_unwrap"],
            Some("Pass mask_zone='name' + mask_feather=0.04 on sculpt, transform, paint_fill, sculpt_curve, deform_arap, fit_2d, or tex_displace.")),
        "sculpt_curve" => ("sculpt", vec!["zone_set", "subdivide_zone", "deform_arap", "sculpt", "fit_2d"],
            Some("Modes: 'crease_clean' (lip/eyelid lines), 'tuck_inward' (garment/skin folds), 'muscle_ridge', 'flatten_plane'.")),
        "deform_arap" => ("sculpt", vec!["zone_set", "fit_2d", "sculpt_curve", "lattice_init", "decimate"],
            Some("Reshapes musculature, silhouettes, or proportions smoothly while preserving local volume and surface details.")),
        "subdivide_zone" => ("sculpt", vec!["zone_set", "sculpt_curve", "tex_displace", "decimate", "subdivide"],
            Some("Crack-free Red-Green local subdivision (zero T-junctions) — concentrate density only on faces, hands, or ornaments.")),
        "fit_2d" => ("sculpt", vec!["ref_compare", "ref_analyze", "deform_arap", "sculpt_curve", "zone_set"],
            Some("Combine front_landmarks + side_landmarks (or profiles) to lock both orthogonal silhouettes in one RBF solve.")),
        "tex_displace" => ("sculpt", vec!["subdivide_zone", "tex_new", "tex_noise", "tex_bake", "decimate"],
            Some("Pass adaptive_subdiv=True to automatically subdivide high-gradient regions before displacing vertices.")),
        "inflate_2d_shape" => ("modeling", vec!["tex_new", "extrude", "sculpt_curve", "cloth_fit", "place_on"],
            Some("Profiles: 'pillow' (organic/ornaments), 'lenticular' (blades/wings/leaves), 'flat_bevel' (armor plates/badges) + optional bend_curve.")),
        "hair_groom" | "fur_groom" => ("modeling", vec!["sweep", "card", "set_material", "rig_transfer_weights", "tex_new"],
            Some("Pass transfer_rig=True to automatically bind generated hair/fur strands to the scalp's skeleton.")),
        "cloth_fit" | "cloth_drape" => ("modeling", vec!["cut_mesh", "shell", "rig_transfer_weights", "zone_set", "measure_gap"],
            Some("Guarantees zero clipping via signed-distance collision + PBD gravity drape; pass transfer_rig=True to skin garments automatically.")),
        "decimate" => ("hardsurface", vec!["subdivide_zone", "make_lods", "game_budget", "mesh_diagnose"],
            Some("Pass ratio=0.4 (or target_tris=...) to convert any part live to low-poly while keeping UVs, textures, zones, and skin weights.")),
        "rig_template" => ("rigging", vec!["rig_inspect", "rig_auto_bind", "rig_skin_part", "rig_transfer_weights", "rig_apply_pose_as_rest"],
            Some("Use fit_mode='topology' for non-T-pose characters, then verify every joint with zero parallax via rig_inspect().")),
        "rig_inspect" | "rig_xray" => ("rigging", vec!["rig_template", "rig_add_bone", "rig_transform", "rig_skin_part", "bone_pos"],
            Some("Pass zoom_bone='hand_L' or 'head' for a 4th close-up panel; red rings flag joints protruding outside the mesh.")),
        "rig_apply_pose_as_rest" | "pose_to_rest" => ("rigging", vec!["pose_set", "rig_template", "rig_inspect", "export"],
            Some("Freezes the current posed mesh & skeleton as the new rest pose (e.g. T-pose <-> A-pose) and updates inverse bind matrices.")),
        "rig_add_socket" | "attach_to_socket" | "socket_pos" | "bone_pos" => ("rigging", vec!["rig_add_socket", "attach_to_socket", "socket_pos", "bone_pos", "rig_bind_part", "rig_inspect"],
            Some("Sockets export as named glTF bone child nodes and let you snap props cleanly without manual coordinate math.")),
        "inspect" => ("lighting", vec!["rig_inspect", "ref_compare", "part_compare", "diff", "light_add", "set_environment"],
            Some("Use mode='lookdev_strip' for [UNLIT|NORMAL|STUDIO|DRAMATIC], mode='rig_xray' for 2D ortho rig checks, or region=[x0,y0,x1,y1] for fast 64SPP crops.")),
        "ref_compare" => ("reference", vec!["part_compare", "ref_solve_camera", "fit_2d", "ref_analyze", "inspect"],
            Some("Inspect silhouette_deltas in the JSON response for exact per-height-band mm errors to feed into fit_2d or deform_arap.")),
        "script" | "stage" | "stage_end" | "module_begin" | "module_end" => ("script", vec!["script", "stage", "stage_end", "module_begin", "module_end", "define_material", "set_var", "get_var", "bbox"],
            Some("Split complex models into paths=['00_mats.py','01_body.py',...] and wrap slow phases in if karv.stage('name', key=[...]): ...; karv.stage_end().")),
        "define_material" | "set_material" => ("materials", vec!["define_material", "set_material", "tex_apply", "paint_wear", "inspect"],
            Some("Define reusable materials once with define_material('gold', preset='gold') and pass material='gold' to any part builder.")),
        "import_mesh" | "mesh_diagnose" | "mesh_repair" | "split_islands" | "bake_textures" => ("export", vec!["import_mesh", "mesh_diagnose", "mesh_repair", "split_islands", "bake_textures", "tex_from_part", "export"],
            Some("After import_mesh, run mesh_diagnose -> mesh_repair -> split_islands (if multi-part) or tex_from_part (to edit embedded textures).")),
        "anim_preset" | "anim_ik" | "anim_keyframe" | "anim_get" | "anim_delete_keyframe" | "anim_sheet" | "anim_video" | "anim_diagnose" => ("animation", vec!["anim_preset", "anim_ik", "anim_keyframe", "anim_get", "anim_delete_keyframe", "anim_sheet", "anim_diagnose", "anim_video"],
            Some("Always check anim_sheet + anim_diagnose before rendering anim_video (.mp4/.gif).")),
        _ => {
            // Automatic topic & prefix sibling discovery for every other command
            let topic = if cmd.starts_with("tex_") { "textures" }
                else if cmd.starts_with("rig_") || cmd.starts_with("pose_") { "rigging" }
                else if cmd.starts_with("anim_") || cmd == "turntable" { "animation" }
                else if cmd.starts_with("ref_") || cmd.ends_with("_compare") || cmd == "fit_to_ref" { "reference" }
                else if cmd.starts_with("morph_") { "morphs" }
                else if cmd.starts_with("clay_") { "modeling" }
                else if cmd.starts_with("light_") || cmd == "set_environment" || cmd == "diff" { "lighting" }
                else if matches!(cmd, "boolean" | "bevel" | "shell" | "cut_mesh" | "inset_extrude" | "array" | "subdivide") { "hardsurface" }
                else if matches!(cmd, "sculpt" | "paint_fill" | "displace_detail" | "lattice_init" | "lattice_move" | "handles_init" | "handle_move" | "conform" | "move_verts") { "sculpt" }
                else if matches!(cmd, "uv_transform" | "paint_wear") { "materials" }
                else if matches!(cmd, "set_var" | "get_var" | "vars" | "set_prelude" | "get_prelude") { "script" }
                else { "modeling" };
            let related = match topic {
                "textures" => vec!["tex_new", "tex_expr", "tex_bake_mesh", "tex_bake", "tex_inspect", "tex_apply"],
                "rigging" => vec!["rig_template", "rig_inspect", "rig_auto_bind", "rig_skin_part", "pose_set"],
                "animation" => vec!["anim_preset", "anim_ik", "anim_sheet", "anim_diagnose", "anim_video"],
                "reference" => vec!["ref_set", "ref_calibrate", "ref_solve_camera", "ref_compare", "fit_2d"],
                "morphs" => vec!["morph_save", "morph_set", "morph_list", "snapshot"],
                "hardsurface" => vec!["boolean", "bevel", "shell", "cut_mesh", "inset_extrude", "decimate"],
                "sculpt" => vec!["zone_set", "sculpt", "sculpt_curve", "deform_arap", "subdivide_zone"],
                "materials" => vec!["define_material", "set_material", "uv_unwrap", "tex_apply", "paint_wear"],
                "lighting" => vec!["inspect", "light_add", "set_environment", "diff"],
                "script" => vec!["script", "stage", "module_begin", "define_material", "set_var"],
                _ => vec!["add_part", "loft", "sweep", "body", "align_part", "bbox"],
            };
            (topic, related, None)
        }
    }
}

fn topic_related(topic: &str) -> Vec<&'static str> {
    match topic {
        "workflow" => vec!["script", "modeling", "reference", "inspect"],
        "modeling" => vec!["sculpt", "hardsurface", "materials", "rigging"],
        "hardsurface" => vec!["modeling", "materials", "export"],
        "sculpt" => vec!["modeling", "textures", "morphs", "reference"],
        "materials" => vec!["textures", "lighting", "export"],
        "textures" => vec!["materials", "sculpt", "lighting"],
        "lighting" => vec!["materials", "textures", "animation"],
        "reference" => vec!["sculpt", "modeling", "lighting"],
        "rigging" => vec!["animation", "sculpt", "morphs", "export"],
        "animation" => vec!["rigging", "lighting", "export"],
        "morphs" => vec!["sculpt", "rigging", "export"],
        "export" => vec!["materials", "rigging", "hardsurface"],
        "script" => vec!["workflow", "modeling", "materials"],
        _ => vec!["workflow"],
    }
}

/// Parse string, comma/pipe-delimited string, or JSON array of strings into a deduplicated list.
fn extract_str_list(val: Option<&Value>, split_delims: bool) -> Vec<String> {
    let mut out = Vec::new();
    let Some(v) = val else { return out; };
    let mut push_one = |s: &str| {
        if split_delims && !(s.trim().starts_with('/') && s.trim().ends_with('/')) {
            for part in s.split(|c| c == ',' || c == '|') {
                let t = part.trim();
                if !t.is_empty() && !out.iter().any(|x| x == t) {
                    out.push(t.to_string());
                }
            }
        } else {
            let t = s.trim();
            if !t.is_empty() && !out.iter().any(|x| x == t) {
                out.push(t.to_string());
            }
        }
    };
    match v {
        Value::String(s) => push_one(s),
        Value::Array(arr) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    push_one(s);
                }
            }
        }
        _ => {}
    }
    out
}

/// Execute one smart ranked search (supports `/regex/`, `regex=true`, `*`/`?` globs, `a | b` OR clauses,
/// synonym expansion, relevance ranking, and Levenshtein fuzzy fallback).
fn run_smart_query(
    q_raw: &str,
    force_regex: bool,
    limit: usize,
    smap: &serde_json::Map<String, Value>,
) -> Value {
    let trimmed = q_raw.trim();
    let (is_regex, rx_pat) = if trimmed.len() >= 2 && trimmed.starts_with('/') && trimmed.ends_with('/') {
        (true, &trimmed[1..trimmed.len() - 1])
    } else if force_regex {
        (true, trimmed)
    } else {
        (false, "")
    };

    if is_regex {
        let rx = match compile_mini_regex(rx_pat) {
            Ok(r) => r,
            Err(e) => return json!({ "ok": false, "query": q_raw, "error": format!("invalid regex: {e}") }),
        };
        let mut scored: Vec<(i32, &String, &Value)> = Vec::new();
        let mut query_steps = 0usize;
        // Pass 1: score command names first (tiny strings, never starved by descriptions!)
        let mut name_scores: Vec<(i32, &String, &Value)> = Vec::with_capacity(smap.len());
        for (k, v) in smap {
            let kl = k.to_ascii_lowercase();
            let sc = if mini_regex_is_match(&rx, &kl, &mut query_steps) { 60 } else { 0 };
            name_scores.push((sc, k, v));
        }
        // Pass 2: score descriptions within remaining budget
        for (mut sc, k, v) in name_scores {
            if query_steps <= 400_000 {
                let dl = v.as_str().unwrap_or("").to_ascii_lowercase();
                if mini_regex_is_match(&rx, &dl, &mut query_steps) { sc += 25; }
            }
            if sc > 0 { scored.push((sc, k, v)); }
        }
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        let total = scored.len();
        scored.truncate(limit);
        let mut cmd_hits = serde_json::Map::new();
        let mut ranked_names = Vec::new();
        for (_, k, v) in &scored {
            cmd_hits.insert((*k).clone(), (*v).clone());
            ranked_names.push((*k).clone());
        }
        let mut topic_hits = Vec::new();
        for &(tn, body) in TOPIC_DOCS {
            if query_steps > 400_000 { break; }
            let hay = format!("{} {}", tn.to_ascii_lowercase(), body.to_ascii_lowercase());
            if mini_regex_is_match(&rx, &hay, &mut query_steps) {
                topic_hits.push(tn.to_string());
            }
        }
        return json!({
            "ok": true,
            "query": q_raw,
            "mode": "regex",
            "total_matches": total,
            "ranked_commands": ranked_names,
            "matching_topics": topic_hits,
            "matching_commands": cmd_hits,
        });
    }

    // Split OR clauses on `|` (or `,` when clearly comma-separated keywords)
    let branches: Vec<String> = trimmed
        .split('|')
        .map(|b| b.trim().to_ascii_lowercase())
        .filter(|b| !b.is_empty())
        .collect();

    let mut synonym_cmds: std::collections::BTreeSet<&'static str> = std::collections::BTreeSet::new();
    let mut synonym_topics: std::collections::BTreeSet<&'static str> = std::collections::BTreeSet::new();
    for b in &branches {
        for tok in b.split_whitespace() {
            let clean = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
            for &(syns, scmds, stopics) in SYNONYM_MAP {
                if syns.iter().any(|&s| s == clean || (clean.len() >= 4 && (s.starts_with(clean) || clean.starts_with(s)))) {
                    for &c in scmds { synonym_cmds.insert(c); }
                    for &t in stopics { synonym_topics.insert(t); }
                }
            }
        }
    }

    let mut scored_cmds: Vec<(i32, &String, &Value)> = Vec::new();
    for (k, v) in smap {
        let kl = k.to_ascii_lowercase();
        let dl = v.as_str().unwrap_or("").to_ascii_lowercase();
        let mut best_sc = 0i32;
        for b in &branches {
            let mut sc = 0i32;
            if b.contains('*') || b.contains('?') {
                if glob_match(b, &kl) { sc += 90; }
            }
            if kl == *b { sc += 120; }
            else if kl.starts_with(b.as_str()) { sc += 70; }
            else if kl.contains(b.as_str()) { sc += 45; }
            else if dl.contains(b.as_str()) { sc += 28; }

            let terms: Vec<&str> = b.split_whitespace().collect();
            if !terms.is_empty() {
                let mut matched_terms = 0usize;
                for &t in &terms {
                    let has_wild = t.contains('*') || t.contains('?');
                    if (has_wild && glob_match(t, &kl)) || kl == t {
                        sc += 35;
                        matched_terms += 1;
                    } else if kl.contains(t) {
                        sc += 24;
                        matched_terms += 1;
                    } else if dl.contains(t) {
                        sc += 12;
                        matched_terms += 1;
                    } else if t.len() >= 4 {
                        // Fuzzy word match on command name segments
                        let d = docs_levenshtein(t, &kl);
                        if d <= 2 {
                            sc += 18 - (d as i32 * 5);
                            matched_terms += 1;
                        } else if kl.split('_').any(|seg| seg.len() >= 3 && docs_levenshtein(t, seg) <= 1) {
                            sc += 14;
                            matched_terms += 1;
                        }
                    }
                }
                if matched_terms == terms.len() {
                    sc += 30;
                }
            }
            if sc > best_sc { best_sc = sc; }
        }
        if synonym_cmds.contains(k.as_str()) {
            best_sc += 26;
        }
        if best_sc > 0 {
            scored_cmds.push((best_sc, k, v));
        }
    }
    scored_cmds.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    let total = scored_cmds.len();
    scored_cmds.truncate(limit);

    let mut cmd_hits = serde_json::Map::new();
    let mut ranked_names = Vec::new();
    let mut related_set: Vec<String> = Vec::new();
    let mut tips: Vec<String> = Vec::new();
    for (_, k, v) in &scored_cmds {
        cmd_hits.insert((*k).clone(), (*v).clone());
        ranked_names.push((*k).clone());
        let (_, rels, tip) = command_wiki_meta(k);
        for r in rels {
            if !cmd_hits.contains_key(r) && !related_set.iter().any(|x| x == r) && related_set.len() < 8 {
                related_set.push(r.to_string());
            }
        }
        if let Some(tp) = tip {
            if tips.len() < 3 && !tips.iter().any(|x| x == tp) {
                tips.push(tp.to_string());
            }
        }
    }
    // Remove any related item that ended up in cmd_hits after full loop
    related_set.retain(|r| !cmd_hits.contains_key(r));

    let mut scored_topics: Vec<(i32, &str)> = Vec::new();
    for &(tn, body) in TOPIC_DOCS {
        let bl = body.to_ascii_lowercase();
        let mut sc = 0i32;
        for b in &branches {
            if tn == *b { sc += 100; }
            else if tn.contains(b.as_str()) { sc += 50; }
            let terms: Vec<&str> = b.split_whitespace().collect();
            let mut m = 0usize;
            for &t in &terms {
                if tn.contains(t) { sc += 25; m += 1; }
                else if bl.contains(t) { sc += 10; m += 1; }
            }
            if !terms.is_empty() && m == terms.len() { sc += 20; }
        }
        if synonym_topics.contains(tn) { sc += 25; }
        if sc > 0 { scored_topics.push((sc, tn)); }
    }
    scored_topics.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    let topic_hits: Vec<String> = scored_topics.into_iter().take(5).map(|(_, tn)| tn.to_string()).collect();

    let mut out = json!({
        "ok": true,
        "cmd": "docs",
        "query": q_raw,
        "total_matches": total,
        "ranked_commands": ranked_names,
        "matching_topics": topic_hits,
        "matching_commands": cmd_hits,
        "related_commands": related_set,
        "hint": "Batch multiple lookups in 1 call: docs(cmds=['a','b'], topics=['sculpt'], query='cloth | hair | /tex_.*/')."
    });
    if !tips.is_empty() {
        out["workflow_tips"] = json!(tips);
    }
    out
}

/// Wiki-style batch, ranked, regex/glob, synonym & cross-linked documentation lookup.
/// Supports combining `topic`/`topics`, `cmd`/`cmds`, `query`/`queries`, `regex`, `limit`, and `include_related_schemas` in 1 call!
pub fn query_docs_json(req: &Value) -> Value {
    let schemas = schema_json();
    let smap = schemas.as_object().unwrap();

    let force_regex = req.get("regex").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_rel_schemas = req.get("include_related_schemas")
        .or_else(|| req.get("related"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let limit = req.get("limit").and_then(|v| v.as_u64()).unwrap_or(15).clamp(1, 60) as usize;

    let split_cmds = !force_regex;
    let mut cmds_req = extract_str_list(req.get("cmds").or_else(|| req.get("commands")), split_cmds);
    for c in extract_str_list(req.get("command").or_else(|| req.get("filter")), split_cmds) {
        if !cmds_req.iter().any(|x| x == &c) {
            cmds_req.push(c);
        }
    }
    for c in extract_str_list(req.get("cmd"), split_cmds) {
        if c != "docs" && !cmds_req.iter().any(|x| x == &c) {
            cmds_req.push(c);
        }
    }
    let mut topics_req = extract_str_list(req.get("topics"), true);
    for t in extract_str_list(req.get("topic"), true) {
        if !topics_req.iter().any(|x| x == &t) {
            topics_req.push(t);
        }
    }
    // For queries, do NOT split on `|` (because `|` is OR inside a single smart query!), and cap batch count <= 16
    let mut queries_req = extract_str_list(req.get("queries"), false);
    for q in extract_str_list(req.get("query"), false) {
        if !queries_req.iter().any(|x| x == &q) {
            queries_req.push(q);
        }
    }
    queries_req.truncate(16);
    cmds_req.truncate(40);
    topics_req.truncate(16);

    let is_single_cmd = cmds_req.len() == 1 && topics_req.is_empty() && queries_req.is_empty();
    let is_single_query = queries_req.len() == 1 && cmds_req.is_empty() && topics_req.is_empty();
    let is_single_topic = topics_req.len() == 1 && cmds_req.is_empty() && queries_req.is_empty();

    // ---- Fast path 1: Single command lookup (backwards-compatible shape + wiki cross-links!) ----
    if is_single_cmd {
        let key_raw = cmds_req[0].trim();
        let key_l = key_raw.to_ascii_lowercase();
        let has_wild = key_raw.contains('*') || key_raw.contains('?');
        let is_slash_rx = key_raw.len() >= 2 && key_raw.starts_with('/') && key_raw.ends_with('/');
        if !has_wild && !force_regex && !is_slash_rx {
            if let Some(v) = smap.get(&key_l) {
                let (parent_topic, rel_cmds, tip) = command_wiki_meta(&key_l);
                let rel_filtered: Vec<&str> = rel_cmds.into_iter().filter(|&r| r != key_l && smap.contains_key(r)).collect();
                let mut resp = json!({
                    "ok": true,
                    "cmd": "docs",
                    "command": key_l,
                    "topic": parent_topic,
                    "schema": v,
                    "related_commands": rel_filtered,
                    "related_topics": topic_related(parent_topic),
                });
                if let Some(t) = tip {
                    resp["workflow_tip"] = json!(t);
                }
                if include_rel_schemas {
                    let mut rmap = serde_json::Map::new();
                    for r in &rel_filtered {
                        if let Some(sv) = smap.get(*r) { rmap.insert((*r).to_string(), sv.clone()); }
                    }
                    resp["related_schemas"] = Value::Object(rmap);
                }
                return resp;
            }
        }
        // Fallback: glob / regex / smart fuzzy search for partial or mistyped command!
        let mut res = run_smart_query(key_raw, force_regex, limit, smap);
        let empty_cmds = res.get("matching_commands").and_then(|v| v.as_object()).map(|m| m.is_empty()).unwrap_or(true);
        let empty_topics = res.get("matching_topics").and_then(|v| v.as_array()).map(|a| a.is_empty()).unwrap_or(true);
        if empty_cmds && empty_topics {
            res["ok"] = json!(false);
            res["error"] = json!(format!("unknown command '{key_raw}'"));
        }
        return res;
    }

    // ---- Fast path 2: Single query (ranked + OR + regex + synonyms + related!) ----
    if is_single_query {
        return run_smart_query(&queries_req[0], force_regex, limit, smap);
    }

    // ---- Fast path 3: Single topic or index ----
    if is_single_topic || (cmds_req.is_empty() && topics_req.is_empty() && queries_req.is_empty()) {
        let t = topics_req.first().map(|s| s.as_str()).unwrap_or("index").trim().to_ascii_lowercase();
        if t.is_empty() || t == "index" || t == "list" || t == "topics" {
            let topics: Vec<&str> = TOPIC_DOCS.iter().map(|&(k, _)| k).collect();
            return json!({
                "ok": true,
                "cmd": "docs",
                "topics": topics,
                "command_count": smap.len(),
                "usage": "Batch multiple lookups in ONE call: docs(topics=['sculpt','rigging'], cmds=['uv_unwrap','rig_inspect'], query='cloth | hair | /tex_.*/', regex=false, include_related_schemas=false)."
            });
        }
        for &(tn, body) in TOPIC_DOCS {
            if tn == t {
                return json!({
                    "ok": true,
                    "cmd": "docs",
                    "topic": tn,
                    "doc": body,
                    "related_topics": topic_related(tn),
                });
            }
        }
        if let Some(v) = smap.get(&t) {
            let (parent_topic, rel_cmds, tip) = command_wiki_meta(&t);
            let rel_filtered: Vec<&str> = rel_cmds.into_iter().filter(|&r| r != t && smap.contains_key(r)).collect();
            let mut resp = json!({
                "ok": true,
                "cmd": "docs",
                "command": t,
                "topic": parent_topic,
                "schema": v,
                "related_commands": rel_filtered,
            });
            if let Some(tp) = tip { resp["workflow_tip"] = json!(tp); }
            return resp;
        }
        let topics: Vec<&str> = TOPIC_DOCS.iter().map(|&(k, _)| k).collect();
        return json!({ "ok": false, "error": format!("unknown topic '{t}'"), "available_topics": topics });
    }

    // ---- Batch Wiki Mode: multiple cmds, multiple topics, and/or multiple queries in ONE call! ----
    let mut resolved_cmds = serde_json::Map::new();
    let mut unknown_cmds: Vec<String> = Vec::new();
    let mut related_cmds: Vec<String> = Vec::new();
    let mut related_topics: Vec<String> = Vec::new();
    let mut tips: Vec<String> = Vec::new();

    for c_raw in &cmds_req {
        let c = c_raw.trim();
        let cl = c.to_ascii_lowercase();
        let is_slash_rx = c.len() >= 2 && c.starts_with('/') && c.ends_with('/');
        if force_regex || is_slash_rx {
            let pat = if is_slash_rx { &c[1..c.len() - 1] } else { c };
            match compile_mini_regex(pat) {
                Ok(rx) => {
                    let mut steps = 0usize;
                    let mut matched = false;
                    for (k, v) in smap {
                        if mini_regex_is_match(&rx, &k.to_ascii_lowercase(), &mut steps) {
                            resolved_cmds.insert(k.clone(), v.clone());
                            matched = true;
                        }
                    }
                    if !matched { unknown_cmds.push(c.to_string()); }
                }
                Err(e) => unknown_cmds.push(format!("{c} (invalid regex: {e})")),
            }
        } else if c.contains('*') || c.contains('?') {
            let mut matched = false;
            for (k, v) in smap {
                if glob_match(&cl, &k.to_ascii_lowercase()) {
                    resolved_cmds.insert(k.clone(), v.clone());
                    matched = true;
                }
            }
            if !matched { unknown_cmds.push(c.to_string()); }
        } else if let Some(v) = smap.get(&cl) {
            resolved_cmds.insert(cl.clone(), v.clone());
            let (pt, rels, tip) = command_wiki_meta(&cl);
            if !related_topics.iter().any(|x| x == pt) { related_topics.push(pt.to_string()); }
            for r in rels {
                if !related_cmds.iter().any(|x| x == r) && smap.contains_key(r) { related_cmds.push(r.to_string()); }
            }
            if let Some(tp) = tip {
                if tips.len() < 5 && !tips.iter().any(|x| x == tp) { tips.push(tp.to_string()); }
            }
        } else {
            // Try fuzzy closest suggestion for unknown command
            let best = smap.keys()
                .map(|k| (docs_levenshtein(&cl, &k.to_ascii_lowercase()), k))
                .filter(|(d, _)| *d <= 2)
                .min_by_key(|(d, _)| *d);
            if let Some((_, sug)) = best {
                unknown_cmds.push(format!("{c} (did you mean '{sug}'?)"));
                if !related_cmds.iter().any(|x| x == sug) { related_cmds.push(sug.clone()); }
            } else {
                unknown_cmds.push(c.to_string());
            }
        }
    }

    let mut resolved_topics = serde_json::Map::new();
    let mut unknown_topics: Vec<String> = Vec::new();
    for t_raw in &topics_req {
        let tl = t_raw.trim().to_ascii_lowercase();
        if tl == "index" || tl == "list" {
            let topics: Vec<&str> = TOPIC_DOCS.iter().map(|&(k, _)| k).collect();
            resolved_topics.insert("index".into(), json!(topics));
        } else if let Some(&(_, body)) = TOPIC_DOCS.iter().find(|&&(tn, _)| tn == tl) {
            resolved_topics.insert(tl.clone(), json!(body));
            for rt in topic_related(&tl) {
                if !related_topics.iter().any(|x| x == rt) { related_topics.push(rt.to_string()); }
            }
        } else if let Some(v) = smap.get(&tl) {
            resolved_cmds.insert(tl, v.clone());
        } else {
            unknown_topics.push(t_raw.clone());
        }
    }

    let mut query_results = Vec::new();
    for q in &queries_req {
        let qr = run_smart_query(q, force_regex, limit, smap);
        if let Some(rc) = qr.get("related_commands").and_then(|v| v.as_array()) {
            for item in rc {
                if let Some(s) = item.as_str() {
                    if !related_cmds.iter().any(|x| x == s) && related_cmds.len() < 12 {
                        related_cmds.push(s.to_string());
                    }
                }
            }
        }
        query_results.push(qr);
    }

    related_cmds.retain(|r| !resolved_cmds.contains_key(r));
    related_cmds.truncate(12);
    related_topics.retain(|t| !resolved_topics.contains_key(t));

    let mut out = json!({
        "ok": true,
        "cmd": "docs",
        "batch": true,
    });
    if !resolved_cmds.is_empty() { out["commands"] = Value::Object(resolved_cmds); }
    if !resolved_topics.is_empty() { out["topics"] = Value::Object(resolved_topics); }
    if !query_results.is_empty() { out["queries"] = Value::Array(query_results); }
    if !related_cmds.is_empty() { out["related_commands"] = json!(related_cmds); }
    if !related_topics.is_empty() { out["related_topics"] = json!(related_topics); }
    if !tips.is_empty() { out["workflow_tips"] = json!(tips); }
    if include_rel_schemas && !related_cmds.is_empty() {
        let mut rmap = serde_json::Map::new();
        for r in &related_cmds {
            if let Some(sv) = smap.get(r) { rmap.insert(r.clone(), sv.clone()); }
        }
        out["related_schemas"] = Value::Object(rmap);
    }
    if !unknown_cmds.is_empty() { out["unknown_commands"] = json!(unknown_cmds); }
    if !unknown_topics.is_empty() { out["unknown_topics"] = json!(unknown_topics); }
    out
}

/// Progressive-disclosure documentation lookup & search (backwards-compatible wrapper over `query_docs_json`).
pub fn query_docs(topic: Option<&str>, query: Option<&str>, cmd: Option<&str>) -> Value {
    let mut obj = serde_json::Map::new();
    if let Some(t) = topic.filter(|s| !s.is_empty()) { obj.insert("topic".into(), json!(t)); }
    if let Some(q) = query.filter(|s| !s.is_empty()) { obj.insert("query".into(), json!(q)); }
    if let Some(c) = cmd.filter(|s| !s.is_empty()) { obj.insert("command".into(), json!(c)); }
    query_docs_json(&Value::Object(obj))
}

pub fn schema_json() -> Value {
    let entries: &[(&str, &str)] = &[
        ("docs", "topic?|topics[]?, cmd?|cmds[]?(supports globs like 'rig_*' or comma/pipe lists), query?|queries[]?(supports OR '|', /regex/, globs, synonyms & fuzzy), regex(false), limit(15), include_related_schemas(false) -> batch wiki-style docs, ranked search & related workflow suggestions in 1 call"),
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
        ("uv_unwrap", "part|parts[]|group|'all', mode('head_cyl'|'face'|'lscm'|'conformal'|'zone_atlas'|'zones'|'atlas'|'world_box'|'slope'|'roof'|'box'|'planar'|'planar_x'|'planar_y'|'planar_z'|'cylindrical'|'spherical'), tile_size(1.0), uv_scale[su,sv]|scale(1.0), uv_offset[ou,ov], uv_rotate_deg(0), flip_u(false), flip_v(false) -> seam-split zero-smear TEXCOORD_0"),
        ("uv_transform", "part|parts[]|group|'all', uv_scale[su,sv]|scale, uv_offset[ou,ov], uv_rotate_deg, flip_u, flip_v -> transforms existing UVs in place"),
        ("define_material", "name, preset?, color?, metallic?, roughness?, clearcoat?, subsurface?, subsurface_color?, anisotropy?, sheen?, opacity?, ior?, emissive?, emissive_strength?, bump_type?, double_sided? -> saves named reusable material in scene library (referenced via material='name' on any part builder)"),
        ("set_group", "part|parts[], group -> assigns part(s) to a group"),
        ("set_var", "name, value -> persists JSON variable in scene.vars across multi-script runs"),
        ("get_var", "name, default? -> reads scene.vars[name]"),
        ("vars", "no args -> returns full scene.vars map"),
        ("stage", "name, key|deps? -> SHA-256 stage checkpoint cache; returns true if stage must execute, false if restored instantly from cache (pair with stage_end)"),
        ("stage_end", "name? -> commits current scene & texture canvases to stage cache for active stage()"),
        ("module_begin", "name, group? -> begins tracking part ownership for a script module (auto-groups new parts)"),
        ("module_end", "name?, group?, auto_bind(false) -> prunes stale/renamed parts from prior module runs"),
        ("bbox", "part?|parts[]?|group? -> exact min, max, size, center, ground_y"),
        ("part_info", "part -> bbox, verts, tris, group, material, uv_recipe, zones, bone/skin stats, morphs, locked, approved"),
        ("bone_pos", "bone, posed(true) -> exact world head, tail, length, parent"),
        ("socket_pos", "socket, posed(true) -> exact world pos, bone, rot_deg"),
        ("attach_to_socket", "part|parts[]|group, socket, offset[dx,dy,dz]?, rot_deg?, bind(true) -> snaps & binds part to named rig socket"),
        ("surface_point", "part, point[x,y,z]? | (ray_from+ray_dir) -> exact closest/raycast surface pos, normal, dist"),
        ("zone_set", "part, zone, mode('replace'|'add'|'remove'|'clear'), verts[]? | (box_min+box_max) | (center+radius) | x_range/y_range/z_range, sym('x'|'y'|'z')? -> defines semantic mesh zone for masked sculpting, local subdiv, zone UV packing & 2D texture masks"),
        ("zone_from_bones", "part, min_weight(0.25), clear_existing(false) -> auto-populates semantic mesh zones from existing skin weights"),
        ("zone_list", "part -> lists semantic zones with vertex counts and bboxes on part"),
        ("sculpt_curve", "part, points[[x,y,z],...], mode('crease_clean'|'tuck_inward'|'muscle_ridge'|'flatten_plane'), width_m(0.015), depth_m(0.005), snap_to_surface(true), taper_ends(true), samples(48), pinch(0.2), sym('x'|'y'|'z')?, mask_zone?, mask_feather(2; ring hops) -> smooth curve-driven creases, tucks, muscle ridges & planar bridges"),
        ("deform_arap", "part, handles[{pos, target|delta, rot_deg?, radius?, fixed?}], iterations(6; 1..20), rigidity(0.85), sym('x'|'y'|'z')?, mask_zone?, mask_feather(2) -> Sorkine-Alexa volume-preserving ARAP deformation (pass fixed:true on anchor handles)"),
        ("subdivide_zone", "part, zone|zones[]? | (box_min+box_max) | (center+radius), levels(1; 1..2), smooth(true) -> crack-free Red-Green local subdivision (zero T-junctions) concentrating detail on faces/hands/ornaments"),
        ("fit_2d", "part, landmarks:{name:{src?, front?:[x,y], side?:[z,y]}}?, front_silhouette[[x,y],...]?, side_silhouette[[z,y],...]?, preserve_details(0.85), strength(1.0), sym('x'|'y'|'z')?, mask_zone?, mask_feather(2) -> Multi-Quadric RBF 2D front+side silhouette/landmark reshaping"),
        ("tex_displace", "part, canvas, channel('height'|'vector_disp'), strength_m(0.005), mid_level(0.5), adaptive_subdiv(false), max_levels(1..2), grad_threshold(0.08), mask_zone?, mask_feather(2) -> real 2D-to-3D geometric vertex displacement from TexCanvas"),
        ("inflate_2d_shape", "name, mask_canvas? | points[[x,y],...]?, size[w,h]|width+height, thickness_m(0.02), profile('pillow'|'lenticular'|'flat_bevel'), res(48), relief_m(0.008), bend_curve[[x,y,z],...]?, color?, flat(false), group?, material? -> turns 2D silhouette/mask into watertight 3D sculpted volume via exact 2D EDT"),
        ("hair_groom", "name, scalp_part, scalp_zone?, guides[{points:[[x,y,z],...], width?, clump?, layers?, curl?}], card_count(96), style('cards'|'tubes'), segments(10), gravity(0.25), flyaways(0.12), seed(7), root_color?, tip_color?, texture_canvas?, group?, material?, transfer_rig(false) -> roots & interpolates dense multi-layer hair/fur cards or tubes onto any mesh (alias: fur_groom)"),
        ("cloth_fit", "part, target|targets[], offset_mm(3.5), stiffness(0.5), drape_steps(24), gravity(0.008), pin_zone?, pin_top_pct(0.12), transfer_rig(false) -> zero-clipping garment fit via signed-distance collision + PBD gravity drape (alias: cloth_drape)"),
        ("tex_from_part", "name, part, tile(false) -> recovers embedded scene textures from a part back into an editable 6-channel PBR canvas"),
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
        ("tex_bake_mesh", "name, part|parts[]|group, ao_rays(24), ao_dist?, self_only(false), write_ao(true), curvature_channel?, gradient_channel?, bake_thickness(false), thickness_dist?, thickness_channel?, padding(8), curvature_contrast(1.0), seed(1) -> bakes 3D raytraced AO, welded mesh curvature (curv), vertical gradient (grad_y), and raytraced subsurface thickness (thick) into UV space for smart materials"),
        ("tex_project", "name, decal, part|parts[]|group, view('front'|'back'|'left'|'right'|'top'|'bottom') | dir[x,y,z], origin[x,y,z]?, up[x,y,z]?, width?|height?|size?, max_angle_deg(75), opacity(1.0), blend('replace'), mirror_x(false), project_height?, project_rough?, project_metallic?, project_emissive?, padding(4) -> stamps 2D decal canvas orthographically onto 3D mesh UVs with optional X-mirroring, grazing fade & UV-gutter padding"),
        ("tex_project_multiview", "name, part|parts[]|group, views[{decal, view|dir, origin?, width?, height?}], blend_power(3.0), opacity(1.0), padding(4) -> projects and blends multiple directional 2D canvases seamlessly into UV space by (dot(N,V))^p"),
        ("tex_zone_mask", "name, part, zone|zones[], mask_name?, feather(0.0), blur_px(0), padding(4), channel? -> bakes semantic mesh zone into soft UV mask accessible in tex_expr as zone('name') / zmask"),
        ("tex_inspect", "name, view('sheet'|'lit'|'albedo'|'normal'|'height'|'rough'|'metallic'|'ao'|'emissive'), tile_2x2(true), light('sun'|'torch'|'moon'|'magic'), light_pos[0.35,0.28,0.28], spec(0.38), normal_strength?, size(384), out? -> 4-panel diagnostic PNG + seam_error"),
        ("tex_apply", "name, part|parts[]|group, normal_scale(1.0), roughness_scale|roughness(1.0; MULTIPLIER on canvas ORM roughness map — leave 1.0 to use painted roughness directly!), metallic_scale|metallic(1.0; MULTIPLIER on ORM metallic map), emissive_strength(1.2), alpha_mode?, tint?, keep_vertex_color(false), uv_mode?, tile_size(1.0), uv_scale?, uv_offset?, uv_rotate_deg?, flip_u?, flip_v?, render? -> binds PBR texture set to 3D mesh(es)"),
        ("tex_export", "name, dir?+prefix?+maps[]? | path+map?, size?, normal_format('opengl'|'directx')? -> exports standalone PNGs (albedo, normal, roughness, height, metallic, ao, orm, emissive)"),
        ("tex_uv_guide", "part, background('none'|'ao'|'curv'|'thickness'|'albedo'|'zones'), canvas?, show_zones(true), size(512), out? -> renders photographic UV mold guide (optional AO/curvature/thickness/albedo/zones backdrop + UV wireframe + zone labels)"),
        ("tex_fbm", "u, v, freq(4), octaves(4), seed(1) -> periodic tileable FBM value in [0..1]"),
        ("tex_voronoi", "u, v, freq(6), jitter(0.9), seed(1) -> {dist, edge, cell}"),
        ("paint_wear", "part|'all', cavity_color('#100d0d'), cavity_strength(0.38), edge_color('#d1d6db'), edge_strength(0.28) -> curvature edge-wear & crevice grime"),
        ("displace_detail", "part, detail_type(skin_pores|fabric_weave|leather_grain|wood_grain|brushed_metal|concrete|rock|carbon_fiber|asphalt|brick|water_ripples|scales), scale(12.0), strength(0.012), seed(1)"),
        ("place_on", "part, target, point[x,y,z]? | (ray_from[x,y,z]+ray_dir[x,y,z]), align_normal(true), up_axis('y'|'-y'|'z'|'-z'|'x'|'-x'), sink(0.0), offset(0.0), scale(1.0), spin_deg(0.0)"),
        ("scatter_on", "part(template), target, prefix?(auto '{part}_scattered' when merge=true), count(12; <=2000 when merge=true else <=500), merge(false), seed(1), min_dist(0.05), scale_range[0.85,1.15], yaw_jitter_deg(180), pitch_range[0,0], roll_range[0,0], align_normal(true), up_axis('y'|'-y'|'z'|'-z'|'x'|'-x'), up_blend(0.0), normal_min_y(0.35), normal_max_y(1.0), y_range[min,max]?, tint_colors[]?, color_jitter(0.0), sink(0.0), offset(0.0), group?"),
        ("morph_save", "part, name, target_part? | base_snapshot?, restore_base(true) -> stores named blendshape delta"),
        ("morph_set", "part, name+weight(typical 0..1; overshoot/negative allowed) OR weights:{'name':w}"),
        ("morph_list", "part -> morph target names and current weights"),
        ("rig_template", "preset('humanoid'|'chibi'|'biped'|'quadruped'|'humanoid_fingers'|'chibi_fingers'), auto_fit(true), fit_mode('auto'|'bbox'|'topology'), fingers(false), floor_y?, preserve_custom(true), keep_sockets(true) -> creates skeleton fitted to primary body cluster (topology mode handles arbitrary poses via geodesic BFS)"),
        ("rig_apply_pose_as_rest", "no args -> bakes current posed mesh & skeleton as the new rest pose and clears active_pose (alias: pose_to_rest)"),
        ("rig_inspect", "width(1280), height(720), zoom_bone? | zoom_part?, labels(true), out? -> 2D Orthographic X-Ray Rig Sheet [FRONT X/Y | RIGHT SIDE Z/Y | TOP X/Z] + cm grid + red badges on protruding joints + per-joint coordinates & surface_dist_mm JSON (alias: rig_xray)"),
        ("anim_get", "clip, bone?, time_min?, time_max? -> inspects keyframes in clip"),
        ("anim_delete_keyframe", "clip, bone?, time? | (time_min+time_max) -> deletes matching keyframes from clip"),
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
        ("decimate", "part, target_tris(200) | ratio(0.02..0.99) -> QEM simplification preserving UVs, textures, zones & skin weights (proportional ratio makes live low-poly editing effortless)"),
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
        ("inspect", "out?, sheet, view(hero|front|back|left|right|top|angle|ref), use_ref_camera(false), yaw?, pitch?, fov_deg?, target?, dist?, region|crop[x0,y0,x1,y1]?(fast sub-frame crop at full-frame camera density, normalized 0..1 or px), zoom_part, zoom_bone, zoom_box[6], only_part|only, parts[], exclude_groups[], exclude_parts[], mode(shaded|toon|studio|pathtrace|unlit|lookdev_strip|rig_xray|clay|flat|wire|normal|uv|depth|zones|diff), lighting(studio|daylight|miami|sunset|night_neon|dramatic), samples(32), bounces(5), denoise(true), exposure?, aperture?, focus_dist?, ao_rays(4..32), skeleton(false), wire, bbox, grid, rulers, handles, lattice, faces, verts, ssaa, width(<=4096 w/ out, <=2048 inline), height, verbose(false)"),
        ("diff", "snapshot?|baseline?, out?, width, height -> before/after displacement heatmap vs last op or named snapshot"),
        ("batch", "commands[], atomic(true), render?, sheet?, mode?, out?"),
        ("script", "code? | path? | paths[]?, params{}, rollback(true), no_prelude(false), render?, out? (isolated Python 3 sandbox; `import karv`; local imports + karv.include() + karv.stage() cache + karv.module_begin/end(); 512MB, 250k calls, 120s)"),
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
