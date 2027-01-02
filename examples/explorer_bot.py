"""Karv showcase script: stylized PBR sci-fi explorer robot with Script-First architecture.

Demonstrates maintainable Script-First Karv idioms:
  - Parameterized `karv.params` (override via `karv_script(path=..., params={...})`)
  - Reusable named materials (`define_material` + `material="..."`)
  - Stage checkpoint caching (`karv.stage(...)` / `karv.stage_end()`) & module ownership (`module_begin`/`module_end`)
  - Exact parametric queries & snapping (`bbox`, `align_part`, `rig_add_socket`, `attach_to_socket`)
  - 20-bone mechanical rig, animations & automated QA diagnostics

Run directly with zero external Python installation:
    karv run examples/explorer_bot.py --local
"""
import math
import karv

# Customizable parameters (override via karv_script(path=..., params={...}))
P = karv.params
SCALE = float(P.get("scale", 1.0))
ACCENT = str(P.get("accent", "#00e5ff"))
ARMOR = str(P.get("armor", "#f7fafc"))
GOLD = str(P.get("gold", "#d69e2e"))

def ellipse_ring(y, rx, rz, segs=24):
    return [
        [rx * math.cos(2.0 * math.pi * i / segs), y, rz * math.sin(2.0 * math.pi * i / segs)]
        for i in range(segs)
    ]

karv.new(name="explorer_bot")

if karv.stage("materials", key=[SCALE, ACCENT, ARMOR, GOLD]):
    karv.set_var("scale", SCALE)
    karv.define_material("pedestal_rock", preset="rock", roughness=0.55)
    karv.define_material("cyan_glow", preset="emissive", emissive_strength=2.4)
    karv.define_material("dark_metal", preset="metal", roughness=0.30)
    karv.define_material("white_armor", preset="car_paint", roughness=0.14)
    karv.define_material("gold_trim", preset="gold")
    karv.define_material("visor_glass", preset="glass", roughness=0.04)
    karv.stage_end()

if karv.stage("base_and_legs", key=[SCALE, ACCENT, ARMOR, GOLD]):
    karv.module_begin("base_and_legs")
    karv.add_part(name="pedestal", kind="cylinder", group="base", material="pedestal_rock",
                  pos=[0, 0.04, 0], radius=0.58, height=0.08, sides=36, flat=False, color="#4a5568")
    karv.add_part(name="base_ring", kind="torus", group="base", material="cyan_glow",
                  pos=[0, 0.08, 0], major=0.54, minor=0.016, sides=36, flat=False, color=ACCENT)

    for side, s in [("L", 1.0), ("R", -1.0)]:
        karv.add_part(name=f"boot_{side}", kind="box", group="boots", material="dark_metal",
                      pos=[s * 0.16, 0.14, 0.04], size=[0.18, 0.12, 0.28], bevel=0.025, color="#1a202c")
        karv.align_part(part=f"boot_{side}", target="pedestal", my="bottom", to="top", axes="y")
        karv.add_part(name=f"lower_leg_{side}", kind="cylinder", group="legs", material="white_armor",
                      pos=[s * 0.16, 0.40, 0], radius=0.072, height=0.40, sides=24, flat=False, color="#edf2f7")
        karv.add_part(name=f"knee_{side}", kind="icosphere", group="legs", material="gold_trim",
                      pos=[s * 0.16, 0.62, 0.01], radius=0.082, subdiv=3, flat=False, color=GOLD)
        karv.add_part(name=f"upper_leg_{side}", kind="cylinder", group="legs", material="dark_metal",
                      pos=[s * 0.16, 0.78, 0], radius=0.085, height=0.30, sides=24, flat=False, color="#1e293b")
    karv.module_end()
    karv.stage_end()

if karv.stage("torso_arms_head", key=[SCALE, ACCENT, ARMOR, GOLD]):
    karv.module_begin("torso_arms_head")
    karv.add_part(name="pelvis", kind="box", group="torso", material="dark_metal",
                  pos=[0, 0.96, 0], size=[0.42, 0.16, 0.26], bevel=0.02, color="#1e293b")

    karv.add_part(
        name="torso_chest", kind="loft", group="torso", material="white_armor",
        rings=[
            ellipse_ring(1.04, 0.19, 0.13),
            ellipse_ring(1.24, 0.26, 0.18),
            ellipse_ring(1.42, 0.28, 0.17),
            ellipse_ring(1.49, 0.18, 0.13),
        ],
        flat=False, color=ARMOR,
    )
    chest_box = karv.bbox("torso_chest")
    core_z = chest_box["max"][2]
    karv.add_part(name="core_ring", kind="torus", group="torso", material="gold_trim",
                  pos=[0, 1.26, core_z], major=0.082, minor=0.018, rot=[90, 0, 0], sides=28, flat=False, color=GOLD)
    karv.add_part(name="core_glow", kind="icosphere", group="torso", material="cyan_glow",
                  pos=[0, 1.26, core_z - 0.005], radius=0.068, scale=[1.0, 1.0, 0.45], subdiv=3, flat=False, color=ACCENT)

    for side, s in [("L", 1.0), ("R", -1.0)]:
        karv.add_part(name=f"shoulder_{side}", kind="icosphere", group="arms", material="gold_trim",
                      pos=[s * 0.31, 1.38, 0], radius=0.095, subdiv=3, flat=False, color=GOLD)
        karv.add_part(name=f"upper_arm_{side}", kind="cylinder", group="arms", material="dark_metal",
                      pos=[s * 0.39, 1.28, 0], radius=0.056, height=0.22, rot=[0, 0, s * 38], sides=20, flat=False, color="#1e293b")
        karv.add_part(name=f"lower_arm_{side}", kind="cylinder", group="arms", material="white_armor",
                      pos=[s * 0.53, 1.10, 0], radius=0.062, height=0.23, rot=[0, 0, s * 38], sides=20, flat=False, color="#edf2f7")
        karv.add_part(name=f"hand_{side}", kind="box", group="arms", material="dark_metal",
                      pos=[s * 0.62, 0.99, 0], size=[0.095, 0.09, 0.095], bevel=0.018, color="#1a202c")

    karv.add_part(name="neck", kind="cylinder", group="head", material="dark_metal",
                  pos=[0, 1.52, 0], radius=0.075, height=0.10, sides=20, flat=False, color="#1e293b")
    karv.add_part(name="head_shell", kind="icosphere", group="head", material="white_armor",
                  pos=[0, 1.72, 0], radius=0.22, scale=[1.05, 0.88, 0.92], subdiv=3, flat=False, color=ARMOR)
    karv.add_part(name="visor_back", kind="icosphere", group="head", material="dark_metal",
                  pos=[0, 1.72, 0.145], radius=0.175, scale=[1.0, 0.48, 0.34], subdiv=3, flat=False, color="#0f172a")
    karv.add_part(name="visor_glass", kind="icosphere", group="head", material="visor_glass",
                  pos=[0, 1.72, 0.165], radius=0.18, scale=[1.0, 0.50, 0.32], subdiv=3, flat=False, color="#7dd3fc")

    for side, s in [("L", 1.0), ("R", -1.0)]:
        karv.add_part(name=f"eye_{side}", kind="icosphere", group="head", material="cyan_glow",
                      pos=[s * 0.075, 1.73, 0.205], radius=0.032, scale=[0.95, 1.25, 0.45], subdiv=2, flat=False, color=ACCENT)
        karv.add_part(name=f"ear_{side}", kind="cylinder", group="head", material="gold_trim",
                      pos=[s * 0.23, 1.72, 0], radius=0.058, height=0.055, rot=[0, 0, 90], sides=24, flat=False, color=GOLD)
        karv.add_part(name=f"antenna_{side}", kind="cylinder", group="head", material="gold_trim",
                      pos=[s * 0.17, 1.97, -0.02], radius=0.009, height=0.26, rot=[0, 0, -s * 20], sides=12, flat=False, color=GOLD)
    karv.module_end()
    karv.stage_end()

if karv.stage("rig_and_anim", key=[SCALE]):
    karv.rig_add_bone(name="root",  head=[0.0, 0.08, 0.0], tail=[0.0, 0.96, 0.0])
    karv.rig_add_bone(name="hips",  parent="root",  head=[0.0, 0.96, 0.0], tail=[0.0, 1.08, 0.0])
    karv.rig_add_bone(name="spine", parent="hips",  head=[0.0, 1.08, 0.0], tail=[0.0, 1.24, 0.0])
    karv.rig_add_bone(name="chest", parent="spine", head=[0.0, 1.24, 0.0], tail=[0.0, 1.46, 0.0])
    karv.rig_add_bone(name="neck",  parent="chest", head=[0.0, 1.46, 0.0], tail=[0.0, 1.56, 0.0])
    karv.rig_add_bone(name="head",  parent="neck",  head=[0.0, 1.56, 0.0], tail=[0.0, 1.92, 0.0])

    for side, s in [("L", 1.0), ("R", -1.0)]:
        karv.rig_add_bone(name=f"shoulder_{side}",  parent="chest",             head=[0.0, 1.38, 0.0],    tail=[s * 0.31, 1.38, 0.0])
        karv.rig_add_bone(name=f"upper_arm_{side}", parent=f"shoulder_{side}",  head=[s * 0.31, 1.38, 0.0], tail=[s * 0.46, 1.19, 0.0])
        karv.rig_add_bone(name=f"lower_arm_{side}", parent=f"upper_arm_{side}", head=[s * 0.46, 1.19, 0.0], tail=[s * 0.60, 1.01, 0.0])
        karv.rig_add_bone(name=f"hand_{side}",      parent=f"lower_arm_{side}", head=[s * 0.60, 1.01, 0.0], tail=[s * 0.68, 0.92, 0.0])
        karv.rig_add_bone(name=f"upper_leg_{side}", parent="hips",              head=[s * 0.16, 0.94, 0.0], tail=[s * 0.16, 0.62, 0.0])
        karv.rig_add_bone(name=f"lower_leg_{side}", parent=f"upper_leg_{side}", head=[s * 0.16, 0.62, 0.0], tail=[s * 0.16, 0.22, 0.0])
        karv.rig_add_bone(name=f"foot_{side}",      parent=f"lower_leg_{side}", head=[s * 0.16, 0.22, 0.0], tail=[s * 0.16, 0.11, 0.20])

    # Named equipment socket + scanner beacon attached parametrically
    karv.rig_add_socket(name="beacon_mount", bone="chest", pos=[0.0, 1.48, -0.17])
    karv.add_part(name="scanner_pod", kind="cylinder", group="props", material="gold_trim",
                  radius=0.04, height=0.14, sides=16, flat=False, color=GOLD)
    karv.attach_to_socket(part="scanner_pod", socket="beacon_mount", offset=[0, 0.05, 0])

    karv.rig_auto_bind(mode="rigid")
    karv.rig_bind_part(part="shoulder_L", bone="upper_arm_L")
    karv.rig_bind_part(part="shoulder_R", bone="upper_arm_R")

    karv.anim_preset(preset="wave", name="wave", duration=1.4)
    karv.anim_preset(preset="walk", name="walk", duration=1.0)
    karv.stage_end()

diag = karv.anim_diagnose(clip="wave")
print("wave_pass:", diag["pass"], "warnings:", diag["warning_count"], "errors:", diag["error_count"])
