#!/usr/bin/env python3
"""Self-contained end-to-end integration tests for Karv (CLI + MCP + Python sandbox + exports)."""
import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile


def run_mcp(exe: str, calls: list[tuple[str, dict]], projects_dir: str) -> list[dict]:
    reqs = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "karv-ci", "version": "1.0.0"},
            },
        },
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    for idx, (tool, args) in enumerate(calls, start=3):
        reqs.append(
            {
                "jsonrpc": "2.0",
                "id": idx,
                "method": "tools/call",
                "params": {"name": tool, "arguments": args},
            }
        )
    proc = subprocess.run(
        [exe, "mcp", "--projects-dir", projects_dir],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"karv mcp exited {proc.returncode}:\n{proc.stderr}"
    lines = [json.loads(l) for l in proc.stdout.splitlines() if l.strip()]
    return lines


def parse_tool_json(resp: dict) -> dict:
    assert "result" in resp, f"MCP error: {resp}"
    res = resp["result"]
    assert not res.get("isError"), f"Tool error: {res}"
    text = res["content"][0]["text"]
    return json.loads(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="Path to karv executable")
    args = ap.parse_args()
    exe = os.path.abspath(args.bin)

    # 1. CLI version & bench
    v = subprocess.run([exe, "--version"], text=True, capture_output=True, check=True)
    assert "karv" in v.stdout.lower(), f"unexpected version: {v.stdout}"
    b = subprocess.run([exe, "bench"], text=True, capture_output=True, check=True)
    bench = json.loads(b.stdout)
    assert bench.get("ok") is True and bench["total_ms"] > 0, f"bench failed: {bench}"
    print(f"[PASS] CLI --version ({v.stdout.strip()}) & bench ({bench['total_ms']} ms)")

    with tempfile.TemporaryDirectory(prefix="karv_test_") as tmp:
        # 2. MCP tools discovery + full modeling/hard-surface/sculpt/clay/PBR/rig/anim/export pipeline
        script_code = """
import karv

karv.new(name="ci_hero")

# Hard-surface boolean + bevel + shell
karv.add_part(name="block_a", kind="box", group="props", pos=[2.0, 0.25, 0], size=[0.4, 0.4, 0.4])
karv.add_part(name="cyl_b",   kind="cylinder", group="props", pos=[2.0, 0.25, 0], radius=0.12, height=0.6)
karv.boolean(a="block_a", b="cyl_b", op="subtract", to="holed_block", res=32)
karv.bevel(part="holed_block", width=0.015, segments=1)

# SDF clay metaball + build
karv.clay_init(part="clay_blob")
karv.clay_add(part="clay_blob", shape="sphere", pos=[2.0, 0.75, 0], radius=0.14)
karv.clay_add(part="clay_blob", shape="sphere", pos=[2.12, 0.75, 0], radius=0.11, blend=0.06)
karv.clay_build(part="clay_blob", res=28, decimate_tris=800)

# Sculpt brush + morph target
karv.add_part(name="sculpt_orb", kind="icosphere", group="props", pos=[-2.0, 0.3, 0], radius=0.18, subdiv=2)
karv.snapshot(name="orb_base")
karv.sculpt(part="sculpt_orb", brush="inflate", pos=[-2.0, 0.48, 0], radius=0.12, strength=0.04)
karv.morph_save(part="sculpt_orb", name="puffed", base_snapshot="orb_base")

# Character with torso core_ring (must NOT bind to hand!) + real fingers
karv.add_part(name="pelvis",       kind="box",      group="torso", pos=[0, 0.96, 0],  size=[0.30, 0.14, 0.22])
karv.add_part(name="torso_chest",  kind="box",      group="torso", pos=[0, 1.24, 0],  size=[0.38, 0.40, 0.24])
karv.add_part(name="core_ring",    kind="torus",    group="torso", pos=[0, 1.26, 0.14], major=0.07, minor=0.015, rot=[90, 0, 0])
karv.add_part(name="middle_badge", kind="box",      group="",      pos=[0, 1.18, 0.14], size=[0.06, 0.06, 0.02])
karv.add_part(name="head",         kind="icosphere",group="head",  pos=[0, 1.62, 0],  radius=0.14, subdiv=2)
karv.set_material(part="torso_chest", preset="car_paint")
karv.set_material(part="core_ring",   preset="gold")
karv.set_material(part="head",        preset="glass")

for side, s in [("L", 1.0), ("R", -1.0)]:
    karv.add_part(name=f"upper_arm_{side}", kind="cylinder", group="arms",  pos=[s*0.32, 1.30, 0], radius=0.045, height=0.28, rot=[0, 0, s*45])
    karv.add_part(name=f"lower_arm_{side}", kind="cylinder", group="arms",  pos=[s*0.48, 1.14, 0], radius=0.040, height=0.26, rot=[0, 0, s*45])
    karv.add_part(name=f"hand_{side}",      kind="box",      group="hands", pos=[s*0.60, 1.00, 0], size=[0.07, 0.07, 0.06])
    karv.add_part(name=f"upper_leg_{side}", kind="cylinder", group="legs",  pos=[s*0.11, 0.68, 0], radius=0.065, height=0.42)
    karv.add_part(name=f"lower_leg_{side}", kind="cylinder", group="legs",  pos=[s*0.11, 0.28, 0], radius=0.055, height=0.40)
    karv.add_part(name=f"boot_{side}",      kind="box",      group="boots", pos=[s*0.11, 0.05, 0.03], size=[0.10, 0.10, 0.20])

karv.add_part(name="thumb_L",  kind="box", group="arms", pos=[0.63, 1.01,  0.04], size=[0.03, 0.02, 0.02])
karv.add_part(name="middle_L", kind="box", group="",     pos=[0.67, 0.96,  0.00], size=[0.04, 0.015, 0.015])
karv.add_part(name="ring_L",   kind="box", group="arms", pos=[0.67, 0.96, -0.02], size=[0.04, 0.015, 0.015])

karv.rig_template(preset="humanoid_fingers", auto_fit=True)
karv.rig_auto_bind(mode="rigid")
karv.anim_preset(preset="walk", name="walk", duration=1.0)
karv.anim_preset(preset="wave", name="wave", duration=1.2)
print("OK_SCRIPT")
"""

        # Test atomic rollback on error as well
        bad_script = """
import karv
karv.add_part(name="should_rollback", kind="box", pos=[0, 5, 0], size=[1, 1, 1])
karv.nonexistent_command()
"""

        resps = run_mcp(
            exe,
            [
                ("karv_docs", {"topic": "index"}),
                ("karv_script", {"code": script_code}),
                ("karv_script", {"code": bad_script}),
                ("karv_rig", {"action": "rig_list"}),
                ("karv_inspect", {"action": "inspect", "mode": "studio", "lighting": "dramatic", "width": 256, "height": 256, "out": "studio.png"}),
                ("karv_inspect", {"action": "inspect", "mode": "shaded", "sheet": True, "skeleton": True, "out": "sheet.png"}),
                ("karv_anim", {"action": "anim_sheet", "clip": "wave", "frames": 8, "out": "wave_sheet.png"}),
                ("karv_anim", {"action": "anim_diagnose", "clip": "walk"}),
                ("karv_anim", {"action": "anim_video", "clip": "wave", "frames": 12, "fps": 24, "mode": "shaded", "width": 240, "height": 240, "out": "wave.mp4"}),
                ("karv_export", {"path": "ci_hero.glb"}),
                ("karv_export", {"path": "ci_hero.obj"}),
                ("karv_export", {"path": "ci_hero.stl"}),
                ("karv_project", {"action": "save", "path": "ci_hero.karv.json"}),
            ],
            tmp,
        )

        # Verify initialize + tools/list
        init_res = resps[0]["result"]
        assert init_res["serverInfo"]["name"] == "karv", f"Bad serverInfo: {init_res}"
        tools = [t["name"] for t in resps[1]["result"]["tools"]]
        assert len(tools) == 14 and all(t.startswith("karv_") for t in tools), f"Unexpected tools: {tools}"
        print(f"[PASS] MCP handshake & 14 karv_* tools registered")

        # Docs
        docs_out = parse_tool_json(resps[2])
        assert docs_out.get("ok") is True

        # Main script
        sc_out = parse_tool_json(resps[3])
        assert sc_out.get("ok") is True and "OK_SCRIPT" in sc_out.get("stdout", [])
        print(f"[PASS] karv_script ({sc_out['engine_calls']} engine calls in {sc_out['op_ms']} ms)")

        # Rollback script must fail cleanly and NOT leave `should_rollback` in scene
        assert resps[4]["result"].get("isError") is True, "bad_script should fail"

        # Rig bindings + rollback check
        rig_out = parse_tool_json(resps[5])
        pb = rig_out["part_bindings"]
        assert "should_rollback" not in pb, "atomic rollback failed!"
        assert pb.get("core_ring") in ("chest", "spine", "hips"), f"core_ring wrong bone: {pb.get('core_ring')}"
        assert pb.get("middle_badge") in ("chest", "spine", "hips"), f"middle_badge wrong bone: {pb.get('middle_badge')}"
        assert pb.get("thumb_L") == "thumb_1_L", f"thumb_L wrong bone: {pb.get('thumb_L')}"
        assert pb.get("middle_L") == "middle_1_L", f"middle_L wrong bone: {pb.get('middle_L')}"
        assert pb.get("ring_L") == "ring_1_L", f"ring_L wrong bone: {pb.get('ring_L')}"
        print(f"[PASS] Atomic rollback + rig auto-bind (core_ring={pb['core_ring']}, fingers=thumb/middle/ring_1_L)")

        # Studio render returns inline PNG image + file on disk
        studio_res = resps[6]["result"]
        assert any(c.get("type") == "image" and c.get("mimeType") == "image/png" for c in studio_res["content"])
        studio_out = json.loads(studio_res["content"][0]["text"])
        assert os.path.isfile(studio_out["saved_image"]) and os.path.getsize(studio_out["saved_image"]) > 1000
        print(f"[PASS] PBR Studio raytraced render ({studio_out['render_ms']} ms, inline PNG)")

        # Sheet + skeleton
        sheet_out = parse_tool_json(resps[7])
        assert os.path.isfile(sheet_out["saved_image"])
        print(f"[PASS] 6-view skeleton turnaround ({sheet_out['render_ms']} ms)")

        # Anim sheet & diagnose
        asheet_out = parse_tool_json(resps[8])
        assert asheet_out.get("ok") is True and os.path.isfile(asheet_out["saved_image"])
        diag_out = parse_tool_json(resps[9])
        assert diag_out.get("ok") is True and diag_out.get("pass") is True
        print(f"[PASS] Animation contact sheet ({asheet_out['op_ms']} ms) & walk QA (pass={diag_out['pass']})")

        # H.264 MP4 export
        vid_out = parse_tool_json(resps[10])
        mp4_path = vid_out["path"]
        assert os.path.isfile(mp4_path) and os.path.getsize(mp4_path) > 5000
        with open(mp4_path, "rb") as f:
            hdr = f.read(12)
        assert b"ftyp" in hdr, f"Invalid MP4 header: {hdr!r}"
        print(f"[PASS] Pure-Rust H.264 MP4 ({vid_out['bytes']} bytes, encode {vid_out['encode_ms']} ms)")

        # GLB / OBJ / STL exports + project save
        glb_out = parse_tool_json(resps[11])
        obj_out = parse_tool_json(resps[12])
        stl_out = parse_tool_json(resps[13])
        save_out = parse_tool_json(resps[14])
        with open(glb_out["path"], "rb") as f:
            magic, ver, length = struct.unpack("<4sII", f.read(12))
        assert magic == b"glTF" and ver == 2 and length == os.path.getsize(glb_out["path"])
        assert os.path.getsize(obj_out["path"]) > 500
        assert os.path.getsize(stl_out["path"]) > 500
        assert os.path.isfile(save_out["path"])
        print(f"[PASS] Exports: GLB ({glb_out['bytes']} B), OBJ, STL, .karv.json")

        # 3. External 3D Asset Import (.glb/.obj/.stl) + Mesh Diagnose/Repair/Split + NaN/Bad-GLB guards
        broken_obj = os.path.join(tmp, "broken_multi.obj")
        with open(broken_obj, "w", encoding="utf-8") as f:
            f.write(
                "# Two disconnected open cubes + one NaN vertex + flipped triangle\n"
                "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
                "v 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n"
                "v 3 0 0\nv 4 0 0\nv 4 1 0\nv 3 1 0\n"
                "v nan 0 0\n"
                "f 1 2 3 4\n"
                "f 5 6 7 8\n"
                "f 1 5 8 4\n"
                "f 2 6 7 3\n"
                "f 1 2 6 5\n"
                "f 9 10 11 12\n"
                "f 1 2 13\n"
            )
        bad_glb = os.path.join(tmp, "truncated.glb")
        with open(bad_glb, "wb") as f:
            f.write(b"NOT_GLB")

        imp_resps = run_mcp(
            exe,
            [
                ("karv_part", {"action": "import_mesh", "path": glb_out["path"], "replace": True, "ground": True}),
                ("karv_rig", {"action": "rig_list"}),
                ("karv_part", {"action": "import_mesh", "path": stl_out["path"], "replace": True, "normalize_height": 1.5, "ground": True}),
                ("karv_part", {"action": "import_mesh", "path": broken_obj, "replace": True}),
                ("karv_part", {"action": "mesh_diagnose"}),
                ("karv_part", {"action": "mesh_repair", "fill_holes": True, "fix_normals": True}),
                ("karv_part", {"action": "split_islands", "part": "broken_multi"}),
                ("karv_part", {"action": "import_mesh", "path": bad_glb}),
                ("karv_inspect", {"action": "inspect", "only": "broken_multi_0", "mode": "shaded", "out": "island0.png"}),
            ],
            tmp,
        )
        imp_glb = parse_tool_json(imp_resps[2])
        assert imp_glb["ok"] and imp_glb["format"] == "glb" and imp_glb["bones_imported"] >= 10
        assert len(imp_glb["animations_imported"]) >= 2 and imp_glb["morphs_imported"] >= 1
        imp_rig = parse_tool_json(imp_resps[3])
        assert imp_rig["bone_count"] == imp_glb["bones_imported"]
        imp_stl = parse_tool_json(imp_resps[4])
        assert imp_stl["ok"] and imp_stl["format"] == "stl" and abs(imp_stl["size"][1] - 1.5) < 0.02
        imp_obj = parse_tool_json(imp_resps[5])
        assert imp_obj["ok"] and imp_obj["format"] == "obj"
        assert any("non-finite" in w.lower() for w in imp_obj.get("warnings", [])), f"Missing NaN warning: {imp_obj}"
        diag_m = parse_tool_json(imp_resps[6])
        assert diag_m["parts"][0]["islands"] == 2 and diag_m["parts"][0]["boundary_edges"] > 0
        rep_m = parse_tool_json(imp_resps[7])
        assert rep_m["ok"] and rep_m["filled_holes"] >= 1
        spl_m = parse_tool_json(imp_resps[8])
        assert spl_m["ok"] and spl_m["split"] is True and spl_m["island_count"] == 2
        assert imp_resps[9]["result"].get("isError") is True, "truncated .glb should error cleanly"
        bad_err_txt = imp_resps[9]["result"]["content"][0]["text"]
        assert "glb" in bad_err_txt.lower(), f"Bad truncated GLB error: {bad_err_txt}"
        only_ren = parse_tool_json(imp_resps[10])
        assert only_ren["ok"] and os.path.isfile(only_ren["saved_image"])
        print(
            f"[PASS] External import round-trip (GLB {imp_glb['bones_imported']} bones, "
            f"{len(imp_glb['animations_imported'])} anims, {imp_glb['morphs_imported']} morphs; STL; OBJ+NaN guard; repair+split)"
        )

        # 4. CLI `karv run examples/explorer_bot.py --local`
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        example_py = os.path.join(repo_root, "examples", "explorer_bot.py")
        if os.path.isfile(example_py):
            ex = subprocess.run(
                [exe, "run", example_py, "--local", "--projects-dir", tmp],
                text=True,
                capture_output=True,
                check=True,
                timeout=60,
            )
            ex_json = json.loads(ex.stdout)
            assert ex_json.get("ok") is True, f"Example failed: {ex_json}"
            print(f"[PASS] Example script explorer_bot.py ({ex_json['engine_calls']} calls in {ex_json['op_ms']} ms)")

    print("\nALL KARV INTEGRATION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
