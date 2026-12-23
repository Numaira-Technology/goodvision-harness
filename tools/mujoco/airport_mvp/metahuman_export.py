"""Make one MetaHuman traveller in Unreal and export it for Blender.

    export METAHUMAN_HOME=.../outputs/mujoco/assets/unreal   # holds engine/
    python metahuman_export.py check OUT         # no window, network or GPU
    python metahuman_export.py build SPEC.json OUT

Outside Unreal this starts the editor on an empty project and runs itself
inside it. "check" proves that the install works and writes what it offers to
OUT/result.json: names for SPEC, which looks like metahuman_traveller.json.
"build" needs a person at the screen the first time: auto-rigging runs in
Epic's cloud and may open a browser sign-in.

build fills OUT with dcc/ (head.dna, body.dna, Maps/) and worn/ (garments and
hair cards as FBX with baked textures, strands as Alembic).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

HOME = Path(
    os.environ.get("METAHUMAN_HOME")
    or Path(__file__).resolve().parents[3] / "outputs/mujoco/assets/unreal"
)
ENGINES = (HOME / "engine", Path("/Users/Shared/Epic Games"))
EDITOR = "Engine/Binaries/Mac/UnrealEditor.app/Contents/MacOS/UnrealEditor"
OLDEST = (5, 9)  # NEEDS was checked against this version's Python API.
PLUGINS = (
    "PythonScriptPlugin",
    "EditorScriptingUtilities",
    "MetaHumanCharacter",
    "HairStrands",
)
ROOT = "/Game/Travellers"
JOB = "METAHUMAN_JOB"
# What this file uses of Unreal's Python API, which is still experimental.
# "check" looks each one up, so a renamed call shows before any cloud work.
NEEDS = {
    "AssetExportTask": "automated errors filename object options prompt "
    "replace_identical",
    "AssetRegistryHelpers": "get_asset_registry",
    "EditorAssetLibrary": "delete_asset does_asset_exist duplicate_asset "
    "list_assets save_directory save_loaded_asset",
    "Exporter": "run_asset_export_task",
    "FbxExportOption": "bake_material_inputs collision level_of_detail",
    "FbxMaterialBakeMode": "USE_MESH_DATA",
    "LinearColor": "a b g r",
    "MetaHumanCharacter": "has_high_resolution_textures internal_collection",
    "MetaHumanCharacterAutoRiggingRequestParams": "blocking report_progress rig_type",
    "MetaHumanCharacterBodyConstraint": "is_active max_measurement min_measurement "
    "name target_measurement",
    "MetaHumanCharacterEditorBuildParameters": "absolute_build_path name_override "
    "pipeline_quality pipeline_type",
    "MetaHumanCharacterEditorSubsystem": "assemble_for_preview build_meta_human "
    "can_build_meta_human commit_body_state get_body_constraints "
    "remove_object_to_edit request_auto_rigging request_texture_sources "
    "set_body_constraints try_add_object_to_edit",
    "MetaHumanCharacterExportBlueprintLibrary": "export_dcc",
    "MetaHumanCharacterInstanceParameter": "name set_bool set_color set_float",
    "MetaHumanCharacterTextureRequestParams": "blocking report_progress",
    "MetaHumanCollection": "default_instance try_add_item_from_wardrobe_item",
    "MetaHumanDCCExportParams": "external_path",
    "MetaHumanDefaultPipelineType": "OPTIMIZED",
    "MetaHumanInstance": "get_instance_parameters get_slot_selections "
    "set_single_slot_selection",
    "MetaHumanPaletteItemPath": "",
    "MetaHumanPipelineSlotSelection": "selected_item slot_name",
    "MetaHumanQualityLevel": "HIGH",
    "MetaHumanRigType": "JOINTS_ONLY",
    "PluginBlueprintLibrary": "get_enabled_plugin_names",
    "SystemLibrary": "get_engine_version quit_editor",
}


def find_editor(roots=ENGINES):
    """The newest usable editor under the folders the user may have picked."""
    found = {}
    for root in roots:
        for editor in [root / EDITOR, *root.glob(f"UE_*/{EDITOR}")]:
            build = editor.parents[5] / "Build/Build.version"
            if editor.is_file() and build.is_file():
                version = json.loads(build.read_text(encoding="utf-8-sig"))
                number = tuple(
                    version[k + "Version"] for k in ("Major", "Minor", "Patch")
                )
                found[number] = editor
    usable = {v: e for v, e in found.items() if v[:2] >= OLDEST}
    if not usable:
        seen = ", ".join(".".join(map(str, v)) for v in found) or "none"
        raise FileNotFoundError(f"No Unreal 5.9 or later; found: {seen}")
    newest = max(usable)
    return usable[newest], newest


def write_project(folder, version):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "Travellers.uproject"
    plugins = [{"Name": name, "Enabled": True} for name in PLUGINS]
    project = {
        "FileVersion": 3,
        "EngineAssociation": f"{version[0]}.{version[1]}",
        "Plugins": plugins,
    }
    path.write_text(json.dumps(project, indent=2), encoding="utf-8")
    return path


def pick(paths, wanted):
    """The one asset path whose name holds the wanted text."""
    hits = [p for p in paths if wanted.lower() in p.rsplit("/", 1)[-1].lower()]
    exact = [p for p in hits if p.rsplit("/", 1)[-1].lower() == wanted.lower()]
    hits = exact or hits
    if len(hits) != 1:
        raise LookupError(f"{wanted!r} fits {len(hits)} of {len(paths)}: {hits[:8]}")
    return hits[0]


def command(editor, project, job):
    script, log = Path(__file__).resolve(), Path(job["out"]) / "unreal.log"
    start = [str(editor), str(project), f"-AbsLog={log}", "-nosplash"]
    if job["mode"] == "check":
        # As a commandlet: no window, no GPU, and no dialog that waits for a click.
        return [
            *(*start, "-run=pythonscript", f"-script={script}"),
            *("-unattended", "-nullrhi", "-stdout"),
        ]
    # With a window, because a commandlet cannot show the sign-in.
    return [*start, f"-ExecutePythonScript={script}"]


def launch(job):
    editor, version = find_editor()
    project = write_project(HOME / "project", version)
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    result = out / "result.json"
    result.unlink(missing_ok=True)
    print("EDITOR", ".".join(map(str, version)), flush=True)
    subprocess.run(
        command(editor, project, job),
        env={**os.environ, JOB: json.dumps(job)},
        stdout=subprocess.DEVNULL,
        check=False,
    )
    # The editor's exit code says nothing about the script.
    if not result.is_file():
        raise RuntimeError(f"Unreal wrote no result; read {out / 'unreal.log'}")
    done = json.loads(result.read_text(encoding="utf-8"))
    print(json.dumps(done, indent=2, ensure_ascii=False)[:6000])
    if "error" in done:
        raise SystemExit(1)


# Everything below runs inside the editor.


def assets(kind):
    import unreal

    registry = unreal.AssetRegistryHelpers.get_asset_registry()
    # A commandlet does not scan the content folders by itself.
    registry.search_all_assets(True)
    return sorted(
        str(a.package_name)
        for a in registry.get_all_assets()
        if str(a.asset_class_path.asset_name) == kind
    )


def catalogue():
    presets = [p for p in assets("MetaHumanCharacter") if not p.startswith(ROOT)]
    if not presets:
        raise RuntimeError("No presets: install MetaHuman Creator Core Data")
    return {"presets": presets, "wardrobe": assets("MetaHumanWardrobeItem")}


def check():
    import unreal

    enabled = {str(p) for p in unreal.PluginBlueprintLibrary.get_enabled_plugin_names()}
    if missing := set(PLUGINS) - enabled:
        raise RuntimeError(f"Plugins not loaded: {sorted(missing)}")
    gone = []
    for kind, names in NEEDS.items():
        found = getattr(unreal, kind, None)
        if found is None:
            gone.append(kind)
        else:
            gone += [f"{kind}.{n}" for n in names.split() if not hasattr(found, n)]
    if gone:
        raise RuntimeError(f"Not in this Unreal: {gone}")
    version = str(unreal.SystemLibrary.get_engine_version())
    strands = hasattr(unreal, "GroomExportBlueprintLibrary")
    return {"engine": version, "strands": strands, **catalogue()}


def subsystem():
    import unreal

    return unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)


def shape_body(character, wanted):
    tools = subsystem()
    limits = tools.get_body_constraints(character)
    names = [str(c.name) for c in limits]
    for name, value in wanted.items():
        if name not in names:
            raise ValueError(f"No measurement {name!r}, only {names}")
        i = names.index(name)
        # Reading an element gives a copy, so it has to be written back.
        limit = limits[i]
        if not limit.min_measurement <= value <= limit.max_measurement:
            raise ValueError(
                f"{name} must be {limit.min_measurement} to {limit.max_measurement}"
            )
        limit.is_active, limit.target_measurement = True, value
        limits[i] = limit
    tools.set_body_constraints(character, limits)
    tools.commit_body_state(character)


def dress(character, wanted, items):
    """Put on one item per slot. Returns their keys."""
    import unreal

    collection, keys = character.internal_collection, {}
    instance = collection.default_instance
    for slot, name in wanted.items():
        item = unreal.load_asset(pick(items, name))
        key = collection.try_add_item_from_wardrobe_item(slot, item)
        if key is None:
            raise ValueError(f"Slot {slot!r} refused {name!r}")
        instance.set_single_slot_selection(slot, key)
        # The call above returns nothing, also when Unreal ignores it.
        if key not in [s.selected_item for s in instance.get_slot_selections()]:
            raise ValueError(f"{name!r} was added to {slot!r} but is not worn")
        keys[slot] = key
    return keys


def tint(character, wanted, keys):
    """Set the colours and other options an item offers."""
    import unreal

    if not wanted:
        return
    # Items list their options only once the character has been assembled.
    subsystem().assemble_for_preview(character)
    instance = character.internal_collection.default_instance
    for slot, values in wanted.items():
        path = unreal.MetaHumanPaletteItemPath(keys[slot])
        offered = {str(p.name): p for p in instance.get_instance_parameters(path)}
        for name, value in values.items():
            if name not in offered:
                raise ValueError(f"{slot} has no {name!r}, only {sorted(offered)}")
            if isinstance(value, list):
                done = offered[name].set_color(unreal.LinearColor(*value))
            elif isinstance(value, bool):
                done = offered[name].set_bool(value)
            else:
                done = offered[name].set_float(value)
            if not done:
                raise ValueError(f"{slot} did not accept {name} = {value}")


def rig_and_texture(character):
    import unreal

    tools = subsystem()
    # Rigging signs in to Epic. Textures reuse that session and fail before it.
    rig = unreal.MetaHumanCharacterAutoRiggingRequestParams()
    rig.blocking, rig.report_progress = True, True
    # A walking passenger keeps a neutral face, which needs no blend shapes.
    rig.rig_type = unreal.MetaHumanRigType.JOINTS_ONLY
    tools.request_auto_rigging(character, rig)
    textures = unreal.MetaHumanCharacterTextureRequestParams()
    textures.blocking, textures.report_progress = True, True
    tools.request_texture_sources(character, textures)
    if not character.has_high_resolution_textures:
        raise RuntimeError("No textures came back; was the Epic sign-in completed?")
    if not tools.can_build_meta_human(character, True):
        raise RuntimeError("The character is not ready to build; read unreal.log")


def export_file(asset, path, options=None):
    import unreal

    task = unreal.AssetExportTask()
    task.object, task.filename = asset, str(path)
    task.automated, task.prompt, task.replace_identical = True, False, True
    if options:
        task.options = options
    if not unreal.Exporter.run_asset_export_task(task) or not path.is_file():
        raise RuntimeError(f"Export failed: {asset.get_path_name()} {task.errors}")


def export_worn(folder, out):
    """Everything the DCC export leaves out: it holds the bare body only."""
    import unreal

    out.mkdir(parents=True, exist_ok=True)
    fbx = unreal.FbxExportOption()
    fbx.level_of_detail = False
    fbx.collision = False
    fbx.bake_material_inputs = unreal.FbxMaterialBakeMode.USE_MESH_DATA
    strands = getattr(unreal, "GroomExportBlueprintLibrary", None)
    done, skipped = [], []
    for path in unreal.EditorAssetLibrary.list_assets(folder):
        asset = unreal.load_asset(path)
        kind, name = asset.get_class().get_name(), asset.get_name()
        in_wear = any(part in path for part in ("/Grooms/", "/Clothing/", "/Outfit"))
        if kind in ("SkeletalMesh", "StaticMesh") and in_wear:
            export_file(asset, out / f"{name}.fbx", fbx)
        elif kind == "Texture2D" and in_wear:
            export_file(asset, out / f"{name}.png")
        elif kind == "GroomAsset" and strands:
            options = strands.get_blender_export_options()
            report = strands.export_groom_to_alembic_with_options(
                asset, str(out / f"{name}.abc"), options
            )
            if not report.success:
                raise RuntimeError(f"{name}: {report.error}")
        else:
            skipped.append(f"{kind} {path}")
            continue
        done.append(f"{kind} {name}")
    return {"worn": done, "skipped": skipped}


def build(spec, out):
    import unreal

    offered = catalogue()
    path = f"{ROOT}/{spec['name']}"
    library = unreal.EditorAssetLibrary
    if library.does_asset_exist(path):
        library.delete_asset(path)
    character = library.duplicate_asset(pick(offered["presets"], spec["preset"]), path)
    tools = subsystem()
    if not tools.try_add_object_to_edit(character):
        raise RuntimeError(f"Cannot edit {path}; is it open already?")
    try:
        shape_body(character, spec.get("body", {}))
        keys = dress(character, spec.get("wardrobe", {}), offered["wardrobe"])
        tint(character, spec.get("options", {}), keys)
        rig_and_texture(character)
        library.save_loaded_asset(character)
        dcc = unreal.MetaHumanDCCExportParams()
        dcc.external_path = str(out / "dcc")
        unreal.MetaHumanCharacterExportBlueprintLibrary.export_dcc(character, dcc)
        missing = {"head.dna", "body.dna"} - {
            p.name.lower() for p in (out / "dcc").rglob("*.dna")
        }
        if missing:
            raise RuntimeError(f"The DCC export lacks {sorted(missing)}")
        assembly = unreal.MetaHumanCharacterEditorBuildParameters()
        # The optimised pipeline is the one that writes hair cards and baked cloth.
        assembly.pipeline_type = unreal.MetaHumanDefaultPipelineType.OPTIMIZED
        assembly.pipeline_quality = unreal.MetaHumanQualityLevel.HIGH
        assembly.absolute_build_path = f"{ROOT}/Built"
        assembly.name_override = spec["name"]
        tools.build_meta_human(character, assembly)
    finally:
        tools.remove_object_to_edit(character)
    built = f"{ROOT}/Built/{spec['name']}"
    library.save_directory(built)
    return export_worn(built, out / "worn")


def inside(job):
    import traceback

    import unreal

    out = Path(job["out"])
    try:
        done = check() if job["mode"] == "check" else build(job["spec"], out)
    except Exception as error:
        unreal.log_error(traceback.format_exc())
        done = {"error": f"{type(error).__name__}: {error}"}
    text = json.dumps(done, indent=2, ensure_ascii=False)
    (out / "result.json").write_text(text, encoding="utf-8")
    if job["mode"] == "build":
        unreal.SystemLibrary.quit_editor()


def main(argv):
    if argv[:1] == ["check"] and len(argv) == 2:
        launch({"mode": "check", "out": str(Path(argv[1]).resolve())})
    elif argv[:1] == ["build"] and len(argv) == 3:
        spec = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        launch({"mode": "build", "spec": spec, "out": str(Path(argv[2]).resolve())})
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    if JOB in os.environ:
        inside(json.loads(os.environ[JOB]))
    else:
        main(sys.argv[1:])
