"""Install only synthetic display assets under runs/v8."""

import shutil

from . import BASE, ROOT, WEB


def publish():
    ROOT.mkdir(exist_ok=True, parents=True)
    for file in WEB.iterdir():
        if file.is_file() and not file.name.startswith("."):
            shutil.copyfile(file, ROOT / file.name)
    for name in ["three.min.js", "lookup.js", "THREE-LICENSE"]:
        shutil.copyfile(BASE / "web/v3" / name, ROOT / name)
    shutil.copyfile(BASE / "web/v5/scene.js", ROOT / "scene.js")
    shutil.copyfile(BASE / "assets/v3/ur5e/LICENSE", ROOT / "UR5e-LICENSE")
    if not (BASE / "runs/v5/world.js").exists():
        from ..coupled.export import Scene, dumps, make_scene

        (ROOT / "world.js").write_text("const world=" + dumps(make_scene(Scene())) + ";\n")
    else:
        shutil.copyfile(BASE / "runs/v5/world.js", ROOT / "world.js")


if __name__ == "__main__":
    publish()
