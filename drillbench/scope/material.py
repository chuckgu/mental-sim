"""Build no-tool, uncut controls for an offline Cosmos material reference."""

import cv2
import numpy as np

from ..coupled.sim import Case, Scene, World
from ..transfer.camera import Renderer
from ..transfer.export import BASE, prompt, relative_depth, spec, video, write_json
from ..transfer.scene import BURR, FRAMES, Camera, Geometry

ROOT = BASE / "runs/v7"
CACHE = BASE / ".build/v7"
PLATE = CACHE / "material"
CAM = Camera(target=(-4.8, -7.65, 34.4), horizontal_deg=42.0)


def still_prompt():
    data = prompt()
    text = "The exposed bone surface stays completely still throughout the shot. The field is clear and unobstructed."
    data["subjects"] = [
        dict(
            description="An intact gently curved ivory vertebral bone surface with adjoining soft tissue.",
            appearance_details="Warm ivory with fine subtle porous texture and a thin film of moisture.",
            action=text,
            location="Center",
            number_of_subjects=1,
        )
    ]
    data["background_setting"] = (
        "Endoscopic close-up of intact vertebral bone above a narrow band of pink soft tissue."
    )
    data["lighting"]["shadows"] = "Diffuse soft shadows"
    data["lighting"]["illumination_effect"] = "Soft reflected highlights on wet bone."
    data["aesthetics"]["composition"] = "Extreme macro view of uninterrupted bone surface"
    data["cinematography"]["focus"] = "Fine detail on the intact bone surface"
    data["context"] = "Static tissue appearance reference on an anatomical simulator."
    data["actions"][0]["description"] = data["temporal_caption"] = data["segments"][0][
        "description"
    ] = text
    data["segments"][0]["key_changes"] = "None"
    return data


def main():
    PLATE.mkdir(parents=True, exist_ok=True)
    scene = Scene()
    world = World(scene, Case(proximity=1.0))
    verts, faces, normals, labels = Geometry(scene).compose(world)
    keep = labels < BURR
    rgb, z, ids = Renderer().render(
        (verts, faces[keep], normals, labels[keep]), CAM, world.arm.tip, 0.0
    )
    assert ids.max() < BURR and not np.any(ids == 25)
    cv2.imwrite(str(PLATE / "uncut.png"), rgb[:, :, ::-1])
    np.savez_compressed(PLATE / "base.npz", depth=z, label=ids)
    write_json(PLATE / "text.json", still_prompt())
    for mode in ["edge", "depth"]:
        inp = rgb if mode == "edge" else np.repeat(relative_depth(z)[:, :, None], 3, axis=2)
        name = "uncut_" + mode
        with video(PLATE / (name + ".mp4")) as send:
            for _ in range(FRAMES):
                send(inp)
        cfg = spec("advance", mode)
        cfg.update(name=name, prompt_path="text.json")
        if mode == "edge":
            cfg["vision_path"] = name + ".mp4"
        else:
            cfg[mode]["control_path"] = name + ".mp4"
        write_json(PLATE / (name + ".json"), cfg)


if __name__ == "__main__":
    main()
