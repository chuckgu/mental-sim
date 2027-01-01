"""Find a vertebra with files: a CT, its labels and the pictures of a C-arm.

CT and labels are NIfTI files of the same size. A JSON file beside the pictures says
where the C-arm stood and where the vertebra is about:

    {
      "guess": 4x4, takes millimetres of the CT to the robot's frame,
      "views": [
        {"picture": "front.png", "bone": "bright", "matrix": 3x4},
        {"picture": "side.npy", "bone": "counts", "matrix": 3x4}
      ]
    }

The frame of the CT is that of its NIfTI file: right, front and head are positive. DICOM
counts left and back instead. A matrix takes millimetres of the robot's frame to
(column, row, 1) times a scale, and the middle of the first pixel is (0, 0). `bone` is
"bright" or "dark" in a finished picture, and "counts" if the values are the light that
arrived.
"""

import json
from pathlib import Path

import numpy as np

from .match import Scan, beside, locate, rigid
from .views import View

FORMAT = "drillbench.registration/1"
REASONS = dict(
    level="all bone of the CT fits almost as well one vertebra beside this one",
    pose="two searches ended in different places",
    depth="a second picture is needed, taken from another side by 30 degrees or more",
)
VALUES = dict(
    bright=lambda p: p,
    dark=lambda p: -p,
    counts=lambda p: -np.log(np.clip(p, 1, None)),
)


def label(name):
    """Number of a vertebra such as L4, counted from the head as in VerSe."""
    first, last = dict(C=(1, 7), T=(8, 19), L=(20, 25)).get(name[:1].upper(), (1, 0))
    number = int(name[1:]) if name[1:].isdigit() else 0
    if not first <= first + number - 1 <= last:
        raise ValueError(f"Unknown vertebra: {name}")
    return first + number - 1


def _numbers(labels, numbering):
    """Only whole vertebrae keep a number. The sacrum and all else are loose bone."""
    labels = np.rint(labels).astype(int)
    if numbering == "totalsegmentator":  # of its task "total": L5 is 27 and C1 is 50
        labels = np.where((labels >= 27) & (labels <= 50), 51 - labels, 0)
    return np.where((labels >= 1) & (labels <= 25), labels, 0)


def read_scan(ct, labels, numbering="verse"):
    import nibabel as nib

    ct, labels = (nib.load(str(path)) for path in (ct, labels))
    if ct.shape != labels.shape or not np.allclose(ct.affine, labels.affine, atol=1e-3):
        raise ValueError("The CT and its labels have different sizes or places")
    ct, labels = (nib.as_closest_canonical(image) for image in (ct, labels))
    numbers = _numbers(np.asarray(labels.dataobj), numbering)
    return Scan(np.asarray(ct.dataobj), numbers, ct.affine).even()


def read_picture(path, bone):
    path = Path(path)
    if path.suffix == ".npy":
        picture = np.load(path, allow_pickle=False)
    else:
        from PIL import Image

        with Image.open(path) as image:
            picture = np.asarray(image)
    if picture.ndim != 2 or bone not in VALUES:
        raise ValueError(f"Expected one grey picture with a known `bone`: {path.name}")
    return VALUES[bone](picture.astype(float))


def read_views(path):
    """Guess, views and pictures of one JSON file."""
    path = Path(path)
    told = json.loads(path.read_text(encoding="utf-8"))
    guess = np.array(told["guess"], float)
    if guess.shape != (4, 4):
        raise ValueError("`guess` must be 4x4")
    views, pictures = [], []
    for row in told["views"]:
        matrix = np.array(row["matrix"], float)
        if matrix.shape != (3, 4):
            raise ValueError("`matrix` must be 3x4")
        picture = read_picture(path.parent / row["picture"], row["bone"])
        if (matrix @ guess @ [0, 0, 0, 1])[2] < 0:  # any scale is allowed
            matrix = -matrix
        views.append(View.from_matrix(matrix, *picture.shape[::-1]))
        pictures.append(picture)
    if not views:
        raise ValueError("No picture")
    return guess, views, pictures


def find(ct, labels, carm, level, numbering="verse"):
    """What `./studio locate` prints."""
    scan, number = read_scan(ct, labels, numbering), label(level)
    guess, views, pictures = read_views(carm)
    if number not in scan.vertebrae or len(scan.vertebrae) < 2:
        raise ValueError(f"The CT needs labels of {level} and of more vertebrae")
    for n, view in enumerate(views, 1):
        at = view.project((guess @ [*scan.centre(number), 1.0])[:3])[0]
        if not (0 <= at[0] < view.columns and 0 <= at[1] < view.rows):
            raise ValueError(f"{level} lies outside picture {n} at the guess")
    found = locate(scan, number, views, pictures, guess)
    return dict(
        format=FORMAT,
        level=level.upper(),
        start=not found.reasons,
        reasons=[REASONS[r] for r in found.reasons],
        pose=found.pose.tolist(),
        towards_feet=found.way,
        fits={str(k): round(v, 4) for k, v in sorted(found.fits.items())},
        lead=round(found.lead, 3),
        apart_mm=round(found.apart_mm, 3),
        wide_deg=round(found.wide_deg, 1),
    )


def example(folder, seed=0):
    """Files of a spine that is made up, to try the command. L3 is asked for and the
    guess stands one vertebra too high. `truth.json` has the real pose."""
    import nibabel as nib
    from PIL import Image

    from .phantom import spine
    from .pictures import exposure
    from .views import carm

    folder, number = Path(folder), label("L3")
    folder.mkdir(parents=True)
    scan, rng = spine(), np.random.default_rng(seed)
    for name, values in (("ct", scan.hu), ("labels", scan.labels)):
        image = nib.Nifti1Image(values.astype(np.int16), scan.affine)
        nib.save(image, folder / f"{name}.nii.gz")
    poses = {
        v: rigid(scan.centre(v), rng.normal(0, 2, 3), rng.normal(0, 1, 3))
        for v in scan.vertebrae
    }
    rows = []
    for name, angle in (("front", 2.0), ("side", 88.0)):
        view = carm(scan.centre(number), angle, 3.0)
        picture = exposure(view, scan, poses, [seed, int(angle)])
        low, high = picture.min(), picture.max()
        grey = (65535 * (picture - low) / (high - low)).astype(np.uint16)
        Image.fromarray(grey).save(folder / f"{name}.png")
        matrix = view.matrix.tolist()
        rows.append(dict(picture=f"{name}.png", bone="bright", matrix=matrix))
    real = poses[number]
    near = rigid((real @ [*scan.centre(number), 1.0])[:3], [2, -3, 2], [3, 2, -3])
    guess = beside(scan, number, near @ real, -1)
    told = dict(guess=guess.tolist(), views=rows)
    (folder / "carm.json").write_text(json.dumps(told, indent=1) + "\n")
    truth = dict(level="L3", pose=real.tolist())
    (folder / "truth.json").write_text(json.dumps(truth, indent=1) + "\n")


def text(found):
    """JSON with one line for each row of the pose."""
    rows = ",\n  ".join(json.dumps(row) for row in found["pose"])
    told = json.dumps(dict(found, pose="ROWS"), indent=1, ensure_ascii=False)
    return told.replace('"ROWS"', f"[\n  {rows}\n ]")


def run(args):
    if args.example:
        example(args.example)
        folder = args.example
        print(f"./studio locate {folder}/ct.nii.gz {folder}/labels.nii.gz \\")
        print(f"  {folder}/carm.json --level L3")
        return
    if not (args.carm and args.level):
        raise ValueError("Give a CT, its labels, a JSON file with views and --level")
    told = text(find(args.ct, args.labels, args.carm, args.level, args.numbering))
    if args.out:
        args.out.write_text(told + "\n", encoding="utf-8")
    print(told)
