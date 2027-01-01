The files here are made by programs of this repository from two sources.

- `skull.npz` and the bones, teeth, nasal cartilage and eyes in `face.bin`: BodyParts3D, © The Database Center for Life Science licensed under [CC Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Source: [BodyParts3D release 4.0](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html). Changes: parts of the head only, joined, reduced, and bent under each face so that the tissue over the bone has its measured thickness.
- `shapes.npz` and the skin in `face.bin`: the base mesh and shapes of MakeHuman, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), taken from the MPFB2 data in [Anny](https://github.com/naver/anny). Changes: the outer skin of the head only, finer, with closed eyes.
- Muscles, glands, vessels, nerves and the depths of the layers in `face.bin` are our own. [Where the sizes come from](../../docs/product/research/FACE_MODEL.md)

The programs: [shapes and skull](../../scripts/build_studio_face_shapes.py), [faces](../../scripts/build_studio_face.py)
