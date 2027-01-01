# Mental Sim and DrillBench Studio · sources and attribution

The repository does not grant a blanket license to the original project code or a right to redistribute third-party content under project terms. A repository license and customer distribution terms remain decisions for the project owner. The materials below retain their respective terms.

## Anatomy

- [VerSe 2020](https://github.com/anjany/verse#license) by the VerSe contributors. [Liebl et al., Scientific Data (2021)](https://doi.org/10.1038/s41597-021-01060-0). See also [Sekuboyina et al., Medical Image Analysis 73, 102166 (2021)](https://doi.org/10.1016/j.media.2021.102166).
- CT and segmentation source pairs are obtained from the [pinned public training mirror](https://huggingface.co/datasets/MedOtter/VERSE20/tree/b1452353ccd4f4a0b665a68df8e6a1e61c6e3110/VERSE20/01_training). Source digests are in assets/v9/verSe.json and assets/v10/verSe.json.
- The VerSe data and adapted anatomy are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Preserve attribution, identify changes and retain the applicable share-alike license on distributed adaptations. DrillBench translates, resamples, crops, smooths and extracts surfaces, adds synthetic materials and instruments and simulates material removal. The original creators do not endorse these experiments.
- CTs 005, 004, 008, 015, 031, 033, 034, 056 are development fixtures. CTs 113, 254, 111, 122 are previously used evaluation fixtures. All are known cases. No clinical data is required from users.

- The body on the first page, `assets/body/body.bin`: BodyParts3D, © The Database Center for Life Science licensed under [CC Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). [Source](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html), release 4.0. Mental Sim keeps the outer face of the skin and the bones with their discs and cartilage, closes, smooths and reduces them, and adds shading. It is a picture of an atlas figure. No task is computed on it.
- The faces, `assets/face/`: skull, teeth, nasal cartilage and eyes from BodyParts3D, © The Database Center for Life Science licensed under [CC Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/), release 4.0, reduced and bent under each face. The outer skin is that of [MakeHuman](https://github.com/makehumancommunity/mpfb2/), CC0 1.0, by way of [Anny](https://github.com/naver/anny). The faces are made up. [What was changed](assets/face/ATTRIBUTION.md)

## Grinding measurements

- [Zhang et al., Sensors 20 (2020) 3325, table 2](https://doi.org/10.3390/s20113325), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The nine measurements in benchmarks/grinding.csv and the accompanying comparison have renamed columns, an added fit/check designation and computed model estimates.

## Colour measurements

The numerical projection weights in [reflectance.py](drillbench/skin/reflectance.py) use the CIE 1931 [2° observer](https://doi.org/10.25039/CIE.DS.xvudnb9b) and [D65](https://doi.org/10.25039/CIE.DS.hjfjmt59), CIE 2019, Vienna. The derived weights integrate ten piecewise-linear bands and normalize white in linear sRGB. These data retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [Skin validation](docs/product/research/SKIN_VALIDATION.md) identifies the independent comparison data and software, which are not bundled.

## Included software and model assets

- [MuJoCo Menagerie UR5e](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e). Copyright 2018 ROS Industrial Consortium. [BSD 3-Clause notice](assets/v3/ur5e/LICENSE). The runtime adds a handpiece and a tip site and replaces servo inputs with torque inputs.
- [Three.js](https://github.com/mrdoob/three.js) is bundled with its [MIT notice](web/v3/THREE-LICENSE).
- [Lucide](https://lucide.dev/) 0.468.0 icon subset, including Feather portions, is bundled with the [ISC and MIT notices](web/studio/research/LUCIDE-LICENSE).
- [Pretendard](https://github.com/orioncactus/pretendard) variable font by Kil Hyung-jin, unmodified, is bundled with its [SIL Open Font License 1.1](web/studio/research/fonts/PRETENDARD-LICENSE).
- Python dependencies are installed under their respective terms. The source repository does not bundle their binary wheels.

Generated data and reports must retain any relevant third-party terms. Keep private inputs and research outputs local unless their release has been authorized.
