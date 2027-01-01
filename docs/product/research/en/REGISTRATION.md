# Finding a vertebra in two X-ray pictures

[한국어](../REGISTRATION.md) · [Cutting with an uncertain CT estimate](TILT.md) · [Safety instructions](INSTRUCTIONS.md) · [Code](../../../../drillbench/registration/match.py) · [Study](../../../../scripts/research/registration_study.py) · [Results](../../../../benchmarks/registration-evaluation.json) · [Tests](../../../../tests/test_research_registration.py)

The plan is drawn on a CT, and the bone lies on the table. To cut as planned, a robot has to bring the two together. Here it **finds the vertebra in two pictures of a C-arm and judges by itself whether to trust the place.**

With everything fixed, we tried it 360 times on the CTs of four new people, with 45 to 90° between the two pictures. It named the right vertebra 359 times. The one time it was wrong, it did not start. It started 332 times, always at the right vertebra, and was never more than 4.6 mm off.

**Still, nobody should simply cut as planned on the strength of two pictures.** Even after the robot had touched the back of the bone in nine places to correct the height, the inner face was more than 0.63 mm nearer than it believed in one lamina of four. We let it cut with that error. Cutting level down to the planned depth, it was as deep as the dura in 66 of 205 operations. Following the inner face and [starting the thin layers 0.63 mm early](#cutting-with-that-error), it was there in 6.

![Two X-ray pictures with the third lumbar vertebra drawn over them. A dashed orange line shows the first guess, a turquoise line the place that was found](../images/registration.jpg)

The pictures come from the example files below. The guess stands one vertebra too high, and the right one is found. This spine is made of boxes and ovals, so it is nobody's CT. Only the contrast of the side view was evened out for the eye.

## Try it with your own files

```bash
# Write example files of a made-up spine. It prints the command to run
./studio locate --example .build/xray
./studio locate .build/xray/ct.nii.gz .build/xray/labels.nii.gz .build/xray/carm.json --level L3
```

- **CT**: NIfTI. Best if it reaches the sacrum.
- **Labels**: NIfTI of the same size with a number for each vertebra. VerSe numbers are the default. Output of the `total` task of TotalSegmentator needs `--numbering totalsegmentator`.
- **`carm.json`**: for each picture its file name, how bone looks (`bright`, `dark` or `counts`) and a 3×4 projection matrix. Also a guess of where the vertebra is (4×4).

The answer holds a matrix that takes the CT to the robot's frame (`pose`), how many vertebrae further towards the feet it was than guessed (`towards_feet`) and whether to start (`start`). If not, `reasons` says why. [The head of files.py](../../../../drillbench/registration/files.py) defines frames and matrices. It takes about 6 seconds with a GPU and one to two minutes without.

## How it works

1. **First, which vertebra is it?** All bone of the CT is held as one piece at the guess and one vertebra to either side. The place that explains most outlines of the pictures wins. One vertebra alone looks too much like the next one.
2. **From there only the vertebra moves.** Each one has shifted a little since the CT. The search runs twice from two starts.
3. **Do not start** if a neighbour fits almost as well (less than 1.2 times worse), if both searches end more than 0.5 mm apart, or if the two pictures were taken less than 30° apart. The last one also holds for a single picture.

A place is good when a picture made from the CT gets brighter at the same spots and in the same direction as the real picture (gradient information). The units of the pictures do not matter.

## How close does it get?

|Pictures|People|Right vertebra|Did not start|Started more than 6 mm off|Mean error, mm|95 % within, mm|Largest error, mm|
|---|---|---:|---:|---:|---:|---:|---:|
|Two|Seven, for the method|189/189|3|0|1.6|2.8|4.1|
|Two|Four new ones|108/108|4|0|1.7|3.0|3.8|
|Two, far guess|Seven, for the method|63/63|1|0|1.5|2.6|3.8|
|Two, far guess|Four new ones|35/36|2|0|1.8|3.1|3.8|
|Two, dim|Seven, for the method|121/126|19|0|1.9|3.2|11.5|
|Two, dim|Four new ones|72/72|8|0|1.9|3.3|4.6|
|Two, only three vertebrae in the CT|Seven, for the method|126/126|24|0|1.6|2.8|4.4|
|Two, only three vertebrae in the CT|Four new ones|72/72|13|0|1.8|3.0|3.7|
|Two, 60° apart|Seven, for the method|63/63|0|0|1.6|2.8|3.7|
|Two, 60° apart|Four new ones|36/36|1|0|1.8|3.2|3.5|
|Two, 45° apart|Seven, for the method|63/63|1|0|1.8|3.0|5.0|
|Two, 45° apart|Four new ones|36/36|0|0|1.9|3.9|4.6|
|Two, 30° apart|Seven, for the method|63/63|33|0|2.3|4.5|7.2|
|Two, 30° apart|Four new ones|36/36|19|1|2.3|5.4|6.0|
|Two, 15° apart|Seven, for the method|63/63|63|0|2.8|6.7|10.2|
|Two, 15° apart|Four new ones|36/36|36|0|3.2|8.4|10.1|
|One|Seven, for the method|63/63|63|0|3.5|9.0|12.2|
|One|Four new ones|36/36|36|0|3.0|6.9|12.2|

The error is a distance, measured near the laminae. It counts every operation with the right vertebra, also those that the robot did not start. Where no angle is given the pictures were 90° apart.

- **The robot knows when it might count wrong.** In all 11 people it named a wrong vertebra six times. Each time a neighbour fitted almost as well, and it did not start.
- **Take two pictures, at least 45° apart.** One picture does not tell how near the bone is to the source, so the error from front to back is about 3 mm on average. Two pictures from nearly the same side are little better. That error is about 1 mm divided by the sine of the angle between them. 60° does as well as 90°.
- **30° is barely enough.** Of the operations at about 30°, half were really below it and did not start. One that did start was 6.0 mm off. It was one of the new people, so the limit stays as it was and we only report this.
- With only three vertebrae in the CT the robot could not start in about one operation of five. A CT down to the sacrum is better.

## How wrong is the inner face of the plan?

Before it cuts, the robot touches the back of the bone with its burr and corrects the height and the tilt of the plan. Then we looked along the groove (6.3 mm) for the point where the real inner face was nearest compared with what the robot believed. 0.63 mm is what [the rules for an uncertain CT](TILT.md) keep in reserve. These are two clear pictures.

|People|Places touched|Laminae more than 0.63 mm nearer|95 % within, mm|Error of the tilt, °|
|---|---:|---:|---:|---:|
|Seven, for the method|1|112/357 (31 %)|1.44|6.8|
|Seven, for the method|5|94/361 (26 %)|1.32|6.7|
|Seven, for the method|9|87/362 (24 %)|1.17|6.6|
|Four new ones|1|74/215 (34 %)|1.41|6.0|
|Four new ones|5|67/215 (31 %)|1.47|5.8|
|Four new ones|9|49/213 (23 %)|1.08|5.6|

- Nine places make large errors rarer. One lamina of four is still nearer than the reserve.
- **Touching does not improve the tilt.** About 6° remain. The back of the bone is uneven, and the outline that the robot has differs from the real one by 0.35 mm. At the ends of the groove 6° are 0.3 mm.
- **Touching removes most of the error from front to back.** With a single picture that error is 3.5 to 4.1 mm (root mean square). After nine places, 29 % of the laminae (20/70) are still more than 0.63 mm nearer, not far from the 23 % (49/213) with two pictures, and 95 % are within 1.5 mm against 1.1 mm. The single picture also gave the right vertebra in all 99 operations. So a robot that cannot take another picture should touch more places. We looked at this after the evaluation, and the limits for starting stay as they were.
- So do not take the inner face for known after pictures and touching. What to do about it comes next.

## Cutting with that error

The robot believes the place that it found and touched, and cuts its groove. The patient breathes, and the errors of arm and marker are those of [version 4](../LAMINOTOMY-4.md). An operation failed if the burr reached the height of the dura, 0.6 mm beyond the inner face, before the robot knew that there was a hole. We chose the four ways on 41 laminae of seven people. The table shows 24 laminae of the four new people, cut only once.

|The thin layers|Failed after one touch|Failed after nine|Time, s|
|---|---:|---:|---:|
|Level, at the planned depth|76/207|66/205|44|
|Along the inner face, 0.63 mm early|18/207|6/205|50|
|Along the inner face, 1.3 mm early|3/207|0/205|57|
|Level, 0.63 mm early, with a look after every layer|8/207|2/205|62|

- **Follow the inner face and start the thin layers 0.63 mm early.** The thick layers turn little by little until the thin ones lie along the inner face that the robot knows. After nine touches, failures fell from one in three to about one in thirty (p < 0.001). It takes 6 seconds more.
- **Touch nine places.** Cutting in the same way after a single touch failed three times as often (p = 0.0015).
- **If you can touch only one place, start 1.3 mm early.** Failures fell from 18 to 3 (p = 0.0015), for 7 seconds more.
- A robot may also stay level, take the burr out after every thin layer and look, with the lens opposite to the thin end. After nine touches we cannot tell its 2 failures from the 6 above (p = 0.29).

The four questions and what counts as a failure were written down beforehand. The p-values are raised for asking four times (Holm). In two of the 1,648 operations the hole was not wide enough after 120 seconds. One operation stopped with a division by zero. We mended [the formula](../../../../drillbench/studio/servo.py) that shares too little torque among the last crumbs of bone and repeated that operation. Another 48 gave the same values with the mended formula.

There is no water and no blood here. A real robot has to wait for the water to clear before each look.

## How this was tested

The patients are public CTs ([VerSe](https://github.com/anjany/verse)) of 11 people. Method and limits were settled on seven of them. The other four were used once, after everything was fixed.

|What|How|
|---|---|
|Movement since the CT|Each vertebra on its own: 3° of bending, 1° about the other two axes, 1 mm in each direction (one standard deviation)|
|The robot's CT|The same person on another grid (0.8 × 0.8 × 1.25 mm), with outlines that differ by 0.35 mm, as when [two people outline the same lumbar vertebra](https://doi.org/10.1016/j.ijsp.2012.04.002). That the difference changes every 6 mm is an assumption|
|Pictures|A 90 kV beam in four energies through bone and water, with scatter, photon noise and blur. 200 photons per pixel are one frame of fluoroscopy. Beyond the CT the trunk goes on as an oval cylinder|
|Dim pictures|A large trunk (42 × 32 cm), a quarter of the light and three times the scatter|
|C-arm|Source 2.0 mm, panel 1.3 mm and angle 0.4° away from where the robot believes them (one standard deviation)|
|First guess|Off by up to 3 mm and 3° in each direction. In two of three operations it also stands one vertebra too high or too low. A far guess is off by up to 8 mm and 8°|

The three values of the C-arm were chosen on the seven people so that the mean error with two pictures is 1.6 mm, as in [an experiment on a cadaver](https://pmc.ncbi.nlm.nih.gov/articles/PMC4927006). So **the size of the mean error with two pictures is a premise here, not a finding.** What the trials do tell is whether the number of the vertebra is right, whether the robot knows when it is wrong, and how wrong the error makes the inner face.

## What is still open

- **No picture of a real C-arm has been tried.** All of them were made from CTs.
- There are no metal tools, screws or collimator edges in the pictures. Their outlines would disturb the search.
- The bone does not move with the breath between the two pictures. In a theatre the breath would have to be held.
- The labels were corrected by people. Errors of automatic labels are not included.
- Since the CT the bone has kept its shape. Bone that is already cut or broken is not handled.
- The command only calculates a place. It moves no robot and is not made for surgery.

## Reproduce

```bash
python -m scripts.research.registration_study evaluation .build/eval.jsonl
python -m scripts.research.laminotomy_placed evaluation .build/cuts.jsonl \
  --ways "0 flat" 0.63 1.3 "0.63 flat look"
python -m unittest tests.test_research_registration
```

The first line needs the CTs installed and a GPU, and takes about 4 seconds for each operation. The second cuts with the saved errors and the saved shapes of the laminae, and takes a few hours on four CPU cores. The third uses only the made-up spine and the saved tables and needs no CT.
