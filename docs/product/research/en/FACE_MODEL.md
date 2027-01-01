# The layers of the face, and the muscles, vessels and nerves in them

[한국어](../FACE_MODEL.md)

This is the body that all tasks of the face bench share. The first task, a laser, works in the upper few millimetres of the skin. A later one, filler, passes through the deep fat beside the arteries. So the face was built once, from the surface of the skin down to the bone, instead of anew for every task.

Run `./studio serve` and open [the face](http://127.0.0.1:8780/face). You can turn it, take its layers away, and press a place to see what lies beneath it and how many millimetres deep.

**For now you can look.** No task in which a robot touches the face or fires light at it is open yet. This model computes neither force nor heat.

## How a person is made

1. **Skin.** The face shapes of MakeHuman are mixed by sex, age, weight and muscle. No face of a real person or from a CT is used.
2. **Bone.** The one skull of BodyParts3D is bent smoothly to fit under the skin. At 21 landmarks the tissue between skin and bone gets the mean thickness of adults. Nasal cartilage, teeth and eyes move along.
3. **Layers.** Epidermis, dermis, superficial fat and superficial fascia. A smooth surface through the measured places fills the whole face.
4. **What runs through them.** On each side 19 muscles, a salivary gland with its duct, the fat pad of the cheek, 15 arteries, 5 veins and 10 nerves. Only the muscle around the mouth is one for both sides.

The places in step 4 are written on the skin of the mean face, and the depths as distances from the skin, the superficial fascia or the bone. So they follow the layers when the face and the bone change. A new person takes about 2 seconds.

## Where the thicknesses come from

|Layer|Place|Value|Measured in|
|---|---|---|---|
|Skin (epidermis and dermis)|Forehead, cheekbone, corner of the mouth, chin|1.35, 1.49, 1.64, 1.68 mm|[99 people aged 19 to 71][jeong]|
||Eyelids, bridge of the nose, below the jaw|0.80, 1.18, 1.16 mm|[118 adults][meng]|
||Tip of the nose, upper lip|1.34, 1.50 mm|[10 cadavers][chopra]|
|Epidermis|Temple, cheekbone, lower jaw|68, 61, 68 µm|[20 women aged 20 to 30][oct]|
|Depth of the superficial fascia|Cheek, over the masseter, side of the neck|4.82, 4.25, 3.71 mm|[150 adults][casa], abstract|
||Forehead, above the brow, over the cheekbone|0.71, 1.37, 2.4 mm of fat under the skin|[238 people][fore], [24 people][vero]|
||Bridge of the nose|1.61 mm of fat under the skin|[53 cadavers][cadfat], abstract|
|Down to the bone|21 landmarks|3.0 to 26.0 mm|[Table of adult data, 2023][hona]|

Where nobody measured, we chose: the front of the cheek, the fascia at the tip of the nose, below the eyelids, beside the lips and the front of the lower jaw. Every such value is marked `assumed` in [the table](../../../../drillbench/face/anatomy.py).

## The model beside the measurements

Taken from the mean face.

|What|Measured|Model|Source|
|---|---|---|---|
|Depth of the facial artery at the jaw, the corner of the mouth and the wing of the nose|6.27, 7.95, 8.04 mm|6.3, 7.9, 8.0 mm|[10 ultrasound studies][fa]|
|Its diameter there|2.14, 1.71, 1.46 mm|2.0, 1.7, 1.5 mm|[the same][fa]|
|Depth of the arteries of the lips|4.59 to 4.90 mm|4.8 mm|[meta-analysis][lip], abstract|
|Length of the zygomaticus major|44.8 mm|44.2 mm|[MRI, 34 people][zyg]|
|Its width and thickness|7.2 to 13.5, 3.2 to 3.8 mm|6.3 to 10.8, 3.6 to 3.8 mm|[the same][zyg]|
|Thickness of the relaxed masseter: upper, middle, lower part|15.5, 14.9, 11.1 mm|13.0, 12.7, 11.7 mm|[ultrasound, 48 people][mass]|
|Thickness of the orbicularis oculi|1.03 to 2.31 by place, mean 1.56 mm|1.1 to 1.5 mm around the orbit|[ultrasound, 52 people][oculi], abstract|
|How far the corrugator reaches from the root of the nose: aside, up|43.3, 32.6 mm|39, 30 mm|[25 cadavers][corr], abstract|

- In the mean face and in two faces of other shape, the tissue over the bone was within one standard deviation of the measured mean at 18 or more of the 21 landmarks. The lower rim of the orbit comes out 3 to 6 mm too deep, because the straight way in from the skin passes above the edge of the bone.
- On the bridge of the nose the bone is only a little over 2 mm deep, so the fascia lies about 0.9 mm less deep than in the table.
- In three faces every muscle, vessel and nerve lies more than 0.4 mm under the surface of the skin.
- We compared the places of 19 muscles with those of Z-Anatomy, another anatomical model. They are 5 mm apart on average, and nearly all of ours lie closer to the surface. None of its shapes was used, because it has other terms of reuse.

## Where it differs from reality

- **Everybody has layers of the same thickness.** Only the shape of the face and the bone differ. In reality [the fascia lies deeper with more weight and less deep with age][casa].
- **The facial artery has only one course**, on the inner side of the nasolabial fold. [In reality that holds for 46 %][fa]. The others run outside of the fold or cross it. This has to differ between people before the filler task opens.
- Left and right are the same, there is no expression, and the eyes are closed.
- The deep fat is not divided into its compartments. The ligaments that hold the skin and the lymph vessels are missing. The neck only completes the picture.
- The skull is that of one person, bent. It is not the skull of the person whose face it carries.

## Making it again

```bash
python -m scripts.build_studio_face --out assets/face/face.bin
python -m unittest tests.test_studio_face
```

[Raw data and what was changed](../../../../assets/face/ATTRIBUTION.md)

[jeong]: https://doi.org/10.1111/srt.13426
[meng]: https://doi.org/10.1186/s12880-022-00839-w
[chopra]: https://doi.org/10.1093/asj/sjv079
[oct]: https://doi.org/10.1038/s41598-023-40340-0
[casa]: https://doi.org/10.1097/dss.0000000000001909
[fore]: https://doi.org/10.1093/asjof/ojaf140
[vero]: https://doi.org/10.4081/ejh.2024.3912
[cadfat]: https://doi.org/10.1002/ca.23331
[hona]: https://doi.org/10.1007/s00414-023-03087-x
[fa]: https://doi.org/10.1111/jocd.70431
[lip]: https://doi.org/10.1093/asj/sjaf192
[zyg]: https://doi.org/10.1007/s00266-024-03876-8
[mass]: https://doi.org/10.1038/s41598-020-71378-z
[oculi]: https://doi.org/10.1111/jocd.70004
[corr]: https://doi.org/10.1097/01.prs.0000282725.61640.e1
