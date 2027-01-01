"""What lies under the skin of the face: layers, muscles, glands, vessels and nerves.

Drawn by us from anatomical descriptions and measured sizes; no atlas was copied.
Numbers with a source are means of adults. Those marked "assumed" join them and are
ours.

Places are on the mean face, seen from in front ("f": mm to the left and below the top)
or from the left ("s": mm to the back and below the top). One side is given and the
other is its mirror. Depths are ("skin", mm under the surface), ("smas", mm under the
superficial fascia) or ("bone", mm above the first hard part).

Sources: docs/product/research/FACE_MODEL.md names them all, with what was measured and
on whom.
"""

# Skin (epidermis and dermis) in mm. Jeong 2023 (99 people) where not said otherwise.
SKIN_MM = [
    (("f", 0, -62), 1.353, "forehead"),
    (("f", 40, -65), 1.310, "forehead, side"),
    (("f", 0, -91), 1.363, "glabella"),
    (("s", -98, -95), 1.390, "temple"),
    (("s", -95, -128), 1.487, "cheekbone"),
    (("f", 24, -158), 1.601, "nasolabial fold"),
    (("f", 28, -174), 1.643, "corner of the mouth"),
    (("f", 0, -198), 1.675, "chin"),
    (("f", 29, -102), 0.80, "upper lid (Meng 2022)"),
    (("f", 29, -114), 0.80, "lower lid (Meng 2022)"),
    (("f", 0, -122), 1.175, "bridge of the nose (Meng 2022)"),
    (("f", 0, -142), 1.338, "tip of the nose (Chopra 2015)"),
    (("f", 0, -160), 1.496, "upper lip (Chopra 2015)"),
    (("s", -95, -212), 1.158, "below the jaw (Meng 2022)"),
    (("f", 46, -160), 1.45, "assumed"),
    (("s", -75, -165), 1.40, "assumed"),
    (("s", -20, -70), 1.5, "assumed"),
    (("s", -60, -235), 1.2, "assumed"),
]
# Epidermis with its horny layer, by optical coherence tomography (Bonnier 2023).
EPIDERMIS_UM = [
    (("s", -98, -95), 67.8, "temple"),
    (("s", -95, -128), 60.5, "cheekbone"),
    (("s", -95, -200), 68.2, "lower jaw"),
    (("f", 0, -62), 66.0, "assumed"),
    (("f", 29, -102), 50.0, "assumed"),
    (("f", 0, -140), 66.0, "assumed"),
    (("f", 0, -198), 68.0, "assumed"),
]
# Depth of the superficial fascia (SMAS, galea, temporoparietal fascia) in mm.
SMAS_MM = [
    (("s", -85, -160), 4.25, "over the masseter (Casabona 2019)"),
    (("s", -110, -165), 4.82, "cheek in front of it (Casabona 2019)"),
    (("s", -85, -127), 3.90, "cheekbone: skin and 2.4 of fat (Veronese 2024)"),
    (("f", 0, -62), 2.06, "forehead: skin and 0.71 of fat (Zhuang 2025)"),
    (("f", 38, -66), 2.02, "forehead, side: the same"),
    (("f", 27, -84), 2.72, "above the brow: skin and 1.37 (Veronese 2024)"),
    (("f", 0, -118), 2.5, "bridge of the nose: skin and up to 1.61 (Kim 2019)"),
    (("f", 29, -102), 0.95, "upper lid, assumed"),
    (("f", 29, -114), 1.05, "lower lid, assumed"),
    (("f", 29, -124), 2.4, "assumed"),
    (("f", 32, -140), 5.2, "assumed"),
    (("s", -98, -95), 3.4, "assumed"),
    (("f", 0, -141), 2.2, "assumed"),
    (("f", 0, -160), 3.0, "assumed"),
    (("f", 0, -198), 3.6, "assumed"),
    (("f", 26, -165), 4.9, "assumed"),
    (("s", -95, -215), 3.71, "side of the neck (Casabona 2019)"),
    (("s", -60, -235), 3.71, "side of the neck (Casabona 2019)"),
    (("s", -20, -70), 3.6, "assumed"),
    (("f", 0, -184), 3.0, "assumed"),
]
LID_RING = [
    (15.0, -109),
    (20, -101.5),
    (29, -98.5),
    (38, -101.5),
    (43.5, -108),
    (38, -115),
    (29, -117),
    (20, -114.5),
]

BANDS = {
    "frontalis": dict(
        path=[
            ("f", 28, -89, ("smas", 1.0)),
            ("f", 29, -72, ("smas", 0.9)),
            ("f", 31, -52, ("smas", 0.9)),
            ("f", 31, -33, ("smas", 0.9)),
            ("f", 30, -18, ("smas", 0.7)),
        ],
        width=[22, 23.5, 24, 23, 19],
        thick=[1.6, 1.5, 1.2, 0.9, 0.5],
        m=15,
    ),
    "procerus": dict(
        path=[
            ("f", 2.6, -117, ("bone", 1.2)),
            ("f", 2.8, -107, ("smas", 0.9)),
            ("f", 3.5, -97, ("smas", 0.8)),
            ("f", 4.5, -85, ("skin", 2.2)),
        ],
        width=[2.4, 2.8, 3.4, 4.0],
        thick=[1.0, 1.4, 1.4, 0.7],
    ),
    # From 2.9 to 43.3 mm beside the nasion and 32.6 mm above it (Janis 2007, 25 heads).
    "corrugator": dict(
        path=[
            ("f", 7, -96.5, ("bone", 1.1)),
            ("f", 16, -91.5, ("bone", 1.5)),
            ("f", 27, -84, ("smas", 1.9)),
            ("f", 39, -78.5, ("skin", 2.2)),
        ],
        width=[3.2, 5.0, 6.5, 5.5],
        thick=[1.6, 2.2, 1.8, 0.7],
    ),
    "nasalis": dict(
        path=[
            ("f", 17.5, -149, ("bone", 1.2)),
            ("f", 15.5, -137, ("smas", 0.8)),
            ("f", 9, -129, ("smas", 0.6)),
            ("f", 1.0, -126, ("smas", 0.3)),
        ],
        width=[2.6, 3.8, 5.2, 5.6],
        thick=[1.6, 1.5, 1.0, 0.5],
    ),
    "levator labii superioris alaeque nasi": dict(
        path=[
            ("f", 10.5, -111, ("bone", 1.1)),
            ("f", 13.5, -123, ("smas", 1.0)),
            ("f", 17.5, -136, ("smas", 1.0)),
            ("f", 20, -148, ("smas", 0.8)),
            ("f", 19, -159, ("skin", 3.6)),
        ],
        width=[1.8, 2.6, 3.2, 4.0, 4.2],
        thick=[1.2, 1.8, 1.8, 1.6, 0.9],
    ),
    "levator labii superioris": dict(
        path=[
            ("f", 29, -126.5, ("bone", 1.4)),
            ("f", 26.5, -139, ("smas", 1.9)),
            ("f", 23, -150, ("smas", 1.5)),
            ("f", 17, -161, ("skin", 3.8)),
        ],
        width=[9.5, 7.5, 6.0, 5.0],
        thick=[1.8, 2.2, 2.0, 1.0],
    ),
    "zygomaticus minor": dict(
        path=[
            ("f", 41, -131, ("bone", 1.4)),
            ("f", 35, -143, ("smas", 1.4)),
            ("f", 28, -154, ("smas", 1.2)),
            ("f", 20, -163, ("skin", 4.0)),
        ],
        width=[2.8, 2.8, 2.8, 2.6],
        thick=[1.6, 2.0, 1.8, 1.0],
    ),
    # Magnetic resonance of 34 people: 44.8 mm long, 7.2, 9.0 and 13.5 wide, 3.2, 3.8
    # and 3.7 thick. Widths here are half of that.
    "zygomaticus major": dict(
        path=[
            ("f", 51.0, -135.5, ("bone", 1.9)),
            ("f", 44.5, -148, ("smas", 2.2)),
            ("f", 36, -161, ("smas", 2.2)),
            ("f", 28, -172, ("skin", 7.0)),
        ],
        width=[3.6, 4.5, 5.6, 6.7],
        thick=[3.2, 3.8, 3.8, 3.7],
    ),
    "levator anguli oris": dict(
        path=[
            ("f", 21, -143, ("bone", 1.5)),
            ("f", 23, -152, ("bone", 3.0)),
            ("f", 25, -161, ("skin", 8.6)),
            ("f", 27, -171, ("skin", 8.6)),
        ],
        width=[6.0, 5.4, 4.6, 3.8],
        thick=[1.8, 2.4, 2.4, 1.6],
    ),
    "buccinator": dict(
        path=[
            ("s", -98, -172, ("bone", 2.2)),
            ("s", -108, -172, ("bone", 2.6)),
            ("f", 36, -173, ("bone", 3.0)),
            ("f", 27, -174, ("skin", 9.6)),
        ],
        width=[13, 13, 11, 6],
        thick=[2.0, 2.6, 2.8, 2.0],
    ),
    "risorius": dict(
        path=[
            ("s", -101, -174, ("smas", 0.5)),
            ("s", -112, -175, ("smas", 0.7)),
            ("f", 29, -174.5, ("skin", 5.8)),
        ],
        width=[6.5, 4.6, 3.0],
        thick=[0.7, 1.1, 1.0],
    ),
    "depressor anguli oris": dict(
        path=[
            ("f", 23, -202, ("bone", 1.6)),
            ("f", 26.5, -193, ("smas", 1.2)),
            ("f", 28, -184, ("smas", 1.3)),
            ("f", 27.5, -175, ("skin", 6.2)),
        ],
        width=[10.0, 7.5, 5.4, 3.6],
        thick=[1.2, 1.8, 2.0, 1.5],
    ),
    "depressor labii inferioris": dict(
        path=[
            ("f", 17.5, -201, ("bone", 1.5)),
            ("f", 15, -194, ("bone", 3.0)),
            ("f", 11.5, -186, ("skin", 4.4)),
        ],
        width=[7.0, 6.4, 5.6],
        thick=[1.4, 2.0, 1.2],
    ),
    "mentalis": dict(
        path=[
            ("f", 4.5, -187.5, ("bone", 1.5)),
            ("f", 6.0, -194, ("bone", 3.8)),
            ("f", 7.0, -202, ("skin", 2.8)),
        ],
        width=[3.0, 5.0, 5.8],
        thick=[2.2, 4.2, 2.2],
    ),
    "depressor septi nasi": dict(
        path=[
            ("f", 4.5, -163, ("bone", 1.4)),
            ("f", 3.2, -157, ("bone", 3.0)),
            ("f", 2.4, -152, ("skin", 3.0)),
        ],
        width=[2.4, 2.2, 1.8],
        thick=[1.2, 1.5, 1.0],
        n=16,
    ),
    "platysma": dict(
        path=[
            ("s", -76, -236, ("smas", 0.6)),
            ("s", -88, -219, ("smas", 0.6)),
            ("s", -97, -204, ("smas", 0.5)),
            ("s", -101, -190, ("smas", 0.4)),
            ("s", -101, -179, ("smas", 0.3)),
        ],
        width=[24, 25, 23, 20, 15],
        thick=[1.4, 1.4, 1.3, 1.1, 0.6],
        m=15,
    ),
}
RINGS = {
    "orbicularis oculi": dict(
        inner=[
            (k, a, z)
            for k, a, z in [
                ("f", 15.2, -109),
                ("f", 21, -109.6),
                ("f", 29, -110.6),
                ("f", 37, -109.6),
                ("f", 42.5, -108),
                ("f", 37, -107.4),
                ("f", 29, -108.0),
                ("f", 21, -108.2),
            ]
        ],
        outer=[
            ("f", 9.5, -110),
            ("f", 15, -125),
            ("f", 29, -136),
            ("f", 47, -131),
            ("f", 56, -110),
            ("f", 46, -92),
            ("f", 28, -87),
            ("f", 13, -95),
        ],
        depth=[("smas", 0.5), ("smas", 0.9)],
        thick=[0.9, 1.3, 1.56, 1.56, 0.8],
        m=12,
    ),
    "orbicularis oris": dict(
        inner=[
            ("f", 23.5, -173),
            ("f", 12, -171.4),
            ("f", 0, -171.0),
            ("f", -12, -171.4),
            ("f", -23.5, -173),
            ("f", -12, -174.2),
            ("f", 0, -174.6),
            ("f", 12, -174.2),
        ],
        outer=[
            ("f", 31, -173),
            ("f", 20, -157),
            ("f", 0, -155),
            ("f", -20, -157),
            ("f", -31, -173),
            ("f", -19, -189),
            ("f", 0, -190),
            ("f", 19, -189),
        ],
        depth=[("skin", 4.2), ("skin", 4.6)],
        thick=[3.0, 3.0, 2.4, 1.2],
        single=True,
        n=96,
    ),
}
# Bodies with an outline, seen from the left. `top` is the depth of the upper side at
# two places along y; `thick` the largest thickness; the edge thins out over `edge` mm.
REGIONS = {
    "temporalis": dict(
        line=[
            (-119, -97),
            (-112, -75),
            (-100, -54),
            (-80, -41),
            (-54, -39),
            (-30, -50),
            (-15, -72),
            (-15, -92),
            (-32, -100),
            (-52, -104),
            (-64, -110),
            (-76, -118),
            (-84, -128),
            (-88, -138),
            (-95, -138),
            (-101, -124),
            (-112, -115),
        ],
        top=(("smas", 2.8), ("smas", 2.6)),
        thick=22.0,
        edge=16.0,
        on_bone=True,
        to=(-93, -142),
    ),
    "masseter": dict(
        line=[
            (-111, -141),
            (-98, -133.5),
            (-82, -130),
            (-67, -131),
            (-65, -146),
            (-63, -161),
            (-64, -173),
            (-70, -181.5),
            (-82, -186.5),
            (-92, -189),
            (-98, -182),
            (-101, -168),
            (-106, -153),
        ],
        top=(("smas", 2.2), ("smas", 5.2)),
        thick=14.9,
        edge=6.0,
        to=(-80, -230),
    ),
    "buccal fat pad": dict(
        line=[
            (-100, -146),
            (-111, -148),
            (-119, -156),
            (-119, -167),
            (-111, -174),
            (-102, -172),
            (-97, -160),
        ],
        top=(("smas", 4.6), ("smas", 7.0)),
        thick=8.0,
        edge=7.0,
        group="fat",
        to=None,
    ),
    "parotid gland": dict(
        line=[
            (-61, -129),
            (-75, -132.5),
            (-88, -140),
            (-90, -149),
            (-83, -162),
            (-74, -176),
            (-65, -184),
            (-61.5, -178),
            (-60.5, -160),
            (-60.5, -144),
        ],
        top=(("smas", 0.5), ("smas", 0.7)),
        thick=5.0,
        edge=12.0,
        group="gland",
        to=None,
    ),
}
DUCTS = {
    "parotid duct": dict(
        path=[
            ("s", -85, -145.5, ("smas", 1.4)),
            ("s", -98, -148, ("smas", 1.3)),
            ("s", -107, -151, ("smas", 2.4)),
            ("s", -112, -156, ("bone", 5.0)),
        ],
        radius=[1.1, 1.2, 1.0],
    )
}
# Facial artery: depth 6.27, 7.95 and 8.04 mm at the jaw, the corner of the mouth and
# the wing of the nose; 2.14, 1.71 and 1.46 mm wide (meta-analysis). Radii in mm.
ARTERIES = {
    "facial artery": dict(
        path=[
            ("s", -84, -216, ("skin", 11.0)),
            ("s", -92, -207, ("skin", 8.0)),
            ("s", -101, -200, ("skin", 6.27)),
            ("s", -108, -190, ("skin", 7.4)),
            ("s", -115, -180, ("skin", 8.3)),
            ("f", 34, -172, ("skin", 7.95)),
            ("f", 29, -161, ("skin", 8.3)),
            ("f", 22.5, -149, ("skin", 8.04)),
        ],
        radius=[1.07, 1.07, 1.0, 0.93, 0.855, 0.8, 0.73],
    ),
    "angular artery": dict(
        path=[
            ("f", 22.5, -149, ("skin", 8.04)),
            ("f", 18.5, -138, ("skin", 5.8)),
            ("f", 15.0, -125, ("smas", 1.9)),
            ("f", 12.0, -113, ("smas", 1.2)),
            ("f", 11.5, -106, ("smas", 1.0)),
        ],
        radius=[0.73, 0.55, 0.4],
    ),
    # Those of the lips: 4.6 to 4.9 mm deep (meta-analysis), mostly in the red of the lip.
    "superior labial artery": dict(
        path=[
            ("f", 33, -169.5, ("skin", 8.1)),
            ("f", 24, -168, ("skin", 6.0)),
            ("f", 13, -167.5, ("skin", 4.75)),
            ("f", 0.5, -168, ("skin", 4.75)),
        ],
        radius=[0.6, 0.5, 0.4],
    ),
    "inferior labial artery": dict(
        path=[
            ("s", -116, -179, ("skin", 8.3)),
            ("f", 25, -180, ("skin", 6.5)),
            ("f", 13, -180.5, ("skin", 4.9)),
            ("f", 0.5, -181, ("skin", 4.75)),
        ],
        radius=[0.6, 0.5, 0.4],
    ),
    "lateral nasal artery": dict(
        path=[
            ("f", 21.5, -146.5, ("skin", 7.2)),
            ("f", 16.5, -140, ("skin", 3.0)),
            ("f", 10, -136.5, ("skin", 2.2)),
            ("f", 3, -137, ("skin", 2.0)),
        ],
        radius=[0.5, 0.4, 0.3],
    ),
    "dorsal nasal artery": dict(
        path=[
            ("f", 12.5, -104, ("smas", 1.5)),
            ("f", 7, -110, ("smas", 0.6)),
            ("f", 4.2, -121, ("smas", 0.4)),
            ("f", 3.4, -133, ("smas", 0.3)),
        ],
        radius=[0.45, 0.4, 0.3],
    ),
    "supratrochlear artery": dict(
        path=[
            ("f", 15, -98, ("bone", 1.2)),
            ("f", 14, -90, ("bone", 1.6)),
            ("f", 13, -79, ("smas", 0.3)),
            ("f", 12.5, -60, ("smas", -0.2)),
            ("f", 13, -38, ("smas", -0.2)),
        ],
        radius=[0.5, 0.45, 0.3],
    ),
    "supraorbital artery": dict(
        path=[
            ("f", 24.5, -94, ("bone", 1.0)),
            ("f", 25.5, -84, ("bone", 1.2)),
            ("f", 27, -70, ("smas", 0.4)),
            ("f", 29, -52, ("smas", -0.2)),
            ("f", 31, -32, ("smas", -0.2)),
        ],
        radius=[0.5, 0.45, 0.3],
    ),
    "superficial temporal artery": dict(
        path=[
            ("s", -63, -158, ("skin", 13.0)),
            ("s", -61.5, -142, ("skin", 9.0)),
            ("s", -62, -128, ("smas", 0.6)),
            ("s", -64, -112, ("smas", 0.0)),
            ("s", -66, -98, ("smas", 0.0)),
        ],
        radius=[1.2, 1.1, 1.0],
    ),
    "frontal branch of the superficial temporal artery": dict(
        path=[
            ("s", -66, -98, ("smas", 0.0)),
            ("s", -74, -87, ("smas", 0.0)),
            ("s", -90, -76, ("smas", -0.1)),
            ("s", -106, -62, ("smas", -0.1)),
            ("s", -117, -45, ("smas", -0.1)),
        ],
        radius=[0.9, 0.7, 0.4],
    ),
    "parietal branch of the superficial temporal artery": dict(
        path=[
            ("s", -66, -98, ("smas", 0.0)),
            ("s", -61, -82, ("smas", 0.0)),
            ("s", -55, -60, ("smas", 0.0)),
            ("s", -47, -35, ("smas", 0.0)),
        ],
        radius=[0.9, 0.7, 0.4],
    ),
    "transverse facial artery": dict(
        path=[
            ("s", -62, -143, ("skin", 9.5)),
            ("s", -74, -140, ("smas", 2.0)),
            ("s", -92, -142, ("smas", 1.8)),
            ("s", -109, -147, ("smas", 1.8)),
        ],
        radius=[0.6, 0.5, 0.35],
    ),
    "infraorbital artery": dict(
        path=[
            ("f", 26, -133, ("bone", 0.9)),
            ("f", 25, -141, ("bone", 2.4)),
            ("f", 22, -152, ("skin", 7.6)),
            ("f", 18, -160, ("skin", 5.5)),
        ],
        radius=[0.5, 0.4, 0.3],
    ),
    "mental artery": dict(
        path=[
            ("f", 17.5, -193, ("bone", 0.9)),
            ("f", 14, -189.5, ("bone", 3.0)),
            ("f", 9, -185, ("skin", 5.0)),
        ],
        radius=[0.45, 0.35, 0.3],
    ),
    "zygomaticofacial artery": dict(
        path=[
            ("f", 44, -126, ("bone", 0.9)),
            ("f", 45, -132, ("smas", 1.2)),
            ("f", 44, -138, ("smas", 0.2)),
        ],
        radius=[0.35, 0.3, 0.25],
    ),
}
VEINS = {
    "facial vein": dict(
        path=[
            ("f", 10.5, -105, ("smas", 0.9)),
            ("f", 14.5, -121, ("smas", 1.6)),
            ("f", 22, -134, ("smas", 2.2)),
            ("f", 32, -147, ("smas", 3.0)),
            ("f", 41, -161, ("smas", 3.2)),
            ("s", -112, -177, ("smas", 3.0)),
            ("s", -101, -192, ("smas", 2.4)),
            ("s", -91, -206, ("smas", 2.6)),
            ("s", -82, -217, ("smas", 4.5)),
        ],
        radius=[0.7, 0.9, 1.2, 1.3, 1.4],
    ),
    "superficial temporal vein": dict(
        path=[
            ("s", -50, -45, ("smas", -0.1)),
            ("s", -57, -72, ("smas", -0.1)),
            ("s", -61, -98, ("smas", 0.0)),
            ("s", -58.5, -126, ("smas", 0.6)),
            ("s", -59, -142, ("skin", 10.0)),
        ],
        radius=[0.6, 0.9, 1.1],
    ),
    "retromandibular vein": dict(
        path=[
            ("s", -59, -142, ("skin", 10.0)),
            ("s", -60, -160, ("skin", 13.0)),
            ("s", -63, -180, ("skin", 11.0)),
            ("s", -70, -202, ("skin", 8.0)),
        ],
        radius=[1.2, 1.4, 1.4],
    ),
    "supratrochlear vein": dict(
        path=[
            ("f", 10.5, -105, ("smas", 0.9)),
            ("f", 8.5, -92, ("smas", 0.0)),
            ("f", 7.5, -72, ("smas", -0.2)),
            ("f", 9, -45, ("smas", -0.2)),
        ],
        radius=[0.8, 0.7, 0.5],
    ),
    "supraorbital vein": dict(
        path=[
            ("f", 10.5, -105, ("smas", 0.9)),
            ("f", 17, -93, ("smas", 1.4)),
            ("f", 32, -87, ("smas", 1.2)),
            ("f", 47, -88, ("smas", 0.6)),
        ],
        radius=[0.7, 0.6, 0.4],
    ),
}
NERVES = {
    "facial nerve, temporal branch": dict(
        path=[
            ("s", -61, -150, ("skin", 14.0)),
            ("s", -67, -139, ("smas", 3.2)),
            ("s", -79, -126, ("smas", 0.9)),
            ("s", -95, -112, ("smas", 0.7)),
            ("s", -110, -98, ("smas", 0.8)),
            ("f", 50, -84, ("smas", 1.7)),
        ],
        radius=[0.7, 0.5, 0.35],
    ),
    "facial nerve, zygomatic branch": dict(
        path=[
            ("s", -61, -150, ("skin", 14.0)),
            ("s", -72, -141, ("smas", 3.6)),
            ("s", -89, -134, ("smas", 2.6)),
            ("s", -106, -128, ("smas", 2.2)),
            ("f", 46, -121, ("smas", 1.9)),
        ],
        radius=[0.7, 0.5, 0.35],
    ),
    "facial nerve, upper buccal branch": dict(
        path=[
            ("s", -61, -150, ("skin", 14.0)),
            ("s", -74, -148, ("smas", 3.8)),
            ("s", -92, -147, ("smas", 2.2)),
            ("s", -110, -149, ("smas", 3.0)),
            ("f", 30, -150, ("smas", 3.2)),
        ],
        radius=[0.7, 0.5, 0.35],
    ),
    "facial nerve, lower buccal branch": dict(
        path=[
            ("s", -61, -150, ("skin", 14.0)),
            ("s", -72, -156, ("smas", 3.8)),
            ("s", -90, -162, ("smas", 2.2)),
            ("s", -108, -167, ("smas", 3.0)),
            ("f", 35, -169, ("smas", 3.4)),
        ],
        radius=[0.7, 0.5, 0.35],
    ),
    "facial nerve, marginal mandibular branch": dict(
        path=[
            ("s", -61, -150, ("skin", 14.0)),
            ("s", -65, -168, ("smas", 4.0)),
            ("s", -74, -186, ("smas", 1.6)),
            ("s", -90, -198, ("smas", 1.2)),
            ("s", -107, -200, ("smas", 1.3)),
            ("f", 24, -194, ("smas", 2.4)),
        ],
        radius=[0.7, 0.5, 0.35],
    ),
    "facial nerve, cervical branch": dict(
        path=[
            ("s", -61, -150, ("skin", 14.0)),
            ("s", -64, -175, ("smas", 4.0)),
            ("s", -70, -198, ("smas", 1.5)),
            ("s", -80, -220, ("smas", 1.3)),
        ],
        radius=[0.7, 0.5, 0.35],
    ),
    "supraorbital nerve": dict(
        path=[
            ("f", 23, -94, ("bone", 0.9)),
            ("f", 23.5, -83, ("bone", 1.0)),
            ("f", 24, -68, ("smas", 0.7)),
            ("f", 25, -48, ("smas", 0.1)),
            ("f", 26, -28, ("smas", 0.0)),
        ],
        radius=[0.7, 0.5, 0.35],
    ),
    "supratrochlear nerve": dict(
        path=[
            ("f", 17, -98, ("bone", 0.9)),
            ("f", 16.5, -89, ("bone", 1.2)),
            ("f", 16, -75, ("smas", 0.6)),
            ("f", 16, -52, ("smas", 0.0)),
        ],
        radius=[0.5, 0.4, 0.3],
    ),
    "infraorbital nerve": dict(
        path=[
            ("f", 27, -133, ("bone", 0.9)),
            ("f", 27.5, -142, ("bone", 2.0)),
            ("f", 25, -153, ("skin", 7.8)),
            ("f", 20, -162, ("skin", 5.6)),
        ],
        radius=[0.9, 0.7, 0.4],
    ),
    "mental nerve": dict(
        path=[
            ("f", 18.5, -193, ("bone", 0.9)),
            ("f", 16, -188, ("bone", 2.6)),
            ("f", 12, -183, ("skin", 5.2)),
        ],
        radius=[0.7, 0.5, 0.35],
    ),
}

KOREAN = {
    "frontalis": "이마근",
    "procerus": "눈살근",
    "corrugator": "눈썹주름근",
    "nasalis": "코근",
    "levator labii superioris alaeque nasi": "위입술콧방울올림근",
    "levator labii superioris": "위입술올림근",
    "zygomaticus minor": "작은광대근",
    "zygomaticus major": "큰광대근",
    "levator anguli oris": "입꼬리올림근",
    "buccinator": "볼근",
    "risorius": "입꼬리당김근",
    "depressor anguli oris": "입꼬리내림근",
    "depressor labii inferioris": "아랫입술내림근",
    "mentalis": "턱끝근",
    "depressor septi nasi": "코중격내림근",
    "platysma": "넓은목근",
    "temporalis": "관자근",
    "masseter": "깨물근",
    "orbicularis oculi": "눈둘레근",
    "orbicularis oris": "입둘레근",
    "buccal fat pad": "볼지방체",
    "parotid gland": "귀밑샘",
    "parotid duct": "귀밑샘관",
    "facial artery": "얼굴동맥",
    "angular artery": "눈구석동맥",
    "superior labial artery": "위입술동맥",
    "inferior labial artery": "아래입술동맥",
    "lateral nasal artery": "가쪽코동맥",
    "dorsal nasal artery": "콧등동맥",
    "supratrochlear artery": "도르래위동맥",
    "supraorbital artery": "눈확위동맥",
    "superficial temporal artery": "얕은관자동맥",
    "frontal branch of the superficial temporal artery": "얕은관자동맥 이마가지",
    "parietal branch of the superficial temporal artery": "얕은관자동맥 마루가지",
    "transverse facial artery": "가로얼굴동맥",
    "infraorbital artery": "눈확아래동맥",
    "mental artery": "턱끝동맥",
    "zygomaticofacial artery": "광대얼굴동맥",
    "facial vein": "얼굴정맥",
    "superficial temporal vein": "얕은관자정맥",
    "retromandibular vein": "아래턱뒤정맥",
    "supratrochlear vein": "도르래위정맥",
    "supraorbital vein": "눈확위정맥",
    "facial nerve, temporal branch": "얼굴신경 관자가지",
    "facial nerve, zygomatic branch": "얼굴신경 광대가지",
    "facial nerve, upper buccal branch": "얼굴신경 위볼가지",
    "facial nerve, lower buccal branch": "얼굴신경 아래볼가지",
    "facial nerve, marginal mandibular branch": "얼굴신경 턱모서리가지",
    "facial nerve, cervical branch": "얼굴신경 목가지",
    "supraorbital nerve": "눈확위신경",
    "supratrochlear nerve": "도르래위신경",
    "infraorbital nerve": "눈확아래신경",
    "mental nerve": "턱끝신경",
}
