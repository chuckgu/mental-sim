"""Inspect the two original ACT report outputs on the ten recorded practice cases.

The saved series is [time_s, opened, handoff] at 10 Hz, before clipping.
No simulator, second optimization, test patients or alternate thresholds.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from . import act, batches, features, records, study, validation


def measure(teacher, raw):
    trial = validation.trial(teacher, raw)
    if trial["teacher_s"] is None:
        raise ValueError("A teacher report must end each practice trajectory")
    reports = raw[:, 13:15]
    return dict(
        teacher_s=trial["teacher_s"],
        outcome=trial["teacher"]["outcome"],
        at_teacher=reports[-1].tolist(),
        maximum=reports.max(axis=0).tolist(),
        maximum_s=(reports.argmax(axis=0) / 10).tolist(),
        first_s=trial["predicted_s"],
        early=trial["early"],
        missing=trial["missing"],
        timely=trial["timely"],
        series=np.column_stack((np.arange(len(raw)) / 10, reports)).tolist(),
    )


def run(practice, folder, device):
    if batches.key(practice) != records.PRACTICE:
        raise ValueError("Only the ten practice episodes are permitted")
    study.verify_draw(practice, records.PRACTICE, "p", validation.PATIENTS)
    plan = json.loads((folder / "protocol.json").read_text())
    if records.hash_file(practice / "verification.json") != plan["verification"][1]:
        raise ValueError("The practice records changed after the pilot")
    model = folder / "pilot"
    ticket = json.loads((folder / "pilot.json").read_text())
    if study.fingerprint(model) != ticket["full"]:
        raise ValueError("Pilot checkpoint changed")
    train = json.loads((model / "training.json").read_text())
    chosen = study.selected_check(train, *study.PILOT, validation.MAX_UPDATES)
    if chosen["step"] != ticket["best_step"]:
        raise ValueError("Not the original selected checkpoint")
    agent = act.TeacherClone(model, device)
    data = batches.Frames(practice)
    states = batches.for_inference(data, agent.stats)
    normalized = act.predict(agent.policy, data, states, device, train["batch_size"])
    stats = agent.stats[features.ACTION]
    raw = (normalized * stats["std"] + stats["mean"]).numpy()
    if raw.shape != tuple(data.actions.shape):
        raise ValueError("Expected the original direct report outputs")
    rows = {}
    for label, (a, b), old in zip(
        sorted(study.PRACTICE), data.spans, chosen["trials"], strict=True
    ):
        r = measure(data.actions[a:b].numpy(), raw[a:b])
        if r["teacher_s"] != old["teacher_s"] or r["first_s"] != old["predicted_s"]:
            raise ValueError(f"{label} did not reproduce the validation report times")
        rows[label] = r
    return dict(
        step=chosen["step"],
        columns=["time_s", *features.OUTCOME],
        threshold=0.5,
        missing=sum(r["missing"] for r in rows.values()),
        early=sum(r["early"] for r in rows.values()),
        before=sum(
            r["first_s"] is not None and r["first_s"] < r["teacher_s"]
            for r in rows.values()
        ),
        timely=sum(r["timely"] for r in rows.values()),
        cases=rows,
    )


def figure(result):
    """Full histories, all on one scale and aligned at the teacher's report."""
    cases = result["cases"]
    seconds = max(
        10, int(np.ceil(max(r["teacher_s"] for r in cases.values()) / 10)) * 10
    )
    all_values = np.vstack([r["series"] for r in cases.values()])[:, 1:]
    low = min(0.0, float(all_values.min()))
    high = max(1e-6, float(all_values.max()))
    threshold = result["threshold"]
    height = 129 + 62 * len(cases)
    root = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", viewBox=f"0 0 1090 {height}"
    )
    ET.SubElement(
        root, "title"
    ).text = "Original ACT report outputs on recorded practice trajectories"
    ET.SubElement(root, "rect", width="1090", height=str(height), fill="white")
    panel = ET.SubElement(
        root, "g", {"font-family": "system-ui,sans-serif", "font-size": "14"}
    )
    colors = ("#006aa3", "#aa4329")

    def label(x, y, t, color="#193247", size=14):
        ET.SubElement(
            panel, "text", x=str(x), y=str(y), fill=color, **{"font-size": str(size)}
        ).text = t

    def rule(x, y, x2, y2, color):
        ET.SubElement(
            panel, "line", x1=str(x), y1=str(y), x2=str(x2), y2=str(y2), stroke=color
        )

    label(20, 29, f"First report signals at {result['step']:,} updates", size=21)
    label(
        20,
        55,
        f"Raw outputs after undoing normalization. Shared vertical scale {low:.5f} to {high:.5f}. Report threshold {threshold:g}.",
    )
    label(20, 93, "Case")
    label(104, 93, "Teacher")
    label(218, 93, "Seconds relative to the teacher's report")
    label(790, 71, "Peak")
    label(933, 71, "At report")
    for i, (key, color) in enumerate(zip(features.OUTCOME, colors, strict=True)):
        for col in (790, 933):
            label(col + 70 * i, 93, key, color, 13)
    for i, (name, row) in enumerate(cases.items()):
        top = 109 + 62 * i
        label(20, top + 26, name)
        label(104, top + 26, row["outcome"])
        values = np.asarray(row["series"])
        x = 770 + 540 * (values[:, 0] - row["teacher_s"]) / seconds

        def ordinate(v):
            return top + 43 * (high - v) / (high - low)

        for step in range(-seconds, 1, 10):
            mark = 770 + 540 * step / seconds
            rule(mark, top, mark, top + 43, "#dce6ed")
            if i == len(cases) - 1:
                label(mark - 8, top + 64, str(step))
        rule(x[0], ordinate(0), 770, ordinate(0), "#adbfcd")
        if high >= threshold:
            rule(x[0], ordinate(threshold), 770, ordinate(threshold), "#665478")
        for j, color in enumerate(colors):
            y = ordinate(values[:, j + 1])
            points = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y, strict=True))
            ET.SubElement(
                panel,
                "polyline",
                points=points,
                fill="none",
                stroke=color,
                **{"stroke-width": "1.3"},
            )
            label(790 + 70 * j, top + 26, f"{row['maximum'][j]:.4f}", color)
            label(933 + 70 * j, top + 26, f"{row['at_teacher'][j]:.4f}", color)
    return ET.tostring(root, encoding="unicode")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("practice", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    result = run(args.practice, args.study, args.device)
    path = args.study / "report-signals.json"
    study.fixed(path, result)
    path.with_suffix(".svg").write_text(figure(result) + "\n")
    print(
        "case   teacher s   first s   maximum opened/handoff    at teacher opened/handoff"
    )
    for name, row in result["cases"].items():
        values = [*row["maximum"], *row["at_teacher"]]
        print(name, row["teacher_s"], row["first_s"], *(f"{v:.7f}" for v in values))
    print({k: v for k, v in result.items() if k != "cases"})


if __name__ == "__main__":
    main()
