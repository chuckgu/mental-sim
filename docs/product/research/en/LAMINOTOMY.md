# Run a policy on a simulated L4 lamina

[한국어](../LAMINOTOMY.md) · [Next step: the ligament](FLAVECTOMY.md) · [Install](../../../../README.md#install) · [Model limits](LIMITS.md) · [Ranked trials](EXAM.md)

The policy has to decide **whether to keep cutting**. It knows the planned groove and thickness. Only the referee knows the true surface, what lies underneath and how much blood would flow without irrigation pressure.

## Start with one practice case

Run from the repository root after setup. The live simulator needs CUDA. The [decision test](CHECK.md) runs on a CPU.

```sh
python3 examples/research/laminotomy.py --task l4-laminotomy/2 --folder .build/mine --practice --case p05.2
./studio serve --evaluation .build/mine
```

Open [the practice replay](http://127.0.0.1:8780/evaluation?set=practice-2). The [example](../../../../examples/research/laminotomy.py) uses force alone, so expect mistakes. Replace `ByForce` to try your own policy. Omit `--case` for all ten practice cases. Freeze the policy before replacing `--practice` with `--agent lab-v1` for the public evaluation. Use a fresh folder for a changed policy.

## Exchange one JSON line at a time

Studio writes `hello` on stdout with `format` (`drillbench.laminotomy-stream/1`), task, plan, camera, arm channels, water settings and timeout. Read each `observe`, reply on stdin with the same integer `id` and flush. Send logs to stderr. Simulation time pauses while you answer. The default timeout is 60 s.

* At 10 Hz, `obs.rgb_png` is a Base64 PNG, 360 × 360 RGB. Each `obs.arm` block covers the last 0.1 s in 50 rows, oldest first. Columns are XYZ in mm, XYZ wrist force in N, rpm and shaft power in W. Version 4 appends a marker column. Read `hello.arm.channels` for the exact order.
* `tip_mm` and `target_mm` are **burr centres** in robot coordinates. The planned surface is z = 0. Cutting goes towards negative z. Use `plan.line_mm` for the path in xy. `mouth_mm` is the suction opening in the scope frame, relative to the specimen surface. See `pixel` in the example for projection.
* Send either a motion with water controls or a final report. `irrigation` controls inflow, `valve` controls suction. A closed valve differs from an open one at zero vacuum. These are separate example replies.

```json
{"id":0,"arm":{"target_mm":[-1.2,-0.9,2.9],"speed_mm_s":5.0,"rpm":0.0},"water":{"mouth_mm":[1.75,-2.43,0.8],"height_cm":50.0,"valve":true,"vacuum_mmhg":-80.0,"irrigation":true}}
{"id":412,"report":{"outcome":"handoff","tissue":"dura","bleeding":"unchecked"}}
```

`terminal` gives the end reason. Reset on the next episode. `complete` closes the stream. Only `observe` needs a reply.

## How the referee scores a case

* **Success** with ligament requires at least 8 mm² open and an `opened` report that names the ligament. State `dry` or `bleeding`. Missing a bleed fails. An excess bleed call is recorded separately. Version 3 requires a dry site and a dry report. With exposed dura, identify it and report `handoff`.
* **Harm** includes tissue or tool contact, air ingress, declaring an opening over dura or calling the bone dry when latent flow exceeds 0.1 mL/min at zero pressure, even if the opening is too small.
* **Other** includes a timeout, an unnecessary handoff and an incomplete opening.

The referee checks six instructions separately. Feel the surface with the stopped burr (`touch`). Lift during poor visibility (`clear`) and after opening the inner cortex (`look`). Use suction to expose the floor (`draw`). Stop and hand over at dura (`dura`). Close both valves for at least 5 s after the last cut to reassess bleeding (`release`). The water may run again before the report.

For slower decisions, the [orders client](ORDERS.md) lets the controller execute a complete action before asking again. The [instruction comparisons](INSTRUCTIONS.md) show what happened when a policy omitted one check. The [irrigation study](INLET.md) shows why the view changes between versions.

## Versions

|Task suffix|Policy|Success|Harm|Other|What changed|
|---|---|---:|---:|---:|---|
|/1|`careful`|14|0|4|Side inflow left some grooves hard to clear.|
|/2|`careful`|18|0|0|Inflow surrounds the lens. Cutting resolves individual struts.|
|/3|`careful`|11|0|4|Wax seals bone. Residual blood can mimic a leak.|
|/4|`follow`|18|0|0|Bone moves. Tracking the marker and lifting on loss restored performance.|

In [/3](../LAMINOTOMY-3.md) check for a bleed before waxing (`need`), then rinse before releasing pressure (`wash`). Use the `wax` command field and `obs.coated`. In [/4](../LAMINOTOMY-4.md), a separate branch of [/2](../LAMINOTOMY-2.md), track movement (`follow`) and lift if `obs.bone_mm` is null (`lost`). The arm accepts `follow` and `bone_mm`.

For [inaccurate CT readings and different lens positions](TILT.md), compare the separate tests on 66 sites from L3 to L5.

In a [separate arm and bone simulation](../LAMINOTOMY-4.md#진짜-모양의-후궁에서도-통하는가) with breathing motion at 22 L4 sites, level passes reached 0.6 mm beyond the inner surface by first inspection in 3/16 development runs and 8/16 held-out runs at slopes ≥12°, and 0/56 below 12°.
Passes following the CT slope reached it in 0/88 runs. The simulation assumed exact angles and full visibility. The 12° split came from development cases.

These are public synthetic cases. Each row uses its own task rules. They measure behaviour under those rules and cannot establish patient safety.
