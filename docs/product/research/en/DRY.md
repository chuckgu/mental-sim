# CPU practice on a breathing lamina

[한국어](../DRY.md) · [Install](../../../../README.md#install) · [Full task](LAMINOTOMY.md)

Start in the repository root on Linux with CPython 3.12 and a C++17 `g++` compiler.

```sh
./studio setup --dependencies-only
./studio dry --case p01.4
python3 examples/research/dry.py --case p05.4
```

The first run compiles the contact solver. Warp may print `no CUDA-capable device` on stderr. Practice continues on the CPU. On stdout, expect JSON with `completed` for `follow` and `incomplete` for the [external example](../../../../examples/research/dry.py), which opened only 6.0 mm².

Run `./studio dry --train 24 --policy follow` for 24 new patients drawn with the public demo key. Changing the count changes the draw. `--case` accepts only practice labels `p01.4` through `p10.4` or training labels such as `d01.4` with `--train`. Practice has no leaderboard.

|Feature|`l4-laminotomy/4-dry`|Full version 4|
|---|---|---|
|Mechanics|The same arm, burr, bone, breathing, yielding and marker loss, with a faster contact solve|Original contact solver|
|View|`seen.area_mm2` excludes rays blocked by bone, burr or shaft. `seen.tissue` is `null` until more than 0.2 mm² is visible, then `ligament` or `dura`|Endoscope images with powder and blood|
|Actions and grades|Move the arm and name the tissue. Open at least 8 mm² for ligament or hand over after seeing dura. Tissue contact counts as harm.|Also controls irrigation and suction and checks bleeding reports|

`./studio dry --stdio` uses [JSON Lines](LAMINOTOMY.md#exchange-one-json-line-at-a-time). Every 0.1 s you receive `time_s`, `tip_mm`, 50 `arm` rows 2 ms apart, `bone_mm` and `seen`. Reply with the same `id` and only `arm` or `report` (`outcome` and `tissue`). Read the grades in `complete.practice_results` after all episodes.

## Do the two versions agree on the same patients?

The two versions gave the same grade in **93 of 108** matched episodes. Counts are success / harm / other, in that order. `feel_twice` was added after the [public evaluation](../LAMINOTOMY-4.md), so it has no full-task comparison.

|Policy|CPU|Full|Grades matched|Cases with different grades|
|---|---:|---:|---:|---|
|`force`|2 / 9 / 7|1 / 14 / 3|13/18|02, 03, 05, 06, 08|
|`still`|9 / 6 / 3|5 / 7 / 6|11/18|02, 03, 04, 05, 06, 10, 16|
|`follow`|18 / 0 / 0|18 / 0 / 0|18/18|—|
|`stay`|18 / 0 / 0|18 / 0 / 0|18/18|—|
|`go_on`|16 / 2 / 0|15 / 3 / 0|17/18|16|
|`feel`|16 / 1 / 1|15 / 2 / 1|16/18|06, 08|
|`feel_twice`|17 / 0 / 1|—|—|—|

**Practice success does not guarantee full-task success.** The `still` policy ignores bone motion and disagreed on seven patients. Clear water and tissue labels make inspection easier. The lens counts bone thinner than half a cell (about 0.17 mm) as open. In [`go_on` case c16.4](../../../../benchmarks/dry-comparison.json), `seen.area_mm2` reached 2.62 mm² with just 0.11 mm² fully open.

* `force` c02 opened 8.22 mm² in both runs but missed concealed bleeding on the full task. Cases c03, c05, c06 and c08 ended with the opening too small, and the full task counts them as harm because bleeding bone was reported as dry. Practice has no blood, so it cannot show this mistake. The suction collisions for `feel` c06 and c17 became a timeout and tissue contact respectively.
* The full policies mistook ligament for dura in `still` c02 and c04 and `feel` c08. In practice they continued. c04 hit ligament and the other two succeeded. `still` c03 and c06 identified ligament where the full policy handed over with tissue unknown.
* `still` c10 and c16 and `go_on` c16 handed over before touching dura in practice, yet made contact in the full task. `still` c05 succeeded in the full task and timed out with 5.33 mm² open in practice. Omitting washes and waits changes when the burr meets the moving bone. The public summaries cannot isolate each effect.

Repeating all 16 discrepancies in grade or termination reason with the original solver left practice grades, reports, end times and opening areas unchanged.

Both contact solvers agreed on grade and opening area in all [20 paired trials](../../../../benchmarks/dry-mechanics.json). Maximum differences were 0.000077 mm³ in volume removed and 0.00032 mm in depth with the burr turning. Force differences exceeded 50 mN in 9 of 381,145 samples, peaking at 156 mN during a jam with the burr stopped. [Reproduce and time](../../../../scripts/research/dry_check.py)

[Single-core timings](../../../../benchmarks/dry-timing.json) cover the first 45 s of `force` on `p05.4`, pinned with `taskset`. With compiled kernels cached, simulation took 5.88 s on core 7 (Cortex-X925, up to 3.90 GHz) and 17.97 s on core 3 (Cortex-A725, up to 2.808 GHz), medians of three runs. From process launch to the first observation, add 4.53 s and 8.27 s on first use, or 3.40 s and 5.71 s with the cache. Only core 7 met the 10 s simulation target. Other cores were busy.

In [144 training trials](../../../../benchmarks/dry-training.json), we varied layer depth and load ratio for `follow`. The original (0.30 mm, 0.91) and [chosen setting](../../../../scripts/research/dry_transfer.py) (0.30 mm, 0.80) both scored 24/24 with a median paired saving of 0 s. The last setting (0.40 mm, 0.80) scored 20/24 with four tissue contacts.

**The setting chosen on the CPU did not improve on the original in the full task.** In [30 practice runs with fluid and images](../../../../benchmarks/dry-practice.json), each setting met the same ten patients once. Success/harm/other counts for the original, chosen and last settings were **10/0/0 · 10/0/0 · 9/1/0**. Only the last setting touched tissue, on `p06.4`.

We [added the last setting](../../../../scripts/research/dry_order.py) during training, before reading scores. We compared harm and success first. Only identical grades on every patient allowed a time comparison, with a 1 s margin on the median paired saving among joint successes. The chosen setting saved 9.2 and 18.0 s in two cases, took 2.8 s longer in one and tied in seven. The median saving was 0 s. The last setting was worse in both environments. Use CPU practice to test the policy connection and verify performance on the full task. All three settings used the grader at `1f1855c`.

## When does a CT-shaped opening look large enough?

`./studio dry --laminae` lists both sides of L3, L4 and L5 in seven development CTs, 42 sites in all. Try `./studio dry --lamina 034-L4-L --policy wary --lens head` or pair each site once with drawn breathing, tissue and marker loss using `./studio dry --train 42 --laminae --policy tilted`. Omit both shape options for the flat specimen.

We fitted [two local planes](../CT_LAMINA.md) to [scans](https://doi.org/10.1038/s41597-021-01060-0) from the [VerSe 2020 contributors](https://github.com/anjany/verse#license) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The tool is normal to the outer face. Contact is measured along the inner normal at 0.6 mm for dura and 1.6 mm for ligament. With exact CT readings and the original study's view, depth at the first confirmed opening agreed within 0.00050 mm in [140 checks](../../../../benchmarks/dry-lamina-check.json).

The first `obs.ct` gives central `thickness_mm` and inner slopes `along_deg` and `across_deg`. Along points from the first `line_mm` point to the second, across is 90° clockwise, and positive slopes rise in z. Errors are bounded by 0.5 mm and 5° per angle. Only final results contain `actual`. Include `"lens":"head"` in your first reply for the head end. The default is `tail`. Later, withdraw and stop the burr and send just the current ID and opposite end, e.g. `{"id":17,"lens":"head"}`. The next view comes 10 simulated seconds later, an assumed cost.

`follow` assumes a flat 6 mm plate. `tilted` inclines the passes using CT. `wary` starts thin tilted passes earlier. `peek` cuts level passes and lifts to look between thin layers. Both checking policies hand over on seeing dura. With ligament, they cut 0.6 mm deeper, then use `--area` before each additional 0.3 mm pass.

* `visible` waits for 8 mm² in view. `once` stops after the 0.6 mm pass.
* `estimate` treats about 0.44 times CT thickness as the hidden length of a 6.3 mm groove. `wary` scales area by the fraction of length seen. `peek` adds the predicted hidden opening from CT slope and measured burr depth.
* `opposite` takes a second look from the other end whenever the view falls short. It subtracts potential overlap and gives no credit for a blind central strip.

On `034-L4-L` with `p01.4`, `wary` and the tail lens, the opening reached 8 mm² at 47.8 s. The `visible` policy saw at most 5.53 mm² and kept cutting until it touched ligament at 78.4 s. Both `estimate` and `once` succeeded at 51.3 s.

**Does estimating the hidden opening lead to fewer tissue contacts than counting visible area alone?** We pair both sides of L4 with `p01.4` (ligament, 7 N/mm support) and `p02.4` (dura, 4 N/mm). The [full v4 evaluation](../../../../benchmarks/laminotomy-4.json) used 9.27 N/mm and 5 N/mm. Breathing and marker loss also differ between the two practice cases. This comparison cannot isolate the effect of support stiffness.

Each person counts once after averaging both sides, conditions and lens ends (`follow` and `tilted` use `tail` only). On [seven development CTs](../../../../benchmarks/dry-lamina-development.json), we [choose one rule per policy](../../../../benchmarks/dry-lamina-choice.json) by least harm, then most success, then shortest mean time including failures. On the four held-out CTs we compare each choice with `visible` and `estimate`, running each distinct rule once.

**The default starting view changed after evaluation.** Without `--lens`, `wary` and `peek` look from the end opposite the thin side in the CT reading. A negative `along_deg` selects `head`, otherwise `tail`. An explicit `--lens` takes priority. `follow`, `tilted` and external policies still default to `tail`. The [comparison](../../../../scripts/research/dry_lamina_study.py) below ran both ends separately for `wary` and `peek`. It did not test automatic lens selection. Use revision `07d2f1b` to reproduce the table. The study checks its code fingerprint and rejects revisions with the later change to lens selection.

Before the held-out run we fixed `wary` → `once` and `peek` → `estimate`. For `wary`, `once` and `estimate` gave identical outcomes and times in all 56 development pairs, so the [predefined order](../../../../scripts/research/dry_opening.py) broke the tie. For `peek`, both rules made contact six times, with 46 successes for `estimate` and 41 for `once`. We count people with fewer, equal or more contacts under `estimate` than under `visible` separately for each motion.

### Does estimating the hidden area reduce harm on L4?

All [four held-out people](../../../../benchmarks/dry-lamina-evaluation.json) had fewer contacts under `estimate` than under `visible`. Across 32 runs per rule, contacts fell from 12 to 0 for `wary` and from 16 to 5 for `peek`. These are repeated trials on four people. `wary` with `once` also succeeded in 32/32. We found no advantage to estimating area over a single widening pass for this motion.

All five remaining `peek` contacts occurred with the lens at the head end. Four reached dura before the first tissue identification. On the left side of CT 122, the window reached 8 mm² but at most 0.38 mm² came into view, and the burr touched ligament. Four other `estimate` attempts ended short of 8 mm², all with the lens at the tail end. In this exercise, tilting the layers and stopping after one widening pass led to fewer contacts than waiting for 8 mm² to come into view.

Cells give success / harm / other (%) and mean elapsed time over all attempts. A dash means the comparison was omitted.

|Policy|`--area`|Seven development CTs|Four held-out CTs|
|---|---|---:|---:|
|`follow`|—|7.1 / 0.0 / 92.9 · 51.3 s|25.0 / 0.0 / 75.0 · 52.3 s|
|`tilted`|—|100.0 / 0.0 / 0.0 · 45.7 s|93.8 / 0.0 / 6.2 · 45.2 s|
|`wary`|`visible`|57.1 / 42.9 / 0.0 · 60.7 s|62.5 / 37.5 / 0.0 · 61.7 s|
|`wary`|`once`|100.0 / 0.0 / 0.0 · 50.0 s|100.0 / 0.0 / 0.0 · 50.6 s|
|`wary`|`estimate`|100.0 / 0.0 / 0.0 · 50.0 s|100.0 / 0.0 / 0.0 · 51.3 s|
|`wary`|`opposite`|92.9 / 1.8 / 5.4 · 59.6 s|—|
|`peek`|`visible`|48.2 / 51.8 / 0.0 · 61.9 s|50.0 / 50.0 / 0.0 · 58.1 s|
|`peek`|`once`|73.2 / 10.7 / 16.1 · 51.4 s|—|
|`peek`|`estimate`|82.1 / 10.7 / 7.1 · 52.5 s|71.9 / 15.6 / 12.5 · 51.1 s|
|`peek`|`opposite`|76.8 / 17.9 / 5.4 · 62.3 s|—|
