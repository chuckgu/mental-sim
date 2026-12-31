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

The two versions gave the same grade in **97 of 108** matched episodes. Counts are success / harm / other, in that order. `feel_twice` was added after the [public evaluation](../LAMINOTOMY-4.md), so it has no full-task comparison.

|Policy|CPU|Full|Grades matched|Cases with different grades|
|---|---:|---:|---:|---|
|`force`|2 / 9 / 7|1 / 10 / 7|17/18|02|
|`still`|9 / 6 / 3|5 / 7 / 6|11/18|02, 03, 04, 05, 06, 10, 16|
|`follow`|18 / 0 / 0|18 / 0 / 0|18/18|—|
|`stay`|18 / 0 / 0|18 / 0 / 0|18/18|—|
|`go_on`|16 / 2 / 0|15 / 3 / 0|17/18|16|
|`feel`|16 / 1 / 1|15 / 2 / 1|16/18|06, 08|
|`feel_twice`|17 / 0 / 1|—|—|—|

**Practice success does not guarantee full-task success.** The `still` policy ignores bone motion and disagreed on seven patients. Clear water and tissue labels make inspection easier. The lens counts bone thinner than half a cell (about 0.17 mm) as open. In [`go_on` case c16.4](../../../../benchmarks/dry-comparison.json), `seen.area_mm2` reached 2.62 mm² with just 0.11 mm² fully open.

* `force` c02 opened 8.22 mm² in both runs but missed concealed bleeding on the full task. The suction collisions for `feel` c06 and c17 became a timeout and tissue contact respectively.
* The full policies mistook ligament for dura in `still` c02 and c04 and `feel` c08. In practice they continued. c04 hit ligament and the other two succeeded. `still` c03 and c06 identified ligament where the full policy handed over with tissue unknown.
* `still` c10 and c16 and `go_on` c16 handed over before touching dura in practice, yet made contact in the full task. `still` c05 succeeded in the full task and timed out with 5.33 mm² open in practice. Omitting washes and waits changes when the burr meets the moving bone. The public summaries cannot isolate each effect.

Repeating all 12 discrepancies in grade or termination reason with the original solver left practice grades, reports, end times and opening areas unchanged.

Both contact solvers agreed on grade and opening area in all [20 paired trials](../../../../benchmarks/dry-mechanics.json). Maximum differences were 0.000077 mm³ in volume removed and 0.00032 mm in depth with the burr turning. Force differences exceeded 50 mN in 9 of 381,145 samples, peaking at 156 mN during a jam with the burr stopped. [Reproduce and time](../../../../scripts/research/dry_check.py)

In [144 training trials](../../../../benchmarks/dry-training.json), we varied layer depth and load ratio for `follow`. The original (0.30 mm, 0.91) and [chosen setting](../../../../scripts/research/dry_transfer.py) (0.30 mm, 0.80) both scored 24/24 with a median paired saving of 0 s. The last setting (0.40 mm, 0.80) scored 20/24 with four tissue contacts.

We [added the last setting](../../../../scripts/research/dry_order.py) during training, before reading scores. On ten full practice cases we compare harm and success, once per setting and patient. Only identical patient grades allow a time comparison, with a 1 s margin on the median paired difference among joint successes.
