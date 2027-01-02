# Enter a ranked round

[한국어](../EXAM.md) · [Policy interface](LAMINOTOMY.md) · [Round implementation](../../../../scripts/research/laminotomy_exam.py)

Choose [laminotomy](LAMINOTOMY.md) or [ligament removal](FLAVECTOMY-2.md). The public evaluation cases are visible in this repository. A ranked round draws fresh synthetic cases and gives each entrant one attempt per case. Practice first and freeze your policy before entering.

## As an entrant

Get your agent name, task version, published `notice.json` and connection command from the host. Use the same JSON policy as in practice. On the host machine the example runs as follows.

```sh
python3 examples/research/laminotomy.py --exam "./studio exam run .build/round --agent lab-v1"
```

For a laminotomy policy that chooses [one order at a time](ORDERS.md), use `python3 examples/research/orders.py --exam "./studio exam run .build/round --agent lab-v1 --orders"` after connecting your model. The same cases, grading and one-attempt rule apply.

For a remote round, use the connection the host gives you, for example `--exam "ssh -T exam@host"`. Laminotomy requires CUDA on the simulator host. Ligament removal runs on CPU. Your policy can run elsewhere. Reserve stdout for the protocol.

**Your first reply uses the attempt.** If the connection drops later, the case counts as other. In the laser task it counts as harm if the patient was harmed before that. Reconnect with the same name to resume at the next case. You receive observations and an end reason. The per-case verdicts are released when the host opens the round.

## As the host

After [setup](../../../../README.md#install), create a new directory for each round. Choose the version and case count before issuing invitations.

```sh
./studio exam new .build/round --task l4-laminotomy/2 --patients 18
```

Publish only the notice at this stage. It binds the round to the secret key by a SHA-256 commitment. Protect `key.txt` and the trial directory. Give each team one identity. For remote entrants restrict their SSH key to the exam command for that identity. Do not give entrants a shell on the simulator.

When all entrants have run, add the reference policies, open the round and check the released results.

```sh
./studio exam compare .build/round
./studio exam open .build/round
./studio exam check .build/round
./studio serve --evaluation .build/round
```

Open [the leaderboard and replays](http://127.0.0.1:8780/evaluation). Plain `check` runs on CPU. It reconstructs the draw, checks the commitment and accounting, and recomputes ranks. With recordings it also checks verdicts. For laminotomy, `--again` replays a selected trial on GPU. Keep the simulator, reference code and GPU model fixed during a round.

The installation that made a record and the one that checks it compile the functions of the simulator [in the same order](../../../../drillbench/kernels.py). Before 2 January 2027 that order changed with every installation. With another order the compiler fuses and rounds other products and sums, and some seconds later the powder lies elsewhere. Two installations that were given the same commands differed by up to 0.14 in the transmission of the view. The verdicts of those four operations were the same, but an honest record could have failed the check. With the order fixed, 12 published operations (three of each version) come out bit for bit the same from freshly compiled code. On another GPU model the last digits may differ.

## Rehearse a ligament round on CPU

Start with [version 2](FLAVECTOMY-2.md) after trying the [JavaScript example](../../../../examples/research/robot.mjs) in practice. Use a new private folder for each round. This local rehearsal draws four synthetic patients.

```sh
./studio exam new .build/ligament-round --task l4-flavectomy/2 --patients 4
```

**Before anyone plays**, give the participants only `notice.json`, their assigned name and the connection command. Keep `key.txt`, the whole folder and access to the simulator host private. A real competition also needs a public commitment before the draw. The local command below runs on the host.

```sh
node examples/research/robot.mjs exam run .build/ligament-round --agent visitor-js
./studio exam compare .build/ligament-round --policy plan touch --workers 1
./studio exam rank .build/ligament-round
./studio exam open .build/ligament-round
./studio exam check .build/ligament-round
./studio exam check .build/ligament-round/round.flavectomy-exam-2.json
```

Expect `12 meetings` from four patients and three policies. If interrupted, resume with the same agent name and folder. A patient whose first answer has been received is already counted. Use `rank` to inspect totals. Only `open` releases the key.

**After opening**, send `round.flavectomy-exam-2.json` to other teams. The last command works with this one file alone. It verifies the draw, verdicts and ranks. Checking the folder also verifies instructions and recordings. If a recording is missing, restore the matching `.json` and `.film` from that round's backup. A public table cannot reconstruct a missing replay.

Stop the practice server and run `./studio serve --evaluation .build/ligament-round`. In [the round replay](http://127.0.0.1:8780/evaluation?set=flavectomy-exam-2) choose a row for `visitor-js`, then `touch` or `plan` for comparison. Pause before a harmful bite to check the gap, sideways force and instructions.

### Version 1 and the draw

The [version 1](FLAVECTOMY.md) example below plays two patients. Give it its own directory.

```sh
./studio exam new .build/ligament-v1 --task l4-flavectomy/1 --patients 2
python3 examples/research/flavectomy.py --exam "./studio exam run .build/ligament-v1 --agent demo"
./studio exam compare .build/ligament-v1 --policy plan careful --workers 2
./studio exam rank .build/ligament-v1
./studio exam open .build/ligament-v1
./studio exam check .build/ligament-v1/round.flavectomy-exam-1.json
```

The key and optional public word select the [study ranges](../../../../scripts/research/flavectomy_study.py), sensor biases and seeds for the initial sac shapes. Each complete group of three contributes two patients with a band. The remaining patients also have bands. The host shuffles band assignments. In version 2 half of the patients also bleed. Without `--policy`, the references are `plan`, `careful` and `pressed` in version 1, and `touch`, `by_eye`, `no_level` and `no_feel` in version 2. The [example policy](../../../../examples/research/flavectomy.py) sends punch commands or a report. Only laminotomy supports `--orders`.

Expect `6 meetings` for three policies on two patients. The public JSON lets anyone verify the draw and recalculate verdicts and ranks from the recorded end reason, report and remaining length. Running `check` on the folder also rechecks instructions from the traces and checks each film. Add `--again x01.f-demo` for a full CPU replay. Run `./studio serve --evaluation .build/ligament-v1` to [watch the round](http://127.0.0.1:8780/evaluation?set=flavectomy-exam-1).

## Interpret a rank

**Score = (successes − harmful outcomes) / all cases.** Each other outcome contributes zero. Every case must be attempted to rank. Fewer harms break a score tie. Teams still tied share a rank. Rule violations are shown separately.

The probability beside a rank is a two-sided paired test against the leader. Under the null, reversing the sign of each case difference is equally plausible. The test counts the fraction of sign assignments giving a gap at least as large in absolute value. If only five cases differ and all favour one team, that fraction is about 6.3%. This is not the probability that a team is better. A rank alone may exaggerate a small difference.

## Round 1

[Round 1](../../../../benchmarks/round-1.json) put eight policies of this repository in front of 32 fresh breathing patients of version 4 on 2027-01-01. We sealed the key at 01:00 KST, mixed in drand round 6776876 at 02:15 and finished at 09:41.

|Rank|Policy|What it does|Success|Harm|Other|Score|Probability beside the leader|
|---:|---|---|---:|---:|---:|---:|---:|
|1|`feel_twice`|No marker. Learns the breath by pressing with two forces|31|0|1|0.97|–|
|1|`follow`|Follows the marker. Stops and lifts the burr when it is lost|31|0|1|0.97|–|
|3|`feel`|No marker. Learns the breath by pressing with one force|31|1|0|0.94|1|
|3|`feel_out`|As `feel`, and keeps the burr turning on the way out|31|1|0|0.94|1|
|5|`stay`|Follows the marker. Stops and stays in place when it is lost|30|2|0|0.88|0.5|
|6|`go_on`|Follows the marker. Keeps cutting when it is lost|25|7|0|0.56|0.016|
|7|`still`|Does not know that the bone moves|14|7|11|0.22|< 0.001|
|8|`force`|Force only|1|19|12|−0.56|< 0.001|

Three paired questions were fixed when the seal was published.

- **Does cutting on without the marker make things worse? Yes.** `go_on` harmed seven patients and `follow` none (p = 0.016). All seven were among the 21 who lost the marker.
- **Does pressing with two forces help a robot without a marker?** No difference found. `feel_twice` and `feel` both succeeded in 31, with 0 and 1 harmed (p = 1).
- **Does it help only to keep the burr turning on the way out?** No. `feel_out` and `feel` ended alike in all 32. The burr got caught in none instead of two patients, but neither of those two was harmed.

After opening, five operations of five policies were computed again from the start. All five came out bit for bit the same.

Before opening the round we found four places where the sealed grading code was more lenient or stricter than the written rules. The ranking above uses the sealed code. By the written rules six of the 256 operations change, all of `force`, which would harm 25 instead of 19. Ranks and answers stay the same. After the round the code was brought in line with the written rules. This table keeps the verdicts of the sealed code, which is in commit `1a58de1`. `./studio exam check benchmarks/round-1.json` confirms key, patients and ranking with any later code. [Details in Korean](../EXAM.md#1회의-순위).

## Round 2

[Round 2](../../../../benchmarks/flavectomy-2.json) put ten policies of this repository in front of 48 new patients of [version 2 of the ligament task](FLAVECTOMY-2.md) on 2027-01-01. We sealed the key at 19:00 KST, mixed in drand round 6778916 at 19:15 and finished at 21:16. The policies, the seven questions and what counts as an answer were fixed with the seal.

`look` and `pressed` completed all 48 and share the first rank. `touch` harmed one and came third. `no_level`, which trusts the planned height, harmed 13 and came eighth. `plan` harmed 24 and came last. [All ranks and the seven answers](FLAVECTOMY-2.md#the-sealed-round) are on the page of the task.

**After opening we found errors in the calculation of ligament and dura.** The first showed up in one patient that had ended strangely. Another AI, which had not written the code, found more. [What was wrong](FLAVECTOMY-2.md#errors-found-afterwards) is on the page of the task. With the corrected code 41 of the 480 operations end differently. 75 patients are harmed in place of 60, and `pressed` alone comes first. None of the seven answers changes.

The ranking keeps the verdicts of the sealed code. The [corrected verdicts](../../../../benchmarks/corrected-verdicts.json) stand in a file of their own, and the replay page and the first page count with them. The sealed code is in commit `79179a0`. With it we computed 16 operations of all ten policies again from the start, and all came out bit for bit the same.

## Round 3

[Round 3](../../../../benchmarks/cheek-vessels.json) puts thirteen robots of this repository in front of 64 new patients of the [laser task on facial vessels](CHEEK.md). We made the seal public at about 19:20 KST on 2027-01-02. drand round 6781946, due at 20:30, will be mixed in. The robots, [the twelve questions](CHEEK.md#evaluation) and what counts as an answer are fixed with the seal. From this round on the seal also binds the rules of the task, the robots and the code of the referee. There are no results yet.

## Limits of the commitment

After opening, anyone can verify that the released key matches the earlier commitment. A round may also mix in a future public draw that its notice names, as all three rounds did. Neither measure prevents coaching, an entrant using multiple names or a host leaking cases. Publish host policies before the round. Retire opened cases and use fresh ones for any policy revised after seeing results.
