# What the simulator can establish

[한국어 · 수치 검증](../NUMERICS.md) · [Task](LAMINOTOMY.md) · [Research plan](../PLAN.md)

Use DrillBench to compare how policies respond to the same simulated events. The public case counts describe these environments. They do not estimate clinical success, complication rates or safe settings for equipment.

## Where the numbers come from

The middle column reports a model input, a prediction or an error. The last column identifies what was measured and where the comparison ends.

|Component|Simulation or error|Evidence and assumption|
|---|---|---|
|[Lamina](../LAMINA.md)|6 mm ± 1/3 mm|The planned thickness is based on published L4 measurements. The scored tasks use idealised layers. A [separate CT study](../WEDGE.md) examines inclined surfaces.|
|[Fluted burr](../MILLING-2.md)|8.2% / 10.0%|Mean absolute percentage error in force for the second cutting model. The first estimate leaves out one of 14 human temporal bone conditions at a time. The second uses angle data excluded from fitting. Neither tests living lumbar tissue.|
|[Fluid circuit](../PERFUSION.md)|19.60 mmHg|Applying resistances fitted under gravity feed to a pump overpredicted the reported 12.13 ± 4.39 mmHg. The task uses gravity feed. The fitted pressure and flow came from different reports.|
|[Band under the ligament](../BAND.md)|0.1–10 N/mm|Assumed stiffness for each mm of its width, because no measurement was found. The [ligament task](FLAVECTOMY.md) spreads it over this range. How easily the ligament lifts is also an estimate, derived from its modulus.|
|[Breathing](../LAMINOTOMY-4.md)|0.65–1.5 mm|Simulated peak-to-peak range. Reported lumbar motion was 1.09 ± 0.44 mm. Periodic motion, support stiffness and the timing of marker loss are modelling choices.|

## What can change a policy comparison

* **What the camera sees.** [Fluid and powder tests](../LAVAGE.md) check conservation. Particle sizes and optical losses are uncertain. Changing grid spacing can change which suction position clears the floor. The camera renders synthetic tissue and fluid.
* **Why a site looks dry.** Irrigation can hide an open source. The referee tests residual flow at zero pressure. [Wax](../WAX.md) is a mechanical seal with assumed adhesion. Its performance on a wet simulated wall is uncertain.
* **What counts as harm.** Contact with a protected structure is a conservative event in the task. [Membrane mechanics](../DURA_CONTACT.md) and [drill heating](../DRILL_HEAT.md) are separate experiments. A recorded contact cannot tell you whether a patient would sustain an injury.
* **What the controller knows.** The planned geometry has errors. Force noise and the motion signal are simulated. The public evaluation cases can be inspected, so use a [fresh ranked round](EXAM.md) to compare policies developed on these cases.

Report the task version, policy revision, case set and all outcomes, including failures to finish. Compare policies on matched cases. When a result depends on a model assumption, state that assumption alongside it.
