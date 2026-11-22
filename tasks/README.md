# Local task format

These synthetic surrogate tasks are development fixtures, not official challenge
tasks or a claim about the released evaluation distribution.

JSON and YAML files map directly to `ran_agent.tasks.Task`:

- `id`, `family`, `objective`: identifier, one of five challenge families, public goal.
- `scenario`: backend (`surrogate` or `giulia`), model, seed, optional hidden
  `faults` (`cell`, `type`, `value`) and initially sleeping `candidate_sites` ids.
- `permitted_changes`: `cells` is `"*"` or a list; `params` lists allowed settings.
  These permissions apply to tools and configuration graders.
- `constraints`: network KPI names mapped to `{min: number, max: number}`;
  either bound may be omitted.
- `answer_schema`: JSON Schema validated on submission and grading.
- `sim_budget`: nonnegative number of paid simulations; baseline is cached/free.
- `ground_truth`, `grader`: private evaluation fields, never passed to models.
  Fault grading uses `cell` and `fault_type`. Outage grading compares absolute
  post-intervention numeric KPI values using `relative_tolerance` (default 5%).
  Configuration grading uses `metric`, `direction` (`min`/`max`) and
  `target_fraction`: score = clipped improvement / (baseline * target_fraction).
  Constraints must hold; baseline-equivalent configurations score zero.

Fault answers use `{cell, fault_type}`; outage answers contain numeric network
KPI keys; optimisation answers use `{changes: {cell_name: {parameter: value}}}`.
All examples allow an optional `justification` string. Commands are independent,
baseline-relative trials. Hidden faults are applied after commands and cannot be
removed by setting a nominal parameter. Parameter ranges are power [0,49] dBm,
tilt [-10,30] degrees, status active/carrier_shutdown.

The two fault fixtures have explicitly injected outages. Outage fixture reference
numbers were computed directly from seed 11/22 with cell_0 off (570 fixed UEs),
and tests independently reconstruct them. Optimisation grades use fresh backends.

Run `ran-agent eval --tasks tasks/examples --model baseline --out results/`.
