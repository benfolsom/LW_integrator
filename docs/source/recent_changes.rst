.. _recent_changes:

Recent Changes
==============

*Last updated: December 2026*

The historical :doc:`aneutronic_pair_causality` investigation is also retained
for context; it is not a current feature or validation claim.

This page retains dated implementation history. Older examples and numerical
claims describe their named revisions, not the current defaults. Use
:doc:`self_consistency`, :doc:`exact_path`, and :doc:`native_pic` for maintained
configuration guidance, and ``CHANGELOG.md`` for the consolidated release notes.

.. _release_unreleased_docs_pass:

Unreleased: documentation pass
------------------------------

The README and this guide present the ``lw-simulate`` CLI and the Python API as
the primary interfaces. The Tkinter GUI is labelled beta and described after
the CLI material. The README adds a short Python API example and a note on the
related ``lwi_ring`` package. Local machine paths, internal report filenames and
task-brief wording were removed from topic pages, and the photon-transport
math now renders without a Sphinx error. Documentation only; no code or results
change.

.. _release_0_12_4:

v0.12.4: README restructure, Python 3.10
----------------------------------------

README restructured as a stable overview; dated update notes moved to the
changelog. Documentation only; no code or results change.

Python 3.10 or later required; overview and quickstart pages updated.

Removed the conducting-wall aperture plots (overstated by at least 3e5 in a
closed-form check); the README no longer cites the conducting-wall aperture
and linked B2B sweeps as examples (the configs are kept).

.. _release_0_12_3:

v0.12.3: smeared sources on curved histories (no defect)
--------------------------------------------------------

A reported 25 % force difference for smeared sources on accelerating histories
was traced to a definition mismatch, not a code defect. The exact rigid cloud is
oriented by the velocity of the first stored history knot; an independent
evaluation using the snapshot velocity builds a rotated cloud. With the same
orientation the two agree to the history interpolation error (about 1e-11
relative on fine circular histories). Child matching on the sampled path was
also checked. No earlier results are affected, including smeared sources on
accelerating histories. A regression test pins the circular-history behaviour,
and :doc:`exact_macroparticle_sources` now defines "initial velocity".

.. _release_0_12_2:

v0.12.2: LWI abbreviation
-------------------------

The code is now abbreviated LWI (LW Integrator) in the README and in the
headings of this guide and the overview. No code or results change.

.. _release_unreleased_smearing_pruning:

Unreleased: smearing cloud under causal pruning
-----------------------------------------------

The fixed per-particle smearing cloud is defined by the initial source
geometry, but it was built from the first retained history sample. Causal
history pruning moves that sample, so smeared pseudo-grid active-subset runs
changed with pruning on (rider final ``Pz`` by up to 0.23). The cloud now reads
its initial positions from the tagged first event, and pruning on and off give
identical results. Smeared pseudo-grid runs with pruning made before this fix
are suspect, including full active sets. Runs without smearing are unchanged
bit for bit. Smeared runs without pseudo-grid pruning are unchanged except
conducting-wall runs, whose image cloud is now fixed at the first image
(round-off level in tests). The legacy ``per_step`` and ``legacy_per_step``
cloud refresh policies still depend on pruning; do not combine them with causal
history pruning.

.. _release_unreleased_coldstart_gate:

Unreleased: COLD_START light-cone admission
-------------------------------------------

The ``COLD_START`` external-force gate is now a per-source light-cone admission
mask: source ``j`` is admitted when ``c (t_obs - t_j0) >= |x_obs - x_j0|`` for
its first stored sample. The old observer-level travel-distance threshold took
the maximum over sources, opened before light had arrived, and could close again
after a crossing. See :doc:`theory` for the rule and :doc:`startup_history` for
its agreement with the preflight guard. Same-bunch space charge, the exact path
and ``APPROXIMATE_BACK_HISTORY`` are unchanged bit for bit.

**Results affected.** Earlier sampled ``COLD_START`` ``BUNCH_TO_BUNCH`` runs with
extended source trains (span comparable to the distance to the nearest source;
up to total loss of the impulse), and crossings with
``beta_r (2 + beta_s) > 1`` (net-energy and longitudinal ledgers wrong, the sign
of the net energy flipping in the stationary-driver case). Transverse kicks were
barely affected. Single-source head-on net-energy ledgers can change by order
100% (``run_gate``: -0.192 eV to -0.0086 eV). ``CONDUCTING_WALL`` and
``SWITCHING_WALL`` runs now receive image forces only after light from the
first wall's first image arrives (later walls are admitted when the wall
switches, as before), pseudo-grid ``COLD_START`` runs use the same per-source
admission, and RFS/dipole configurations under ``COLD_START`` are on the sampled
path, not the exact one, so they change too. Re-run these before relying on
them.

.. _release_v0_12_0:

v0.12.0: sampled-path repair, audit fixes, photon transport
-----------------------------------------------------------

**Sampled retarded path.** Both causes of the October 2026 convergence failures
are fixed. Missing start-up history is caught by a preflight guard
(``allow_incomplete_startup_history``, ``startup_history_tolerance``), and each
smeared child source is matched to its own light cone instead of inheriting the
parent's retarded event. The sampled path is valid with complete source history
and convergence checks, and is about ten times faster than the exact path. See
:doc:`startup_history` for when to use each route. ``COLD_START`` is valid only
where fields are negligible long enough to build history; prefer
``INERTIAL_PREHISTORY``. The guard measures the missing impulse against the full
straight-line encounter, checks signed components as well as ``|F|``, accounts
for driver-train prehistory, and exempts ``APPROXIMATE_BACK_HISTORY``, which has
no missing-history window. The integrator's own start-up gate has since been replaced
(see the Unreleased entry above); the guard's per-pair window now equals the
integrator's admission time.

**Audit fixes and the results they affect.** These change numbers; defaults and
configuration keys are unchanged. Re-run anything in these classes before
relying on it.

* Sampled smeared-source results: children were evaluated at the parent's
  retarded event. Affected: sampled runs with source smearing or macroparticle
  clouds. Point-source runs are bit-identical.
* Sampled light-cone matching: histories are matched to the observer's light
  cone. Affected: sampled runs generally, most where source and observer move
  at different speeds.
* PIC far-cell kernel: cell-averaged fields and potentials at large
  distance-to-cell ratios (beyond 16 cell widths) cancelled catastrophically
  and now use cell quadrature. Affected: native PIC and K-cloud corrections
  with distant cells, including long bunches and fine meshes.
* Forces above gamma 1e6: the sampled force silently dropped particles above
  this cutoff. It is removed. Affected: very high-gamma sampled runs.
* Medina radiation bookkeeping above gamma 1e3: the longitudinal acceleration
  is now evaluated without subtracting beta squared from one, in the LW and PIC
  callers. Orbits are unchanged; the radiation-reaction terms and energy
  bookkeeping at these gamma values change.
* Robustness: non-finite live fields and malformed force history are rejected
  explicitly, and checkpoint chunk counts are verified against manifests.

**New experimental features.** :doc:`photon_transport` (opt-in photons on the
native lab-time runner) and the stricter :doc:`external_fields` provider
documentation (recommended route: exact ``INERTIAL_PREHISTORY`` with the
second-order endpoint update). Stochastic emission now also runs on the
general exact path.

v0.11.0: release documentation
------------------------------

The release adds :doc:`boundary` for experimental Drude response, conformal
perfect conductors, and opt-in axial feedback, and :doc:`external_fields` for
the smooth provider API and recommended exact update. :doc:`native_pic` covers
the two-geometry MLX Green cache, long-bunch lattices, and experimental breathing
clouds. :doc:`stochastic_quantum_emission` now states the general exact-path
guard throughout; earlier enabled exact-path probes are historical only.
The overview, quickstart, and self-consistency guidance describe the corrected
momentum-based shell and the two-trial default without claiming force or
energy convergence from it.

October 2026: exact gates, strict CPU helpers, and native PIC
-------------------------------------------------------------

:doc:`exact_path` describes directional gates at retarded source events,
split-step canonical offsets, and fixed-step driver-train inertial prehistory.
Both gates and exact charge trains require ``INERTIAL_PREHISTORY``. Material
screening and boundary radiation remain outside the ideal gate model.

The strict compiled helpers give about 1.6–1.7× complete warm-run speedup
in the reported crossing and same-bunch controls, with bit-identical outputs
relative to each backend's earlier implementation. Backend choices and
numerical defaults are unchanged; see :doc:`validation` for the scope.

:doc:`native_pic` documents the separate quasi-static PIC runner with
NumPy/Numba, MLX, and CuPy backends. ``auto`` remains CPU. Its opt-in stage-2
K-cloud LW correction subtracts the matched quasi-static cloud fields from exact
retarded fields on an observer-local lattice. Batched CPU float64 node fields
preserve bit-identical saved fields and states, with about 2× faster corrected
steps in the reported controls. Correction remains off by default.

Optional controls add matched far-field monopoles, certified inertial skipping,
and a width derived from the initial root-mean-square bunch size and scaled by
the inverse cube root of the cloud count. Fixed-width defaults are unchanged.
Near-field pair replacement, midpoint prediction, and restricted Medina/LAD
are experimental. See :doc:`pic_correction_convergence` for convergence and
cadence limits, and :doc:`pic_correction_coupling` for population-weighted
projection and mechanical kick ledgers. Medina/LAD requires CPU correction,
midpoint prediction, both cadences equal to one, and no near-field replacement.
Evaluation cadence above one is not supported for physics use by the current
evidence. Close-encounter convergence and a closed electromagnetic ledger
remain open.

October 2026: exact-gate fixes
------------------------------

Persisted split-knot metadata now restores gate histories in a fresh process.
Visibility selection uses resolved source positions relative to the occluder,
and certified crossings at accepted segment endpoints are recognized. These
fixes preserve the ideal-gate scope described in :doc:`exact_path`; they do
not add material screening.

October 2026: one-way boundary module
-------------------------------------

The experimental ``core/boundary`` module adds CPU float64 axisymmetric
scattered fields driven by prescribed LW fields and grid-aligned Drude walls,
a dispersive material model. Saved material histories supply scattered fields
to observers and responding particle replays, with separate field and particle
ledgers. An explicit SI unit adapter supports PIC observers. Production
integrator and :doc:`native_pic` defaults are unchanged; ideal visibility
gates remain separate, as explained in :doc:`exact_path`.

October 2026: conformal walls and two-way boundary coupling
-----------------------------------------------------------

Experimental conformal perfect-conductor walls use a smooth wall-following
mesh and gather physical field components for prescribed-current controls.
Separately, opt-in finite-window axial Drude coupling feeds responding particle
trajectories back into fresh material passes and requires feedback convergence.
It rejects unsaved future source history and reports source-window limitations.
Conformal material coupling and whole-system energy closure remain open.
Aligned-wall and production solver defaults are unchanged. The focused checks
are ``tests/test_boundary_conformal.py`` and ``tests/test_boundary_coupling.py``;
see :doc:`validation` for the repository's regression workflow.

October 2026: GPU Green-spectrum cache
--------------------------------------

GPU PIC backends cache Green spectra for two mesh geometries, avoiding repeated
rebuilds when alternating between bunch frames. The merge reports about 30×
faster MLX driver phases. MLX rounds Green mesh spacing once to float32 before
computing cell integrals in float64; particle states, frame transformations,
and grid coordinates retain their existing precision. Distinct float32
spacings remain distinct cache entries. Backend selection is unchanged:
``auto`` remains CPU. See :doc:`native_pic` for backend precision and scope.

October 2026: stochastic quantum emission
-----------------------------------------

:doc:`stochastic_quantum_emission` describes opt-in electron/positron emission
using the locally constant field approximation (LCFA), seeded photon logs,
on-shell recoil, an unresolved-background impulse ledger, and checkpointed
random-generator state. Zero-spin fixed-RK4 native pairs and fixed-step sampled
``BUNCH_TO_BUNCH`` runs are supported. Reversible threshold activation uses
hysteresis; enabled quantum mode scales continuous reaction below activation,
and emission intervals are subdivided to respect the probability cap.
Disabled deterministic behavior is unchanged.

The general exact ``INERTIAL_PREHISTORY`` path initially rejected stochastic
emission until recoil kicks could be recorded as split velocity knots; v0.12.0
records them and the guard is gone. Finite-spin recoil,
closed electron–ion conservation, and material/crystal spectrum validation
remain open. The emission guide also replaces private validation-note paths
with descriptions of the notes held outside the repository.

September 2026: many-particle milestone (v0.10.0)
--------------------------------------------------------

The :doc:`full_spin_particles` guide covers physical-particle and seeded bunch
input, GUI launch, guarded RK4/RK3 stepping, preserved histories, matched dipole
reaction accounting, and optional internal adaptation. The weak 250/500-step
reaction-on comparison passed its declared checks; its largest relative
impulse/torque difference was 9.103794e-5 against the fine norm. General
conservation, strong-spin validity, and large-system performance remain open.
Existing defaults are unchanged.

September 2026: finite-spin pair workflow
-------------------------------------------

The :doc:`finite_spin_pair` guide covers the separate coupled-reaction pair
solver, CLI and GUI controls, checkpoint restart, and automatic single-fit
history selection for compatible fresh fixed-recording inputs. Dipole budgets
now have a documented relative scale, an absolute override, and recorded
provenance. Internal DOP853 adaptation is supported with fixed recording times;
arbitrary adaptive recording remains unsupported for this representation.

The completed coarse–fine benchmark reduced late dipole-squared reaction
disagreement from 5.819e-2 to 1.034e-5 relative to the fine result. This passes
the campaign's recording-resolution target. It does not establish independent
conservation or universal validity across relativistic regimes. Existing
charge-only and bunch solver defaults remain separate.

August 2026 Updates
-------------------

Experimental magnetic moments and spin (August 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Added an immutable, cited species registry with signed moments for common
  accelerator, plasma, and fusion particles, including neutral neutrons.
* Selected the signed 2021 minimal RFS spin equation and full 2018
  :math:`G^{\mu\nu}` tensor for charged and neutral response.  The BMT/Frenkel
  and static-rest-gradient pair remains a named diagnostic.
* Added an observer-charge-independent point-charge Lienard--Wiechert
  potential and field evaluator.  It re-solves the light cone at the observer
  and at every spacetime-gradient stencil event rather than freezing one
  retarded sample, and returns consistent derivatives of both :math:`A` and
  :math:`F`.
* Preserved the charge-canonical momentum definition and added only the RFS
  dipole four-force.  CLI and GUI switches expose off, spin-only, and fully
  coupled operation.  Exact inertial evolution advances the ordinary
  mechanical :math:`qF` response, then reconstructs
  :math:`P_{n+1}=p_{n+1}+qA_{n+1}/c` after both bunch endpoints are available;
  this removes a one-step start-potential lag.  COLD_START retains the
  established charge kernel plus the separate exact RFS sample.
* Added ``INERTIAL_PREHISTORY`` for exact-field startup.  It builds eight
  sparse coasting knots, sizes them conservatively, geometrically extends them
  until all initial charge/dipole stencils preflight, hides the prefix from
  output, and performs one time-zero
  :math:`P=p+q(A_q+A_{\rm dip})/c` initialization.  Medina remains unprimed,
  and a later missing light-cone root is an error.
* Added explicit safety guards for the first implementation: fixed-step
  ``COLD_START`` or ``INERTIAL_PREHISTORY`` ``BUNCH_TO_BUNCH`` point charges
  only, no same-bunch RFS response, no nonzero smearing, beamline stencil
  boundaries, adaptive substeps, or pseudo-grid reconstruction, and
  polarization zero or one.  Dynamic recoil is restricted to the explicit
  charge-only ``medina_lad`` hybrid.
* Corrected production Medina/LAD to retain the complete force derivative and
  coupled its actually applied post-cap force to RFS spin through the matching
  Fermi--Walker term.  Charge--dipole and intrinsic-dipole self-recoil remain
  outside this named hybrid.
* Added an optional full-retarded point-dipole source for the ordinary non-self
  Maxwell field.  The total field now supplies charge--dipole and
  dipole--dipole response without another pair-force law.  Dipole self-reaction,
  contact terms, finite-size sources, and conducting dipole images remain
  deferred.  See :doc:`magnetic_dipole_moments` for the model equations,
  references, singularity boundary, and capture-study limits.

Testbed CLI and GUI Configuration Fidelity (August 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An explicit ``lw-simulate --testbed-config`` route now runs full GUI/testbed
JSON configurations through ``load_config()`` and ``run_testbed()`` without a
schema translation. The saved configuration remains authoritative, preserving
3D particle initialization, beamline geometry, driver trains, source smearing,
startup mode, self-consistency, and trajectory-output settings.

* Native direct-CLI JSON now preserves ``beamline_geometry`` and its occluder
  list when constructing ``IntegratorConfig``.
* GUI config round trips preserve every source-smearing field, including
  ``macroparticle_smearing_use_momentum_errors`` independently from the legacy
  conducting-wall image-momentum-error option.
* Focused regression tests cover the explicit testbed CLI route, native
  beamline-geometry ingestion, and headless GUI smearing serialization.

June 2026 Updates
-----------------

Beamline Geometry Line-of-Sight Screening (June 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Beam-pipe-like occluders can now block direct retarded field contributions
between bunches when the source particle (at its retarded position) exits a
pipe's transverse aperture. Residual fields arrive naturally via retarded
time because the occlusion test is applied at the retarded source position.

* ``core.types.BeamlineGeometryConfig`` and ``core.types.Occluder`` define the
  geometry as a list of finite open cylinders (axis, center, radius, length).
* ``core/beamline_geometry.py`` provides ``compute_visibility_mask`` for the
  per-particle aperture test.
* Occlusion is wired through ``retarded_equations_of_motion``,
  ``self_consistent_step``, ``retarded_integrator``, ``IntegratorConfig``,
  ``SimulationOptions``, and ``run_testbed``. It applies to external
  (bunch-to-bunch) samples only, not self-space-charge.
* CLI flags: ``--beamline-geometry-enabled``, ``--no-beamline-geometry``,
  ``--beamline-geometry-file``.
* GUI: a new "Beamline/Geometry" tab with a plaintext JSON editor and validate
  button feeds occluders into ``SimulationOptions``.

General 3D Particle Initialization (June 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``create_particle_state_3d`` in ``core/particle_initialization.py`` supports
arbitrary bunch orientation (``momentum_axis``), starting position
(``starting_position_mm``), auto-computed or explicit transverse axes, and
longitudinal span. When ``momentum_axis`` is present in rider/driver config
params, the 3D initializer is used automatically in both the testbed
(``prepare_particle_bunches``) and CLI single-run (``_build_particle_state``)
paths. New configs/tests should prefer this full 3D surface; legacy z-axis
configs remain supported for compatibility.

The main single-run GUI now also includes a ``Manual Particle Config`` tab with
rider/driver JSON editors and validation, so full 3D particle payloads can be
entered and saved directly instead of being squeezed through the legacy
z-axis-only particle form.

Energy Ledger Per-Direction and Percent Gains (June 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The energy ledger now records per-direction kinetic energy (x, y, z) and
``final_percent_energy_gain`` / ``max_percent_energy_gain`` for both rider and
driver, in addition to the existing total and longitudinal-z metrics. All
existing metrics are preserved for backward compatibility.

Sweep Metrics For Compact Spallation Studies (May 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Sweep and optimization result processing now records explicit rider final-vs-
peak gain metrics plus particle-loss counts for compact spallation studies.

* Sweep outputs now include rider final and peak kinetic-energy-normalized gain
  fields (``rider_final_percent_energy_gain`` and
  ``rider_max_percent_energy_gain``) while retaining the legacy
  ``max_percent_energy_gain`` field for compatibility.
* Trajectory-derived alive fractions are now converted into rider/driver loss
  fractions and integer loss counts when particle totals are available.
* Compact sweep logging now includes final-vs-peak rider gain plus rider/driver
  loss counts on optimization, detailed, and compact progress lines.

Experimental Pseudo-grid Reduced Solver (June 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An experimental pseudo-grid reduced solver is now available for
``BUNCH_TO_BUNCH`` studies.

* ``core.types.PseudoGridConfig`` is now part of ``IntegratorConfig`` and the
  same pseudo-grid settings round-trip through ``SimulationOptions``, the
  single-run CLI, the main GUI ``Particles`` tab, and saved single-run configs.
* ``core/pseudo_grid.py`` now provides deterministic active-subset selection,
  field-representative selection, direct passive-to-field source-charge
  deposition, passive-anchor maps, bounded pair-reuse tracking, passive
  reconstruction helpers, conservative causal-history cutoff helpers, and
  observer-specific field-representative source-charge matrices for reduced
  same-bunch space charge.
* The integrator now builds per-step pseudo-grid schedules, stores them on the
  legacy and SoA trajectory paths, advances active observers against reduced
  field-representative source histories with effective source charges, and uses
  the same field-representative source set for reduced same-bunch space charge.
  Passive updates are configurable: ``weighted_delta`` preserves the historical
  active-anchor reconstruction, ``external_interbunch`` integrates passives
  against external fields and opposite-bunch field representatives while omitting
  same-bunch space charge, ``ballistic`` coasts force-free passives, and
  ``frozen`` keeps static passives for diagnostics.  ``field_rider_count``,
  ``field_driver_count``, and ``field_deposition_neighbor_count`` control the
  separate weighted source set.
* When causal-history pruning is enabled for supported reduced B2B solves, live
  rider/driver histories are compacted after each completed step and schedule
  snapshots record retained-start indices plus dropped-sample counts.
* Adaptive-timestep retries now participate in the reduced pseudo-grid path.
* Reduced intra-bunch space charge is also supported when each bunch keeps at
  least two active particles. The pseudo-grid path uses a hybrid source set:
  each active observer evaluates a configurable number of nearest live
  same-bunch neighbours exactly, while field representatives carry the remaining
  farther charge. Exact-neighbour charge is subtracted from field-representative
  deposits for that observer to conserve source charge without double counting.
  Field representatives also carry a charge-magnitude-weighted RMS deposition
  radius for same-bunch space charge, combined in quadrature with the global
  space-charge softening so finite deposited clouds are not treated as singular
  point sources. Exact near-neighbour sources keep zero additional deposition
  radius. If the active counts are too small, the integrator conservatively falls
  back to the canonical full-history solve. Feasibility study configs should
  choose field-representative counts large enough for the desired source
  resolution; the core API does not impose a fixed multiple of the active count.
* Pseudo-grid reduced solves expose ``numerical_failure_tolerance_fraction`` as
  a diagnostic continuation budget. Gamma blowups and self-consistency
  nonconvergence in active solves mark individual particles dead until that
  fraction is exceeded; the default is 15%.
* High-passive source-representation studies should prefer rotating or
  slow-rotating active observers with
  ``passive_update_mode="external_interbunch"``. ``slow_rotating_live`` changes
  only a configurable fraction of the active set every
  ``active_rotation_interval`` steps, reducing role churn while still sampling
  live particles through active duty. ``fixed_prefix`` remains useful as a
  diagnostic/control mode, not the preferred production interpretation.
* Role diagnostics now report active/passive/field-representative centroid
  offsets in bunch-RMS units, active-duty spread, maximum time since active, and
  passive-remap warning/trigger flags. Passive remapping is disabled by default;
  the warning and trigger thresholds are recorded so long/dynamic runs can be
  flagged before any opt-in remapping strategy is trusted.
* ``scripts/pseudo_grid_feasibility_probe.py`` provides a lightweight sanity and
  scale probe covering zero-charge drift, weak-charge full-vs-reduced
  comparisons, optional instantaneous or retarded same-bunch space-charge
  checks, optional adaptive-timestep checks, and optional ``N > 100`` timing
  checks.
* ``scripts/pseudo_grid_feasibility_matrix.py`` runs small ``N/K/neighbor``
  matrices and includes crossing scenarios where both bunches have enough time
  to reach and pass the nominal interaction point at ``z=0``. Space-charge
  scenarios are opt-in with ``--include-space-charge`` and can include
  instantaneous and retarded modes. Additional opt-in matrix slices cover
  adaptive crossing runs, stronger charge/current regimes, and longer stability
  windows.
* ``scripts/pseudo_grid_microbenchmarks.py`` times pseudo-grid schedule
  construction, observer/source history slicing, observer-specific same-bunch
  space-charge matrix construction, active-only solve cost, and passive
  reconstruction so reduced-mode speedups can be interpreted by phase.
* Retarded same-bunch space-charge source histories are cached per source
  particle inside each equations-of-motion call instead of being rebuilt for
  every observer/source pair.
* ``tests/physics/test_pseudo_grid_feasibility.py`` adds physics-facing crossing
  baselines: zero-charge pseudo-grid motion is checked against inertial motion,
  weak-charge crossing runs are compared against the full solver, instantaneous
  and retarded same-bunch space-charge crossing cases are covered, and adaptive
  retarded-space-charge plus stronger-charge longer-window cases are checked for
  finite behavior.
* ``tests/unit/test_pseudo_grid_feasibility_scripts.py`` pins the probe,
  matrix, and microbenchmark surfaces so script-level options for retarded space
  charge, adaptive crossing runs, stronger regimes, long windows, and
  reduced-mode phase timing stay covered in the maintained ``LW_integrator``
  test suite.

The mode remains experimental. Causal-history deletion is currently limited to
supported reduced pseudo-grid B2B solves; canonical fallback paths still retain
full histories. The maintained action plan for this work is this section of
``docs/source/recent_changes.rst``: keep proper unit/regression coverage in
``LW_integrator`` and use sibling feasibility-study repositories as user-like
screening workspaces for run matrices, result artifacts, and operator-facing
probes rather than the primary home for maintained pseudo-grid regression tests.

Current validation status:

* Small next-step smoke matrix covering retarded SC, adaptive crossing, stronger
  charge, and longer windows stayed finite in 22/22 runs with max comparison
  deltas below ``3e-5 mm`` in position and ``2e-5`` in gamma.
* Medium screening matrix in the sibling feasibility-study scratch workspace
  (directory ``pseudo_grid_medium_validation_20260520``)
  covered ``N=12,32,64``, active counts ``K=6,12``, neighbour counts ``M=2,4``,
  retarded same-bunch space charge, adaptive crossings, stronger-charge cases,
  and 72-step longer-window cases. It stayed finite in 176/176 runs, produced
  44 full-vs-pseudo comparisons, and had max deltas of ``4.50e-5 mm`` in x,
  ``5.61e-5 mm`` in z, and ``1.41e-5`` in gamma. Retained-history compaction
  dropped at most one rider/driver sample in this matrix.
* The same medium matrix re-run after retarded SC source-history caching in
  scratch directory ``pseudo_grid_medium_validation_cached_sc_20260520``
  remained finite in 176/176 runs with the same max comparison deltas and
  retained-history drop counts. The slowest run dropped from roughly 31 s in the
  pre-cache matrix to roughly 7.3 s in the cached matrix.

Next validation/engineering steps:

* Inspect the medium matrix CSV/JSON for the largest-delta retarded SC and
  longer-window cases before expanding the grid further.
* Use ``scripts/pseudo_grid_microbenchmarks.py`` to keep timing baselines for
  representative ``N/K/M`` settings, then optimize the largest remaining
  overheads. Initial smoke output in scratch directory
  ``pseudo_grid_microbenchmarks_smoke_20260520``
  showed non-solve overheads in the few-ms range for ``N=32,64`` and retarded-SC
  active solves scaling from roughly tens of ms at ``K=6`` to roughly
  0.12-0.13 s at ``K=12``. After caching same-bunch source histories, smoke
  output in scratch directory
  ``pseudo_grid_microbenchmarks_cached_sc_20260520``
  puts active retarded-SC solve cost at roughly 6-22 ms for the same measured
  ``N=32,64`` and ``K=6,12`` cases.
* Inspect the cached medium validation matrix speed and delta outliers, then
  scale cautiously to larger pseudo-only ``N`` and longer windows,
  keeping full-solver references to small ``N`` where runtime remains practical.
* If larger retarded-SC cases diverge, add maintained ``LW_integrator``
  regression tests for the smallest reproducer before iterating on the reduced
  same-bunch source-charge model.

March 2026 Updates (v0.6.0)
----------------------------

CLI / GUI Parity (March 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The CLI sweep runner (``lw_integrator/sweep_runner.py``) now calls the **same
core code paths** as the GUI:

* ``run_testbed()`` for integration (identical particle initialisation and
  integrator invocation).
* ``SimulationOptions`` dataclass for configuration, so every physics option
  available in the GUI is also available from the command line.
* Metric extraction uses the same ``RunResult`` object, eliminating subtle
  differences in gain/loss calculations between interfaces.

This means results produced by ``lw-simulate --sweep-config …`` are identical
to those produced by the GUI's Blind Sweep mode for the same configuration.

Incomplete-Sweep Archiving (March 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Sweeps that complete with fewer than 100 runs (e.g. cancelled early or running
a small test grid) are now **automatically relocated** to
``results/archive/incomplete/<sweep_dir_name>`` immediately after saving.

The logic lives in ``optimization.result_io.relocate_incomplete_sweep()`` and is
wired into all save points:

* CLI sweep runner (``sweep_runner.py``) — after successful save *and* on
  ``KeyboardInterrupt``.
* GUI mixin (``optimization/results_mixins.py``) — after
  ``_save_sweep_results``.
* GUI plugin (``lw_integrator/optimization_plugin.py``) — after saving results.

The threshold (``min_runs=100``) is currently hard-coded at each call site.
Directory-name collisions are resolved by appending ``_1``, ``_2``, etc.

Heatmap Contour Improvements (March 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``lw-generate-sweep-heatmap`` received several visual-quality fixes:

* **Contour line alpha** reduced from 0.35 → 0.18 for less visual clutter.
* **Edge-aware label clamping** — labels whose centres fall outside the axes
  data limits are hidden, and a one-shot ``draw_event`` callback shifts any
  remaining labels that overflow the axes boundary inward after the final
  Matplotlib layout pass.
* **Overlap culling** — after clamping, a second pass hides labels that
  genuinely intersect previously-accepted labels (using a negative pixel
  padding of −4 px so that merely-touching labels are kept).
* **Explicit signed color limits** — ``--color-min`` and ``--color-max`` clamp
  the interpolated color scale after smoothing, making positive and negative
  gain regions comparable across related B2B maps.
* **Displayed-axis crop** — ``--axis-param1-max`` crops the rendered x-axis
  while preserving neighboring data columns for interpolation, useful for
  removing high-energy dead space from sparse log-spaced sweeps.

These changes prevent contour labels from being clipped by ``tight_layout`` /
``savefig`` redraws and avoid label stacking in dense contour regions.

Driver Energy Sweep Fix (February–March 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Sweeping ``driver_energy_gev`` in BUNCH_TO_BUNCH mode previously had **no
effect** — every run used the hard-coded default Pz of −4925.0.  The fix
checks for ``driver_energy_gev`` in the parameter dictionary first and converts
it to starting Pz via ``calculate_starting_pz_from_energy()``, falling back to
the legacy ``driver_starting_Pz`` key only when the energy key is absent.
Affected files: ``optimization_plugin.py`` and ``optimization/run_mixins.py``.

Driver Pz / KE Calculation Fix (March 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The sweep runner's driver momentum calculation was using the **rider** mass
instead of the **driver** mass when converting energy to Pz, producing
incorrect results for ion-driver / electron-rider configurations.  Fixed in
``sweep_runner.py`` and ``optimization_plugin.py``.

CLI Sweep Verbosity Overrides (March 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Three new CLI flags allow fine-grained control of diagnostic output during
sweeps without editing the JSON configuration:

* ``--log-verbosity {none,truncated,full}`` — override the config's
  ``log_verbosity`` field.
* ``--sc-verbosity {0,1,2,3}`` — override self-consistency verbosity.
* ``--adaptive-debug`` / ``--no-adaptive-debug`` — toggle adaptive-timestep
  debug output.

These are passed through to ``run_sweep_from_config()`` as a
``verbosity_overrides`` dictionary.

February 2026 Updates
---------------------

COLD_START Gating Formula Fixes (February 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Critical Bug Fixes**

The COLD_START gating mechanism had two fundamental errors in computing when
retarded forces should be applied.

Fix 1: Division vs Multiplication (February 20, 2026)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The first bug caused massive unphysical energy losses in relativistic simulations
with β > 0.5.

**The Bug**

Original (incorrect) formula:

.. code-block:: text

   threshold = R * (1.0 - beta_dot_nhat)  # WRONG: multiplication

For a relativistic particle approaching a source (β·n̂ = -1):

* **Buggy threshold** = R × (1 - (-1)) = 2R = 40,000 mm (4× too large!)
* **Correct threshold** = R / (1 - (-1)) = R/2 = 10,000 mm

Additional issues:

* Hardcoded ``estimated_max_R = 10000.0`` mm, failing for separations > 10 km
* Did not properly handle receding particles (β·n̂ > 0)

**The Fix**

Corrected formula (``core/equations.py``, lines 461-505):

.. code-block:: python

   # Correct: threshold = R / (1 - β·n̂)
   denominators = 1.0 - beta_avg_dot_nhat

   # Handle edge case: receding at or above light speed
   LARGE_THRESHOLD = 1e12  # effectively infinite
   MIN_DENOMINATOR = 1e-6  # β·n̂ ≈ 0.999999

   thresholds = np.where(
       denominators > MIN_DENOMINATOR,
       nhat["R"] / denominators,
       LARGE_THRESHOLD
   )

**Physical Behavior**

The corrected formula properly implements causality:

* **Approaching** (β·n̂ < 0): denominator > 1 → threshold < R (meet quickly)

  Example: β·n̂ = -1 → threshold = R/2 (approach halfway, never exceed)

* **Perpendicular** (β·n̂ = 0): denominator = 1 → threshold = R (full distance)

* **Receding** (β·n̂ > 0): denominator < 1 → threshold > R (longer to catch up)

  Example: β·n̂ = +0.5 → threshold = 2R

* **Receding at c** (β·n̂ → 1): denominator → 0 → threshold → ∞ (never meet)

**Dynamic R Estimation**

Removed hardcoded limit; now computes actual max R from trajectory:

.. code-block:: python

   # Compute actual separation from external trajectory
   if trajectory_ext[index_traj]["x"].size > 0:
       ext_x = trajectory_ext[index_traj]["x"]
       ext_y = trajectory_ext[index_traj]["y"]
       ext_z = trajectory_ext[index_traj]["z"]
       dx = current_position[0] - ext_x
       dy = current_position[1] - ext_y
       dz = current_position[2] - ext_z
       distances = np.sqrt(dx**2 + dy**2 + dz**2)
       estimated_max_R = float(np.max(distances))

**Impact**

* Affected all relativistic simulations with β > 0.5
* Bug caused forces to gate for 4× too long, then activate with insufficient causal history
* Resulted in energy losses of 250-3200 GeV (orders of magnitude larger than physical)
* Now scales correctly from millimeters to hundreds of meters

**Test Results**

All validation tests pass:

.. list-table::
   :header-rows: 1
   :widths: 30 15 15 20 20

   * - Scenario
     - β·n̂
     - Threshold
     - Expected
     - Status
   * - Approaching at c
     - -1.0
     - R/2
     - 10,000 mm
     - ✓
   * - Perpendicular
     - 0.0
     - R
     - 20,000 mm
     - ✓
   * - Receding slowly
     - +0.5
     - 2R
     - 40,000 mm
     - ✓
   * - Receding fast
     - +0.9
     - 10R
     - 200,000 mm
     - ✓
   * - Receding at c
     - +1.0
     - ∞
     - > 1e12 mm
     - ✓
   * - Large separation
     - -1.0
     - 50,000 mm
     - 100m case
     - ✓

**References**

* Affected config: ``configs/run_configs/two_particle_demo6.json``

Fix 2: Missing β Factor for Low-Velocity Particles (February 25, 2026)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Critical Bug for Non-Relativistic Physics**

The formula ``threshold = R / (1 - β·n̂)`` calculated the distance **light travels**,
not the distance the **particle travels**. This caused catastrophic errors for
low-velocity particles.

**The Bug**

The gating threshold lacked the β (particle velocity) factor:

.. code-block:: python

   # WRONG: Distance light travels
   threshold = R / (1.0 - beta_dot_nhat)

For low-velocity particles approaching a source:

.. list-table::
   :header-rows: 1
   :widths: 20 10 20 20 20

   * - Particle Speed
     - β
     - Wrong Threshold
     - Correct Threshold
     - Error
   * - Very low
     - 0.01
     - 198 mm
     - 2 mm
     - **100×**
   * - Low
     - 0.1
     - 182 mm
     - 18 mm
     - **10×**
   * - Moderate
     - 0.5
     - 133 mm
     - 67 mm
     - **2×**
   * - Relativistic
     - 0.9
     - 105 mm
     - 95 mm
     - 1.1×
   * - Ultra-relativistic
     - 0.999
     - 100 mm
     - 100 mm
     - ~1×

**Why It Went Unnoticed**

The bug was **masked in relativistic simulations**:

* For β ≈ 1, the missing factor of β ≈ 1, so error was negligible
* High-energy physics simulations typically have β > 0.9
* Bug only became critical for non-relativistic particles (β < 0.5)

**The Fix**

Added the β factor to compute particle travel distance (``core/equations.py``):

.. code-block:: python

   # Calculate particle speed magnitude
   beta_magnitude = np.sqrt(beta_avg_x**2 + beta_avg_y**2 + beta_avg_z**2)

   # CORRECT: Distance particle travels
   thresholds = np.where(
       denominators > MIN_DENOMINATOR,
       beta_magnitude * nhat["R"] / denominators,  # ← Added β factor
       LARGE_THRESHOLD,
   )

**Physical Derivation**

When particle and light approach each other:

1. Initial separation: **R**
2. Light speed: **c** (toward particle)
3. Particle speed: **v = β·c** (toward light)
4. Relative closing speed: **c + v = c(1 - β·n̂)** (where β·n̂ = -β for approaching)
5. Time to meet: **t = R / [c·(1 - β·n̂)]**
6. Distance **particle** travels: **d = v·t = β·c·t = β·R / (1 - β·n̂)** ✓
7. Distance **light** travels: **d = c·t = R / (1 - β·n̂)** (old formula)

The old formula calculated the distance light travels, not the distance the
particle travels.

**Dynamic Threshold Calculation**

The threshold is **recalculated every integration step** using current values:

**Stage 1: Early Conservative Check** (performance optimization)

* Computed every step to avoid expensive retarded distance calculations
* Uses estimated maximum R from external particle positions
* Conservative threshold: ``β·R_max / (1 + β)`` (assumes worst-case approaching)
* If travel_distance < estimated_threshold, skip all force calculations

**Stage 2: Precise Check** (accurate gating)

* Computed every step after retarded distances are calculated
* Uses actual retarded distance R to each external source
* Per-source thresholds: ``β·R / (1 - β·n̂)`` for each source
* Forces applied when travel_distance ≥ threshold

**Why Dynamic?**

* Distance R changes as particles move and images reposition
* Velocity β updates as particle accelerates/decelerates
* Ensures causality at every step based on current conditions
* Threshold automatically decreases as particle approaches sources

**Impact**

* Low-velocity simulations (β < 0.5) had severely incorrect gating
* Non-relativistic particles had forces suppressed until far past interaction regions
* Could produce completely wrong physics for β < 0.1
* High-β simulations (β > 0.9) unaffected (error was negligible)

**Test Results**

All verification tests pass:

.. code-block:: text

   Case                      β        Expected        Actual          Status
   -------------------------------------------------------------------------
   Very low beta             0.0100   1.9802 mm       1.9802 mm       ✓ PASS
   Low beta                  0.1000   18.1818 mm      18.1818 mm      ✓ PASS
   Moderate beta             0.5000   66.6667 mm      66.6667 mm      ✓ PASS
   Relativistic              0.9000   94.7368 mm      94.7368 mm      ✓ PASS
   Ultra-relativistic        0.9990   99.9500 mm      99.9500 mm      ✓ PASS

**Edge cases:**

* Stationary particle (β = 0): threshold = 0 (forces apply immediately) ✓
* Perpendicular motion (β·n̂ = 0): threshold = β·R ✓
* Receding particle (β·n̂ ≥ 1): threshold = LARGE (effectively infinite) ✓

**Backwards Compatibility**

* High-β simulations (β > 0.9): results remain virtually identical
* No API changes or breaking changes to interfaces
* Low-β simulations: now produce correct physics (were previously wrong)

**Recommended Action**

Users with simulations at β < 0.9 should re-run with the corrected code to
obtain accurate results.

**References**

Implementation details were recorded during development; the maintained docs
capture the final corrected behavior.

Adaptive Timestep Auto-Calculation (February 10, 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Overview**

The adaptive timestep system now automatically calculates derived parameters to
prevent inconsistent configurations and ensure mathematical consistency.

**Auto-Calculated Parameters**

* **max_refinement_attempts** - Computed from ``timestep_reduction_factor`` and ``min_timestep_factor``

  Formula: ``ceil(log(1/min_timestep_factor) / log(timestep_reduction_factor))``

  Example: reduction_factor=3, min_factor=1e-4 → max_attempts=9

* **max_substeps_per_step** - Computed from ``min_timestep_factor`` with 10% safety margin

  Formula: ``ceil(1/min_timestep_factor) × 1.1``

  Example: min_factor=1e-4 → max_substeps=11000

**Simplified Configuration**

Users now only set **2 independent parameters**:

.. code-block:: python

   from core.integration_runner import AdaptiveTimestepConfig

   config = AdaptiveTimestepConfig(
       enabled=True,
       timestep_reduction_factor=3,      # How aggressively to reduce
       min_timestep_factor=1e-4,         # Minimum allowed timestep
       # max_refinement_attempts is AUTO-CALCULATED
       # max_substeps_per_step is AUTO-CALCULATED
   )

**GUI Improvements**

* Max attempts shown as **read-only calculated value** with explanatory text
* Visual feedback: italic gray text indicates auto-calculated values
* Tooltips explain the calculation formula

**Impact**

* Eliminates configurations where minimum timestep is unreachable within max attempts
* Prevents time discontinuities from undersized substep caps
* Reduces user confusion by removing redundant parameters
* Ensures mathematical consistency automatically

**Default Change**

* ``timestep_reduction_factor`` changed from **10 to 3** for more gradual refinement
* Reduces oscillation in pathological cases while still providing effective refinement

Batched Logging for GUI Responsiveness (February 10, 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Problem Solved**

Inner-loop debug logging previously caused GUI freezes lasting minutes when
``adaptive_timestep_debug=True`` during challenging runs (e.g., 750+ messages
in a single step).

**Solution: Batch Aggregation**

Debug messages are now accumulated in memory and flushed to GUI in batches:

.. code-block:: python

   from core.integration_runner import retarded_integrator
   from core.batched_logger import BatchedLogger

   # Create batched logger (flushes every 50 messages)
   logger = BatchedLogger(target_logger=my_gui_logger.log, batch_size=50)

   # Pass to integrator
   trajectory, trajectory_ext = retarded_integrator(
       ...,
       logger=logger.log  # Pass the callable
   )

**Performance Improvement**

* Reduces GUI updates by **~100× in pathological cases**
* Example: 750 messages → 15 GUI updates (instead of 750)
* GUI remains responsive during verbose debugging
* All messages still captured; only update frequency reduced

**Backward Compatibility**

* Logger parameter is **optional**
* Falls back to ``print()`` if no logger provided
* Existing code works without modification

**GUI Integration**

The GUI automatically provides a batched logger when running simulations,
eliminating the need for manual setup.

Gamma Reconciliation Default Changed (February 10, 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Critical Change**

Gamma reconciliation now defaults to **DISABLED** (changed from ADAPTIVE_WEIGHTED).

**Reason for Change**

Analysis revealed the original implementation violated energy conservation:

1. **Scalar potential loss** - Overwrote ``Pt`` without preserving ``q·Φ`` contribution:

   .. code-block:: python

      # WRONG (old implementation):
      Pt = gamma_reconciled * m * c  # Lost potential energy!

      # CORRECT (should be):
      Pt = gamma_reconciled * m * c + q * Phi

2. **Momentum rescaling** - Rescaled spatial momentum ``(Px, Py, Pz)`` after integration,
   altering particle trajectories

3. **Energy non-conservation** - Caused -99% energy losses in parameter sweeps

**New Default Configuration**

.. code-block:: python

   from core.self_consistency import SelfConsistencyConfig
   from core.types import GammaReconciliationMethod

   # v0.4.8 compatible (new default):
   config = SelfConsistencyConfig(
       gamma_reconciliation_method=GammaReconciliationMethod.DISABLED
   )

**Migration Impact**

* **No action required** - Default matches v0.4.8 stable behavior
* **Existing configs** - Old files with ADAPTIVE_WEIGHTED still load/work (opt-in)
* **Energy conservation restored** - Eliminates silent energy non-conservation

**Feature Status**

* All 5 reconciliation methods still available (ADAPTIVE_WEIGHTED, FIXED_WEIGHTED, etc.)
* Feature can be explicitly enabled if needed
* **Not recommended** until redesigned to preserve scalar potential

**Detailed Analysis**

The maintained self-consistency and gamma-reconciliation documentation reflects
the current supported configuration surface.

Optimization Plugin Fix (February 10, 2026)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Error Fixed**

.. code-block:: text

   TypeError: SimulationOptions.__init__() got an unexpected keyword
   argument 'adaptive_timestep_max_attempts'

**Root Cause**

The optimization plugin was still passing ``adaptive_timestep_max_attempts`` as
a parameter after it was converted to an auto-calculated property.

**Changes Made**

* Removed ``adaptive_timestep_max_attempts`` from ``OptimizationConfig`` dataclass
* Removed parameter from all ``SimulationOptions`` constructor calls
* Updated stability dialog to show calculated value as read-only label
* Removed from config save/load operations

**Impact**

* Optimization sweeps now work without TypeError
* Configs auto-calculate max_attempts from reduction_factor and min_factor
* One fewer parameter to configure in optimization setups

January 2025 Updates
--------------------

Gamma Reconciliation Configuration (January 2025)
--------------------------------------------------

Configurable Dual-Gamma Reconciliation Methods
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The integrator now exposes configurable gamma reconciliation parameters to address
the dual-gamma bookkeeping problem where γ is computed in two ways:

* **γ_energy** from conjugate momentum: γ = (Pt - q·Φ)/(mc)
* **γ_velocity** from velocity: γ = 1/√(1-β²)

Numerical differences between these can cause energy jumps and catastrophic blowups.
Five reconciliation methods are now available:

**ADAPTIVE_WEIGHTED**
  Velocity-dependent blending with configurable thresholds and weights:

  - β < 0.9: Trust energy more (default weight α=0.8)
  - β > 0.99: Trust velocity more (default weight α=0.2)
  - 0.9 ≤ β ≤ 0.99: Balanced (default weight α=0.5)

**FIXED_WEIGHTED**
  Fixed 50/50 blend (or custom weight) across all velocities

**USE_VELOCITY**
  Always use γ from velocity (for testing/debugging only, breaks energy bookkeeping)

**USE_ENERGY**
  Always use γ from energy (equivalent to DISABLED)

**DISABLED (now default as of February 2026)**
  No reconciliation (v0.4.8 legacy behavior, recommended until feature redesigned)

API Configuration
~~~~~~~~~~~~~~~~~

Configure via ``SimulationOptions``:

.. code-block:: python

   from lw_integrator.testbed_runner import SimulationOptions
   from core.types import SimulationType

   # Example 1: Default (DISABLED as of February 2026)
   options = SimulationOptions(
       simulation_type=SimulationType.CONDUCTING_WALL,
       steps=1000
   )
   # Uses DISABLED by default (v0.4.8 compatible)

   # Example 2: Custom adaptive weights for ultra-relativistic particles
   options = SimulationOptions(
       simulation_type=SimulationType.CONDUCTING_WALL,
       steps=1000,
       self_consistency_gamma_reconciliation_method='ADAPTIVE_WEIGHTED',
       self_consistency_gamma_reconciliation_low_beta_threshold=0.85,
       self_consistency_gamma_reconciliation_high_beta_threshold=0.995,
       self_consistency_gamma_reconciliation_low_beta_weight=0.9,
       self_consistency_gamma_reconciliation_high_beta_weight=0.1,
       self_consistency_gamma_reconciliation_mid_beta_weight=0.5
   )

   # Example 3: Fixed weighted blend
   options = SimulationOptions(
       simulation_type=SimulationType.CONDUCTING_WALL,
       steps=1000,
       self_consistency_gamma_reconciliation_method='FIXED_WEIGHTED',
       self_consistency_gamma_reconciliation_fixed_weight=0.6
   )

Direct Config Usage
~~~~~~~~~~~~~~~~~~~

Configure via ``SelfConsistencyConfig``:

.. code-block:: python

   from core.self_consistency import SelfConsistencyConfig
   from core.types import GammaReconciliationMethod

   config = SelfConsistencyConfig(
       enabled=True,
       gamma_reconciliation_method=GammaReconciliationMethod.ADAPTIVE_WEIGHTED,
       gamma_reconciliation_low_beta_threshold=0.9,
       gamma_reconciliation_high_beta_threshold=0.99,
       gamma_reconciliation_low_beta_weight=0.8,
       gamma_reconciliation_high_beta_weight=0.2,
       gamma_reconciliation_mid_beta_weight=0.5
   )

GUI Controls
~~~~~~~~~~~~

In the GUI, navigate to **Stability** tab → **Self-Consistency Checks** → **Gamma Reconciliation**:

* **Method dropdown**: Select from 5 reconciliation methods
* **Adaptive Weighted Parameters** panel: Configure thresholds and weights (shown for ADAPTIVE_WEIGHTED)
* **Fixed Weighted Parameter** panel: Configure fixed weight (shown for FIXED_WEIGHTED)
* Panels automatically show/hide based on selected method

Recommendations
~~~~~~~~~~~~~~~

**Production use**: DISABLED (default as of Feb 2026) provides v0.4.8 energy conservation

**Custom tuning**: For ultra-relativistic particles (β > 0.999), lower the high_beta_threshold
and high_beta_weight to trust velocity more strongly

**Debugging**: Use USE_VELOCITY or USE_ENERGY to isolate which calculation is problematic

**Not recommended**: ADAPTIVE_WEIGHTED - disabled by default due to energy conservation issues (see February 2026 updates above)

**Impact** (February 2026 update): Feature now disabled by default due to energy conservation
issues. When properly implemented, would prevent dual-gamma inconsistency and energy blowups.
Requires redesign to preserve scalar potential contribution before safe re-enablement.

Transverse Offset GUI Improvements (January 2025)
--------------------------------------------------

Context-Aware Transverse Offset Controls
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The GUI now provides better visual feedback for transverse offset parameters,
which define bunch center positions and are only meaningful in BUNCH_TO_BUNCH mode:

* **Conditional visibility**: Offset fields grayed out when not in BUNCH_TO_BUNCH mode
* **Visual feedback**: Labels turn gray to indicate inactive state
* **Usage guidance**: Informational note and tooltips explain when/how offsets are used
* **Automatic state management**: Fields enable/disable when simulation type changes

Behavior by Simulation Type
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 18 22 38

   * - Mode
     - Driver Params
     - Transverse Offsets
     - Use Case
   * - CONDUCTING_WALL
     - Disabled
     - **Disabled**
     - Single bunch vs conducting wall
   * - SWITCHING_WALL
     - Enabled
     - **Disabled**
     - Deprecated legacy mode (chain of cavity irises); kept for compatibility
   * - BUNCH_TO_BUNCH
     - Enabled
     - **Enabled**
     - Two bunches with separation

Original Demo Compatibility
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The original ``legacy/two_particle_demo_main.ipynb`` used:

.. code-block:: python

   transv_offset = 8e-2  # mm (single radial offset)
   rider:  transv_dist = 2e-4
   driver: transv_dist = 2e-4 - transv_offset  # ≈ -8e-2

The modern implementation is more flexible:

.. code-block:: python

   # Independent x and y positioning for each bunch
   rider:  transv_offset_x = 0.0,    transv_offset_y = 0.0
   driver: transv_offset_x = 0.08,   transv_offset_y = 0.0
   # Result: 80 μm offset in x, 0 in y
   # Bunch separation = √[(x_driver - x_rider)² + (y_driver - y_rider)²]

GUI Tooltips
~~~~~~~~~~~~

Offset fields now include tooltips explaining:

* What they represent: "Transverse offset (bunch center position)"
* When they're used: "Only used in BUNCH_TO_BUNCH simulations"
* How separation is calculated: √[(x_driver - x_rider)² + (y_driver - y_rider)²]

**Impact**: Reduces user confusion about parameter relevance, provides clearer interface
for bunch-to-bunch simulations, and maintains backward compatibility with existing
configurations.



Transverse Offset and Legacy Code Isolation (January 2025)
-----------------------------------------------------------

Beam Positioning with Transverse Offset
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The integrator now separates beam center position (offset) from beam size
(spread), enabling off-axis beam simulations critical for aperture tolerance
studies:

* **New offset parameters**: ``transv_offset_x`` and ``transv_offset_y`` specify beam center position in mm
* **Beam positioning**: Particles distributed in [offset ± spread] for both x and y coordinates
* **Core initialization**: ``input_output.bunch_initialization.create_bunch_from_params()`` is the maintained initializer for configs using historical parameter names
* **Legacy isolation**: Active legacy comparison code has since been removed; historical notebooks remain as reference material
* **GUI integration**: Offset fields automatically appear in Particles tab for rider and driver bunches
* **Optimization fix**: "Transverse Offset" fractions now correctly set beam **position**, not spread
* **Backward compatibility**: Old configs without offset parameters default to 0.0 (on-axis)

Configuration Example
~~~~~~~~~~~~~~~~~~~~~

Single run with off-axis beam:

.. code-block:: python

   from lw_integrator.testbed_runner import SimulationOptions
   from core.types import SimulationType

   # Create beam at 50 μm off-axis with ±10 μm spread
   rider_params = {
       'starting_distance': 0.0,
       'transv_mom': 0.0,
       'starting_Pz': 1e6,
       'stripped_ions': 1.0,
       'm_particle': 0.000548579909,  # electron mass
       'transv_dist': 1e-5,           # ±10 μm beam spread
       'transv_offset_x': 5e-5,       # 50 μm off-axis in x
       'transv_offset_y': 0.0,        # on-axis in y
       'pcount': 5,
       'charge_sign': -1.0,
   }

   options = SimulationOptions(
       simulation_type=SimulationType.CONDUCTING_WALL,
       steps=1000,
       rider_params=rider_params,
       core_params={
           'time_step': 1e-7,
           'wall_z': 100.0,
           'aperture_radius': 0.0001,  # 100 μm aperture
       },
   )

   result = run_testbed(options)

Particles are distributed uniformly in x ∈ [40, 60] μm and y ∈ [-10, 10] μm.

Optimization Plugin Usage
~~~~~~~~~~~~~~~~~~~~~~~~~

The optimization plugin's "Transverse Offset" parameter (specified as fractions
of aperture) now correctly sets beam position:

.. code-block:: python

   from lw_integrator.optimization_plugin import OptimizationConfig

   config = OptimizationConfig(
       transverse_offset_fractions=[0.1, 0.5, 0.9],  # Fractions of aperture
       transv_dist=1e-6,  # Beam spread (separate parameter)
       aperture_range=(0.0001, 0.001),  # 100-1000 μm
       # ... other parameters
   )

For aperture = 0.5 mm and offset_fraction = 0.5:
- Beam center at 0.25 mm (50% of aperture radius)
- Beam distributed in [0.249, 0.251] mm (±1 μm spread)

Physics Implementation
~~~~~~~~~~~~~~~~~~~~~~

The offset and spread are applied in ``input_output/bunch_initialization.py``:

.. code-block:: python

   # Generate transverse positions with offset and spread
   if transv_dist > 0.0:
       x = np.random.uniform(
           transv_offset_x - transv_dist,
           transv_offset_x + transv_dist,
           pcount
       )
       y = np.random.uniform(
           transv_offset_y - transv_dist,
           transv_offset_y + transv_dist,
           pcount
       )

Legacy Reference Isolation
~~~~~~~~~~~~~~~~~~~~~~~~~~

Active workflows now use the maintained core initializer
(``create_bunch_from_params()``).  Historical comparison notebooks remain in the
repository for reference, but legacy Python comparison modes are no longer part
of the supported API surface.

**Impact**: Enables off-axis beam studies for aperture tolerance analysis, beam
halo characterization, and beam dynamics research while keeping active
validation centered on maintained code paths.


Macroparticle Simulation (January 2025)
----------------------------------------

Macroparticle Mode for Conducting-Wall Simulations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The integrator now supports macroparticle simulation for conducting-wall
scenarios, enabling realistic modeling of beam emittance and collective effects:

* **Charge scaling**: Test particle and image charges multiplied by configurable factor
* **Position spread**: Gaussian errors (σ_x in mm) applied to image subcharge positions
* **Momentum spread**: Cumulative displacement growing with timesteps: σ_total(step) = sqrt(σ_x² + (σ_p × h × step / m)²)
* **Pre-attenuation application**: Errors applied before radial weighting for physical accuracy
* **GUI integration**: Controls in Particles tab and sweep/optimization sections
* **Automatic mode detection**: Controls greyed out for non-CONDUCTING_WALL simulations

Configuration Example
~~~~~~~~~~~~~~~~~~~~~

Single run configuration:

.. code-block:: python

   from lw_integrator.testbed_runner import SimulationOptions

   options = SimulationOptions(
       simulation_type=SimulationType.CONDUCTING_WALL,
       macroparticle_enabled=True,
       macroparticle_charge_multiplier=10.0,      # 10× particle charge
       macroparticle_position_spread=1e-5,        # 10 μm position σ
       macroparticle_momentum_spread=1e-6,        # Momentum spread
       # ... other parameters
   )

The macroparticle parameters are also exposed in the optimization/sweep configuration:

.. code-block:: python

   from lw_integrator.optimization_plugin import OptimizationConfig

   config = OptimizationConfig(
       simulation_type=SimulationType.CONDUCTING_WALL,
       macroparticle_enabled=True,
       macroparticle_charge_multiplier=5.0,
       macroparticle_position_spread=2e-5,
       macroparticle_momentum_spread=5e-7,
       # ... sweep parameters
   )

Physics Implementation
~~~~~~~~~~~~~~~~~~~~~~

The macroparticle errors are applied in ``core/images.py`` during image charge
generation:

1. **Position errors**: Each subcharge receives independent Gaussian errors in x and y
2. **Momentum-driven displacement**: Cumulative effect modeled as σ_momentum × (1/m) × timestep × step_number
3. **Combined spread**: σ_total = sqrt(σ_position² + σ_momentum_displacement²)
4. **Charge scaling**: Applied after weighting calculations to both test particle and all subcharges

**Impact**: Enables realistic beam emittance modeling in conducting-wall scenarios,
particularly important for high-charge bunch simulations where collective effects
dominate single-particle dynamics.

Optimization and Convergence (January 2025)
--------------------------------------------

Early Stopping for Genetic Algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Genetic Algorithm optimizer now includes automatic convergence detection
with configurable early stopping:

* **Fitness plateau detection**: Monitors improvement over last N generations
* **Configurable tolerance**: Default 1e-6 relative improvement threshold
* **Configurable patience**: Default 10 generation lookback window
* **Time savings**: 40-70% reduction in runtime when convergence occurs early
* **GUI controls**: "Convergence Settings" section with tolerance and patience inputs
* **JSON configuration**: ``optimization_convergence_tol`` and ``optimization_convergence_patience`` parameters

Example configuration:

.. code-block:: python

   from optimization.optimizer import genetic_algorithm

   result = genetic_algorithm(
       parameter_names=["aperture_radius", "initial_energy_gev"],
       parameter_bounds=[(0.05, 0.1), (5.0, 15.0)],
       population_size=20,
       n_generations=50,
       convergence_tol=1e-6,        # Relative tolerance
       convergence_patience=10,      # Generations to check
       objective_function=objective
   )

When convergence is detected, the algorithm logs:

.. code-block:: text

   Early stopping at generation 25: fitness plateau detected
     (improvement=3.21e-07 < tolerance=1.24e-05)
   Best fitness converged to: -12.449876
   Convergence achieved after 25/50 generations

**Impact**: Enables practical parameter optimization for computationally
expensive self-consistent simulations. A typical 50-generation GA run (166
minutes) can complete in ~83 minutes when early convergence occurs.

Optimization GUI Enhancements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The GUI now provides comprehensive optimization capabilities:

* **Blind sweep mode**: Systematic grid search over parameter ranges
* **Optimization mode**: Five algorithms (GA, DE, Nelder-Mead, Multi-start, Adaptive Grid)
* **Multiple objectives**: Maximize energy gain (%), maximize efficiency, minimize deflection
* **Real-time logging**: Progress tracking with convergence monitoring
* **Timestep requirements**: Critical timestep ≤ 3e-7 ns for radiation reaction physics with stripped_ions > 10

See the README and sweep/optimization CLI help for maintained usage details.

Physics Corrections (December 2024)
------------------------------------

Critical corrections were applied to resolve:

* Energy conservation violations in high-energy simulations
* Gamma KeyError exceptions in adaptive timestep scenarios
* Artificial velocity clamping (β pinned at hardcoded values)
* Incorrect handling of conjugate vs. kinetic energy

**Impact**: Energy conservation improved by 3+ orders of magnitude in
high-energy electron-wall simulations (γ > 10⁴).

The Physics Problem
-------------------

Conjugate vs. Kinetic Energy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the presence of electromagnetic potentials, conjugate and kinetic quantities
differ:

* **Conjugate energy**: :math:`P_t = \gamma m c^2 + q\Phi` (includes scalar potential)
* **Kinetic energy**: :math:`E_\text{kinetic} = \gamma m c^2` (purely mechanical)
* **Correct gamma**: :math:`\gamma = (P_t - q\Phi) / (m c^2)`

The integrator was incorrectly using :math:`P_t` directly to compute gamma
without subtracting the potential energy contribution :math:`q\Phi`. This led to:

1. Incorrect particle velocities (β)
2. Failed self-consistency between energy-derived and velocity-derived gamma
3. Runaway energy accumulation in regions with strong potentials

Self-Consistency Requirement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For physically correct integration, two independent gamma calculations must
agree:

* :math:`\gamma_\text{energy} = (P_t - q\Phi) / (m c^2)`
* :math:`\gamma_\text{velocity} = 1 / \sqrt{1 - \beta^2}`

If these diverge, the integration is non-physical and produces energy errors.

Key Changes
-----------

1. Scalar Potential Calculation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Fixed**: ``compute_vectorized_contributions`` now returns the proper scalar
potential :math:`\Phi = \sum_j q_j / (R_j \cdot k_j)` instead of the
dimensionally incorrect :math:`\sum_j q_j^2 / (R_j \cdot k_j)`.

**Modified files**: ``core/vectorized_interactions.py``, ``core/performance.py``

2. Kinetic Energy Separation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Fixed**: The integrator now properly computes kinetic gamma by subtracting
potential energy from conjugate energy:

.. code-block:: python

   scalar_potential_contribution = particle_charge * scalar_potential_sum  # q·Φ
   kinetic_energy = Pt - scalar_potential_contribution  # Pt - qΦ
   gamma_from_energy = kinetic_energy / (particle_mass * c)

**Modified files**: ``core/equations.py``

3. Self-Consistency Convergence Test
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Fixed**: Self-consistency iterations now compare the physically meaningful
quantities: energy-derived gamma vs. velocity-derived gamma. Previously, the
code only checked if the energy-derived gamma stopped changing between
iterations.

.. code-block:: text

   # Old (WRONG): Compare current vs. previous iteration
   converged = |gamma_energy[i] - gamma_energy[i-1]| < tolerance

   # New (CORRECT): Compare energy-based vs. velocity-based gamma
   gamma_from_energy = (Pt - q*Phi) / (m*c²)
   gamma_from_velocity = 1 / sqrt(1 - β²)
   converged = |gamma_from_energy - gamma_from_velocity| < tolerance

**Modified files**: ``core/equations.py``

4. Numerical Precision Improvements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Fixed**: Removed hardcoded gamma fallback (γ = 7.071×10⁷), improved float64
precision throughout, and relaxed k_factor threshold from 1e-15 to 1e-20 for
extreme angles.

**Beta clamping threshold**: β_max = 1 - 1e-16 → γ_max ≈ 6.71×10⁷ → E_max ≈
34.3 TeV for electrons. Typical high-energy simulations (γ ~ 10⁴) are ~3000×
below this threshold.

**Modified files**: ``core/equations.py``, ``core/vectorized_interactions.py``,
``core/performance.py``

Configuration Changes
---------------------

Self-Consistency Enabled by Default
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

As of January 2025, self-consistency is **enabled by default** with conservative
settings:

.. code-block:: python

   from core.self_consistency import SelfConsistencyConfig

   # Default configuration (recommended)
   config = SelfConsistencyConfig(
       enabled=True,          # Now default
       tolerance=1e-4,
       max_iterations=5,
       verbosity=0
   )

For high-energy diagnostics, increase verbosity:

.. code-block:: python

   # High-energy diagnostics
   config = SelfConsistencyConfig(
       enabled=True,
       tolerance=1e-6,         # Tighter convergence
       max_iterations=10,      # More iterations if needed
       verbosity=2             # Full diagnostic output
   )

To reproduce old behavior (not recommended):

.. code-block:: python

   # Disable self-consistency (NOT RECOMMENDED)
   config = SelfConsistencyConfig(enabled=False)

Energy Monitoring and Adaptive Timestep
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For production runs with challenging scenarios (tight apertures, high energy),
enable energy monitoring and adaptive timestep:

.. code-block:: python

   from core.integration_runner import (
       EnergyMonitorConfig,
       AdaptiveTimestepConfig
   )

   energy_monitor = EnergyMonitorConfig(
       enabled=True,
       relative_threshold=10.0,  # Warn on 1000% jumps
       check_interval=1,
       halt_on_jump=False,       # Warn but continue
       debug=True
   )

   adaptive_timestep = AdaptiveTimestepConfig(
       enabled=True,
       energy_jump_threshold=0.1,  # 10% triggers refinement
       min_substeps=2,
       max_substeps=32,
       recovery_steps=10,          # Hysteresis
       debug=True
   )

Breaking Changes
----------------

API Changes
~~~~~~~~~~~

``compute_vectorized_contributions`` now returns **8 values** instead of 7:

.. code-block:: python

   # Old (7 return values)
   field_x, field_y, field_z, pot_x, pot_y, pot_z, energy_loss = \
       compute_vectorized_contributions(...)

   # New (8 return values) - added scalar_potential
   field_x, field_y, field_z, pot_x, pot_y, pot_z, energy_loss, scalar_potential = \
       compute_vectorized_contributions(...)

**Action required**: Update any custom code calling this function.

Default Behavior Changes
~~~~~~~~~~~~~~~~~~~~~~~~~

Self-consistency is now **enabled by default**. If you need the old behavior:

.. code-block:: python

   from core.self_consistency import SelfConsistencyConfig

   trajectory = retarded_integrator(
       h_step, n_step, init_state,
       aperture_radius, sim_type,
       self_consistency=SelfConsistencyConfig(enabled=False)  # Explicit disable
   )

Performance Implications
~~~~~~~~~~~~~~~~~~~~~~~~

* **Self-consistency iterations**: Add ~2-5 iterations per particle per timestep

  * For typical γ < 1000: negligible overhead (~1-2% slower)
  * For high-energy γ > 10⁴: critical for correctness, ~10-30% slower but prevents energy errors

* **Float64 precision**: Minimal overhead (< 1%) on modern CPUs
* **Adaptive timestep**: When triggered, increases total steps locally but ensures physical correctness

Validation and Testing
-----------------------

Test Scripts
~~~~~~~~~~~~

Validation coverage for these changes lives in the tracked test suite under
``tests/``.

Canonical Test Case
~~~~~~~~~~~~~~~~~~~

**Configuration**: ``electronwall10.3_0.06mm10_gev_gammaerror.json``

* 10 GeV electrons (γ ≈ 2×10⁴)
* Conducting wall with 0.06 mm aperture
* Previously exhibited gamma KeyErrors and catastrophic energy jumps

**Results after fixes**:

* ✓ No gamma KeyErrors
* ✓ Energy conservation improved by 3+ orders of magnitude
* ✓ Self-consistency iterations converge reliably (1-3 iterations typical)
* ✓ No artificial beta clamping (γ_velocity varies properly)

Numerical Thresholds
--------------------

Summary table of updated thresholds:

.. list-table::
   :header-rows: 1
   :widths: 25 20 20 35

   * - Parameter
     - Old Value
     - New Value
     - Notes
   * - β_max
     - 1 - 1e-15
     - 1 - 1e-16
     - Float64 precision, γ_max ≈ 6.71×10⁷
   * - k_factor threshold
     - 1e-15
     - 1e-20
     - Allows closer particle approaches
   * - Gamma fallback
     - 7.0710678e7
     - (removed)
     - Now uses soft floor on denominator
   * - SC tolerance
     - 1e-6
     - 1e-4
     - Default relaxed for performance
   * - SC max iterations
     - 1
     - 5
     - Increased default
   * - SC enabled default
     - False
     - True
     - Critical change

Energy Scales
~~~~~~~~~~~~~

The new beta clamping threshold (β_max = 1 - 1e-16) corresponds to:

* **Electrons**: E_max ≈ 34.3 TeV (γ ≈ 6.71×10⁷)
* **Protons**: E_max ≈ 62.9 PeV (γ ≈ 6.71×10⁷)

Typical high-energy electron simulations (γ ~ 10⁴, E ~ 5-10 GeV) are ~3000×
below the clamping threshold.

Migration Guide
---------------

Updating Existing Code
~~~~~~~~~~~~~~~~~~~~~~

**Minimal change** (accept new defaults):

.. code-block:: python

   from core.self_consistency import SelfConsistencyConfig

   # Self-consistency now enabled by default
   trajectory = retarded_integrator(
       h_step, n_step, init_state,
       aperture_radius, sim_type
       # self_consistency defaults to enabled
   )

**Explicit configuration** (recommended for production):

.. code-block:: python

   from core.self_consistency import SelfConsistencyConfig
   from core.integration_runner import (
       EnergyMonitorConfig,
       AdaptiveTimestepConfig
   )

   trajectory = retarded_integrator(
       h_step, n_step, init_state,
       aperture_radius, sim_type,
       self_consistency=SelfConsistencyConfig(
           enabled=True,
           tolerance=1e-4,
           max_iterations=10,
           verbosity=1  # Basic convergence info
       ),
       energy_monitor=EnergyMonitorConfig(
           enabled=True,
           relative_threshold=10.0,
           debug=True
       ),
       adaptive_timestep=AdaptiveTimestepConfig(
           enabled=True,
           energy_jump_threshold=0.1,
           debug=True
       )
   )

Further Reading
---------------

* Theoretical background: :doc:`theory`
* API reference: :doc:`api/index`
* Validation workflows: :doc:`validation`
* Quick start guide: :doc:`quickstart`

For questions or issues:

1. Enable diagnostic verbosity (``verbosity=2``) for detailed convergence info
2. Check optimization convergence logs for early stopping behavior
3. Review the GitHub issue tracker
4. For the covariant formulation, consult the 2024 article (DOI:
   10.1016/j.nima.2024.169988) together with :ref:`errors-2024-article`
