=========
Changelog
=========

All notable changes to de-ebsd are recorded here. Entries are written per pull
request as fragment files under ``upcoming_changes/`` and assembled at release
time by `towncrier <https://towncrier.readthedocs.io/>`_ — see
``upcoming_changes/README.rst``.

.. towncrier release notes start

0.8.2 (2026-12-03)
==================

API and Behaviour Changes
-------------------------

- ``DynamicalIndexer.strain_from_reference`` returned ``(strain, rotation_vector, score)`` as float32 arrays instead of the strain alone, took a strain reference in place of a frame, and took each frame's ``pattern_centers``.
- ``strain_from_reference`` fitted the whole pattern instead of cross-correlating regions, took the points' and the reference's orientations to seed each fit, and returned the fit's correlation in place of the residual as its third value.


New Features
------------

- :class:`~de_ebsd.index.live.reference.StrainReference` fitted a scan's patterns against a real reference live, on the fused CUDA kernel, each at its own pattern center: built once before the scan (``LiveIndexer.strain_reference``, ``DynamicalIndexer.strain_reference``), it fitted 1024 x 1024 patterns at about 20 ms each on a 15 kV Si indent.
- :func:`~de_ebsd.index.fit_reference` measured the strain against a real reference pattern by fitting the whole pattern, seeded from the indexed orientations: on synthetic patterns a 2e-3 strain came back within 2e-4 at up to 5 degrees from the reference, where the region cross-correlation was off by 1.6e-3 at half a degree.
- :func:`~de_ebsd.index.live.reference.fixed_pattern` estimates a camera's fixed pixel pattern from frames read a piece at a time; dividing it out lifted a Si indent's far-field strain by about 30%, which it had pulled toward zero.
- :meth:`StrainReference.fit_grain <de_ebsd.index.live.reference.StrainReference.fit_grain>` fits only the points of the reference's phase within ``GRAIN_DEG`` (1.5 degrees) of its orientation and returns NaN for the rest, and a reference can be kept with :meth:`~de_ebsd.index.live.reference.StrainReference.save` and built again with :meth:`~de_ebsd.index.live.reference.StrainReference.load`.


Bug Fixes
---------

- :class:`~de_ebsd.index.live.reference.StrainReference` fitted each pattern at 256, 512 and then its full size, each from the last, with a line search until the fit converged: on a 10 kV Si/SiGe layer at 1024 a fit from the identity had stopped at a lower score (the layer at 0.52-0.63% where it is 0.79%), and a fixed number of passes had stopped up to 6.5e-4 short of the converged strain.
- An EBSD scan loaded without kikuchipy, which arrives as a plain ``Signal2D`` whose metadata still records the signal type, is now read as an SEM scan by ``microscope_of`` in both ``de_ebsd.io.hyperspy`` and ``de_ebsd.pipeline.ebsd.microscope``, which are now one function.
- The simulated-strain fit (``index_with_strain``) took a line search over its Gauss-Newton steps and stopped when it converged: on the SiGe layer it had read 0.657% where the converged fit reads 0.773%, now at about the time its ten fixed passes took.


Performance
-----------

- The live strain fits read their texture through a CUDA texture object instead of a flat array, and the reference fit took a parabola line search and a convergence tolerance: a 1024 x 1024 pattern was fitted against a reference in 4 ms on a TITAN X (Pascal), from about 20 ms, with the same strains.


0.8.1 (2026-11-22)
==================

Performance
-----------

- :meth:`DynamicalIndexer.pooled <de_ebsd.pipeline.orientation.indexing.DynamicalIndexer.pooled>` pooled a batch of camera frames to the refine shape once, to give to both ``observe`` and ``index``, which each used to convert and pool it themselves; :meth:`LiveIndexer.pooled <de_ebsd.index.live.LiveIndexer.pooled>` converted integer frames 128 at a time instead of the whole batch as float. On 512 x 512 frames a live scan's preparation took a quarter of the time, and a batch of 1,024 no longer held a gigabyte of floats.


0.8.0 (2026-11-22)
==================

API and Behaviour Changes
-------------------------

- The live indexer's patterns had their background removed by default as each pattern's log (of itself plus half its mean) less its own least-squares polynomial surface of degree 2 (``background="log-polynomial"`` on :class:`~de_ebsd.index.live.LiveIndexer`, :class:`~de_ebsd.pipeline.orientation.indexing.DynamicalIndexer` and :class:`~de_ebsd.index.live.background.ScanBackground`), in the fused prepare kernel as on the torch path, instead of dividing by the scan's running mean. The running mean carried the bands of a scan's first grains. Against OIM, counting the points more than 5 degrees from every OIM point within 3 steps: a 200 x 200 Ni scan went from 599 to none, a counted 500 x 500 one from 3 to none; an integrating scan with no reference scored 0.52 for 0.32. There is no static background, search frames or ghost to keep. Pass ``background="static"`` for the old preparation, which :func:`~de_ebsd.index.appearance.fit_appearance` needs: its model prepares simulations the static way.


New Features
------------

- The in-plane search took several candidates (``candidates=K``): with two and a fine step, a pattern on a grain boundary indexed as one of its two grains rather than a third orientation; and :func:`~de_ebsd.index.live.retry_speckle` could also retry, after a scan, the points scoring below ``score_fraction`` of the map's median from seeds up to ``radius`` steps out.


0.7.0 (2026-11-19)
==================

API and Behaviour Changes
-------------------------

- Orientations and strains came out in OIM's (EDAX TSL) sample frame with no turn, as a real scan re-indexed by OIM confirmed, so :func:`~de_ebsd.core.frames.scan_euler`, :func:`~de_ebsd.core.frames.to_scan_frame` and :func:`~de_ebsd.core.frames.scan_tensor` no longer turned them 90 degrees about the surface normal and were deprecated, ``SCAN_TURN`` was removed, and ``Match.orientation`` and ``PhaseDictionary.orientations`` were deprecated in favor of their ``euler``. (`#42 <https://github.com/directelectron/de-ebsd/pull/42>`_)


New Features
------------

- :class:`~de_ebsd.index.LiveIndexer` took ``candidates=K`` to refine each pattern from up to K distinct search entries and keep the one that matches it best, which on a simulated Ni scan cut the points indexed more than 5 degrees off from 1.4 % to 0.3 % at four candidates, for about a quarter of the throughput; the default is still one. (`#39 <https://github.com/directelectron/de-ebsd/pull/39>`_)
- An energy-resolved :class:`~de_ebsd.sim.MasterPattern` kept the Monte Carlo weight each energy carries (:attr:`~de_ebsd.sim.MasterPattern.energy_weights`, saved and loaded with it), and :meth:`~de_ebsd.sim.MasterPattern.collapse` summed its energies into one map, with those weights or others. (`#40 <https://github.com/directelectron/de-ebsd/pull/40>`_)
- :func:`~de_ebsd.index.appearance.fit_appearance` fitted how a detector sees the master on a scan's own indexed patterns -- energy weights, point spread, contrast and a residual background -- and built the master :class:`~de_ebsd.index.live.LiveIndexer` matches against from the fit, the indexer removing the fitted background from the real patterns. (`#40 <https://github.com/directelectron/de-ebsd/pull/40>`_)
- :class:`~de_ebsd.index.live.LiveIndexer` took ``search="inplane"``, a dictionary search with the in-plane rotation factored out, which on simulated Ni, Ti and Fe scans at 12 counts a pixel left 0-0.21 % of patterns more than 5 degrees off where the flat dictionary at the same step left 0.06-0.73 %, indexed with ``fit=True`` 1.8-2.5 times faster at 2 degrees and 2.7-5.3 times faster at 1.5 and 1 degree on a Titan X, held 1/40 to 1/80 of the flat dictionary's memory, and built in under a second. It takes one search candidate (``candidates=1``); :func:`~de_ebsd.index.live.retry_speckle` re-tries its speckle from the neighbors as it does the flat search's. (`#41 <https://github.com/directelectron/de-ebsd/pull/41>`_)
- :func:`~de_ebsd.index.live.retry_speckle` re-tried a finished scan's speckle (points that agree with none of their neighbors, :func:`~de_ebsd.index.neighbors.speckle_fraction`) from their neighbors' orientations, keeping one only where it matched the pattern better.


0.6.0 (2026-11-13)
==================

New Features
------------

- :class:`~de_ebsd.pipeline.orientation.indexing.DynamicalIndexer` takes ``refine_side``, the long side in pixels its refine and fits read the patterns at (128 by default, as before), so a scan with several frames a point can fit at a finer resolution.


Deprecations
------------

- The scattering-matrix backend is now ``backend="bloch_smatrix"`` and :class:`~de_ebsd.diffraction.BlochScatteringMatrixBackend` (module :mod:`de_ebsd.diffraction.smatrix`): it is Sturkey's scattering-matrix form of the Bloch-wave solve, not Ophus's PRISM, whose name it carried. ``"bloch_prism"``, ``BlochPrismBackend`` and ``de_ebsd.diffraction.prism`` still work, with a DeprecationWarning, and go in a later release. Results are unchanged.


Documentation
-------------

- The live-indexing guide has a figure of the indexer end to end (prepare, search, the 2 and 1 degree levels, the Gauss-Newton fit, the strain and its split, the scan's maps), and cites the work its strain fit and reference strain follow: Vermeij and Hoefnagels' integrated DIC, Tanaka and Wilkinson's pattern matching, and Wilkinson, Meaden and Dingley's HR-EBSD.


0.5.0 (2026-11-12)
==================

Bug Fixes
---------

- DynamicalIndexer now holds a lock of its own around every call into the live indexer, or the one passed as *lock*. Two threads indexing with one indexer at once, such as a live display and a scan, overwrote each other's rows in the shared device workspace and scored far outside a correlation (up to 1e12, or -inf), corrupting the orientations and scores they returned.


0.4.0 (2026-11-08)
==================

API and Behaviour Changes
-------------------------

- :func:`~de_ebsd.index.phase_from_crystal` gave its orix phase a lattice in Angstrom, the unit orix and diffsims compute d-spacings in, where it used to pass the crystal's nanometres through, and kept a hexagonal or trigonal crystal's atoms at their own fractional coordinates, where orix had moved them off their sites.
- Atoms were drawn in Jmol's element colors, from one table (:data:`~de_ebsd.viz.ELEMENT_COLORS`, 37 elements), so the 14 elements de-ebsd colored before changed color, and :func:`~de_ebsd.viz.patterns.crystal_structure_figure` drew a cell's atoms on its faces, edges and corners as well as the ones inside it.


New Features
------------

- :class:`de_ebsd.crystal.Phase` is a phase as an application lists it -- a name, its CIF and the orix structure read through :func:`~de_ebsd.index.io.phase_from_cif` -- and :mod:`de_ebsd.crystal.cod` searches the Crystallography Open Database by elements (one row per structure, the most-studied first) and fetches an entry's CIF, with the standard library only. :data:`de_ebsd.viz.PHASE_COLORS` and :func:`~de_ebsd.viz.phase_color` are the phase palette SpyDE and Autopilot share.
- :class:`~de_ebsd.Setup` described a microscope set-up once -- a :class:`~de_ebsd.Microscope` with an :class:`~de_ebsd.EBSDDetector` or the new :class:`~de_ebsd.TEMDetector` (camera length, screen width, stage tilts) -- with :data:`~de_ebsd.sim.microscope.FIELDS` giving its editable numbers' labels, units and ranges for a user interface, ``detector_to_sample`` on both detectors, and :mod:`de_ebsd.io.hyperspy` reading and writing it in a HyperSpy signal's metadata; :meth:`~de_ebsd.diffraction.kinematic.KinematicPatternModel.spots_on` placed kinematic spots on a TEM screen in pixels, and :func:`~de_ebsd.viz.unit_cell` gave a crystal's cell with its face, edge and corner atoms.
- :class:`~de_ebsd.index.live.LiveIndexer` is the one multi-phase indexer for either physics: a phase's master may now be a :class:`~de_ebsd.sim.KinematicMaster`, sampled onto the Lambert grid by the new :meth:`~de_ebsd.sim.KinematicMaster.to_master_pattern`; frames may be CuPy (any DLPack) arrays, read in place, or one ``(H, W)`` frame; ``search_shape`` and ``refine_shape`` may be one number, the long side in the detector's aspect; :meth:`~de_ebsd.index.live.LiveIndexer.phase_entries` and :meth:`~de_ebsd.index.live.LiveIndexer.phase_rotations` count dictionary entries within a phase. :func:`~de_ebsd.index.live.fused_fit_available`, :func:`~de_ebsd.index.live.fitted_refine_steps_deg` and :func:`~de_ebsd.index.live.dynamical_indexing_available` say what the device can do, without reaching into private modules.
- :func:`~de_ebsd.index.search_pattern_center` found a scan's pattern center from its own patterns when it was not known to within the reach of :func:`~de_ebsd.index.determine_pattern_center`: a coarse-to-fine grid of candidate centers, each scored by how far each pattern's best dictionary match stands above the rest, then fitted from dictionary seeds by :func:`~de_ebsd.index.solve_pattern_center`, searched first around a given ``start=``, and against a blurred static background as well when the patterns may be one crystal's; :func:`~de_ebsd.index.looks_like_kikuchi` tells Kikuchi patterns from other frames before a search is spent on them, :func:`~de_ebsd.index.dictionary_scores` scores patterns against a dictionary too large to keep, and :func:`~de_ebsd.index.bin_pattern` bins patterns to a size.
- Add ``de_ebsd.pipeline``: the EBSD pipeline Autopilot runs (indexing, pattern-center calibration, refinement, crystal maps, the set-up, spots, unit cells, phases and the accelerator lock), moved here verbatim from Autopilot. It overlaps parts of the rest of de_ebsd; those are reconciled one behavior at a time.
- Kinematic Kikuchi bands are a second master beside the dynamical one: :class:`~de_ebsd.sim.KinematicMaster` draws :class:`~de_ebsd.sim.kinematic_bands.Reflectors` (:func:`~de_ebsd.sim.kinematic_bands.cubic_reflectors`, or :func:`~de_ebsd.sim.kinematic_bands.reflectors_from_phase` from a Crystal or an orix phase) and projects, builds a :class:`~de_ebsd.index.DictionaryIndexer` and is refined by :func:`~de_ebsd.index.refine_orientation` through the same geometry as a :class:`~de_ebsd.sim.MasterPattern`, with no Bloch-wave simulation; :func:`~de_ebsd.sim.kinematic_bands.band_lines` and :func:`~de_ebsd.sim.kinematic_bands.zone_axis_points` give its band overlay in detector pixels. :class:`~de_ebsd.index.DictionaryIndexer` gains :meth:`~de_ebsd.index.DictionaryIndexer.match` (the ``keep`` best entries per pattern), :meth:`~de_ebsd.index.DictionaryIndexer.from_patterns` (a dictionary already simulated), ``rotations=`` (any orientation set, such as :func:`~de_ebsd.index.sample_orientations`), ``dynamic_background=`` and ``progress=``; :func:`~de_ebsd.index.refine_orientation` takes ``progress=``; and :func:`~de_ebsd.index.orientation_similarity_map`, :func:`~de_ebsd.index.merge_phases` and :func:`~de_ebsd.index.average_dot_product_map` read an indexed scan. :func:`~de_ebsd.index.to_crystal_map` takes Bunge Euler angles, and its quality is optional.
- de-ebsd took over what SpyDE and Autopilot each carried: Bunge Euler conversions and a point-group-aware :func:`~de_ebsd.core.rotation.misorientation_deg`, the explicit turn into a scan's frame (:mod:`de_ebsd.core.frames`), :func:`~de_ebsd.core.device.default_device`, a ``lock=`` on every indexer and refinement for an application sharing one accelerator between threads, :func:`~de_ebsd.index.phase_from_cif`, and a public :func:`~de_ebsd.viz.ipf_colors`.


Bug Fixes
---------

- :meth:`MasterPattern.project <de_ebsd.sim.MasterPattern.project>` given a quaternion tensor that requires a gradient detached it, so a projection was not differentiable in the orientation; it is now.


0.3.0 (2026-11-05)
==================

New Features
------------

- ``de_ebsd.index.live.common.pool_into`` averages frames into a buffer the caller owns, at the refine shape; ``observe``, ``prepare`` and ``index`` take such a stack in place of the frames, so each frame is read at full resolution once. (`#21 <https://github.com/directelectron/de-ebsd/pull/21>`_)


Bug Fixes
---------

- A pattern the strain fit could not move kept its seed orientation instead of stopping its whole batch with a singular-matrix error. (`#18 <https://github.com/directelectron/de-ebsd/pull/18>`_)


Performance
-----------

- ``LiveIndexer.index`` allocates nothing on the device once it has run: the indexer holds its working buffers from when it is built, and ``index`` takes an ``out=`` for its results. A 1,024-frame ``index(fit=True)`` peaked at 32 MiB rather than 260 MiB on a Titan X, with the same results to the bit. (`#21 <https://github.com/directelectron/de-ebsd/pull/21>`_)


0.2.1 (2026-10-26)
==================

Bug Fixes
---------

- :meth:`~de_ebsd.crystal.Crystal.from_cif` counted each atom of a hexagonal crystal once, where hcp Ti used to come out with 6 or 12 atoms per cell and three or six times its density, and it read a rhombohedral structure given on rhombohedral axes, which it used to refuse. (`#16 <https://github.com/directelectron/de-ebsd/pull/16>`_)


0.2.0 (2026-10-23)
==================

API and Behaviour Changes
-------------------------

- Public arguments are named in full and the same way everywhere: ``pc``, ``pc0`` and ``pc_ref`` are ``pattern_center`` (and ``reference_pattern_center``, for ``hrebsd`` and ``remap_reference``) including ``EBSDDetector(pattern_center=...)``; ``lm_lambda`` and ``lam0`` are ``damping``; ``lr`` and ``pc_lr`` are ``learning_rate`` and ``pattern_center_learning_rate``; ``refine_pc`` is ``refine_pattern_center``; ``n_iters`` is ``n_iterations``; ``sf`` is ``structure_factors``; and the blur width of ``remove_dynamic_background`` is ``sigma``. ``refine_hr`` now leaves the pattern center alone unless ``refine_pattern_center=True``, like the other refiners, and ``partition_strong_weak`` no longer takes ``u_mod``.
- The package was renamed from ``torchebsd`` to ``de_ebsd`` (distribution ``de-ebsd``); there is no legacy import alias, so ``import torchebsd`` must become ``import de_ebsd``.
- ``de_ebsd.index.live`` is a package (``indexer``, ``background``, ``deformation``, ``calibration``); ``LiveIndexer`` keeps its methods, and the scan's static background is reached as ``indexer.background``. ``direction_cosines_from_pc`` is ``direction_cosines_from_pattern_center``.


New Features
------------

- :meth:`~de_ebsd.Crystal.explore` opens a STEM orientation explorer linking a band-line sphere, the crystal structure, and a projection of geometric Kikuchi lines and kinematic spots, with no master pattern needed. :func:`~de_ebsd.index.hrebsd` measures small orientation and strain shifts by cross-correlating patterns against a reference, and :func:`~de_ebsd.index.remap_reference` rotates a reference onto a neighboring pattern first. (`#3 <https://github.com/directelectron/de-ebsd/pull/3>`_)
- :class:`~de_ebsd.index.LiveIndexer` indexes EBSD patterns as a scan streams them, at over 8000 patterns a second on a GPU: a dictionary search against dynamical master patterns, then a refine of every orientation, with the static and dynamic backgrounds taken from the frames themselves. :meth:`~de_ebsd.index.LiveIndexer.refine_pattern_center` fits the pattern center shared by a batch to about 0.001, and :meth:`~de_ebsd.index.LiveIndexer.set_pattern_center` moves to a new center without rebuilding the dictionary. (`#4 <https://github.com/directelectron/de-ebsd/pull/4>`_)
- :meth:`~de_ebsd.MasterPatternSimulator.compute` gained a ``progress(done, total)`` callback, called as each batch of beam directions is simulated, so an application can show how far a long simulation has got. (`#7 <https://github.com/directelectron/de-ebsd/pull/7>`_)
- :meth:`~de_ebsd.index.LiveIndexer.index_with_strain` fits each live-indexed pattern's deviatoric strain together with its orientation, against the dynamical master, and :meth:`~de_ebsd.index.LiveIndexer.strain_from_reference` measures strain relative to a reference pattern. Frames are now divided by the static background rather than having it subtracted, and :meth:`~de_ebsd.index.LiveIndexer.restart_static` can start the static background from a search's frames and blur it for a single crystal.


Bug Fixes
---------

- :func:`~de_ebsd.index.determine_pattern_center` recovered the pattern center from a start 0.03 off on a real dynamical master, where it used to see no slope and stay put, and no longer failed with a singular matrix when a sampled direction landed on a pole; a new ``blur`` argument sets its coarse-to-fine schedule (``blur=None`` restores the old fit). (`#1 <https://github.com/directelectron/de-ebsd/pull/1>`_)
- A simulated master pattern recorded ``repr(crystal)`` in ``metadata["crystal"]`` where an EMsoft-imported one recorded the :class:`~de_ebsd.crystal.Crystal`, so :class:`~de_ebsd.index.DictionaryIndexer` could not derive the point group from a master de-ebsd had just produced.


Performance
-----------

- :class:`~de_ebsd.index.LiveIndexer` builds its search dictionary in place and scores it a chunk of entries at a time, so a low-symmetry phase needs about the dictionary's own size on the GPU rather than three times it (a monoclinic phase's 3° dictionary: 4.5 GB → 1.55 GB). A new ``dtype`` argument stores the dictionary in float16, the default on GPUs with tensor cores, which halves it again.


Removals
--------

- Removed ``SetupWidget`` (use ``MicroscopeWidget``, now also exported from ``de_ebsd``), ``StructureFactors.as_torch_lut``, ``KinematicPatternModel.band_hkl`` and ``Microscope.vacuum_wavelength``, none of which was used; ``orientation_from_zone_axis`` is no longer re-exported from ``de_ebsd.viz.explorer``.
- The geometry-only ``KinematicalBackend`` (``backend="kinematical"``) is removed, and ``MasterPatternSimulator`` now defaults to ``backend="bloch_prism"``, the accurate batched Bloch-wave solver; pass ``backend="bloch"`` for the one-direction-at-a-time float64 reference.


Documentation
-------------

- Dictionary and spherical indexing examples were added, each a closed round trip on a synthetic two-grain scan with known orientations, and the gallery was regrouped into ``examples/simulation`` and ``examples/indexing``.
- The documentation is built and published to GitHub Pages by a new Docs workflow, and the build no longer warns on a clean checkout.


Maintenance
-----------

- One implementation each of the rotation-vector conversion, the master-pattern lookup, the Levenberg-Marquardt damping schedule, device selection and the numerical floors; the version is read from ``de_ebsd.__version__``; the design notes moved into ``docs/dev``; NOTICE credits EMsoft, kikuchipy, orix and EMSphInx; the repository is formatted with ``ruff format``, checked in CI.
- Shared helpers (skew matrix, rotation-vector conversion, detector rays, row normalizer, test band master) now live in one place each instead of being copied between modules, and source docstrings no longer point at the planning notes.
- The viz widgets' embedded JavaScript moved into standalone ``.js`` files shipped as package data.
- de-ebsd was set up for release on PyPI, with a license file, a towncrier changelog and Prepare Release / Release workflows.


0.1.0
=====

Initial development version (not published).
