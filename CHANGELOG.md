# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.9.0] - 2026-11-29

Fix release for `apply_taper_to_geometry()` on non-rectangular arrays. It
raises errors where it used to return uniform weights or ignore arguments,
hence the minor version.

### Fixed

- `apply_taper_to_geometry()` without `Nx` and `Ny` returned a
  cosine-squared-on-pedestal shape for `'taylor'` and uniform weights for
  `'hamming'` and `'hanning'`. `'taylor'` now evaluates Taylor's
  circular-aperture distribution, and the windows are the 1D windows
  rotated about the center. On circular apertures 8 wavelengths in radius,
  -25, -30 and -35 dB Taylor designs reach their design level to within
  1.1 dB, where the old shape landed 2.4-7 dB below it at 0.05-0.10 lower
  taper efficiency
- The radial tapers measure radius on the second-moment ellipse of the
  element positions, so elliptical arrays are tapered along both axes. The
  documentation's 8 x 5 wavelength elliptical example reaches -30.2 dB for
  a -30 dB design, against -20.7 dB before

### Added

- `taylor_taper_circular()`: Taylor's circular-aperture distribution
  (Taylor 1960) at normalized radii; its Hankel transform matches the
  closed-form pattern to 1e-10. Raises `ValueError` for `|sidelobe_dB|`
  below 17.57 dB, the uniform circular aperture's level

### Changed

- `'gaussian'` in `apply_taper_to_geometry()` without grid dimensions
  reads `sigma` as a fraction of the aperture diameter, as
  `gaussian_taper_1d()` and the `Nx`/`Ny` path do; it was a fraction of
  the radius. At the default `sigma=0.4` the edge weight of a circular
  array rises from -27.1 dB to -6.8 dB, and the peak sidelobe of an
  8-wavelength-radius array from -40.8 dB to -21.5 dB. `sigma=0.2`
  reproduces the old taper on circular arrays
- `apply_taper_to_geometry()` raises `ValueError` for an unknown taper
  name, for only one of `Nx` and `Ny`, for `Nx * Ny` different from the
  element count, and for `'chebyshev'` without `Nx` and `Ny`, where it
  used to return uniform weights or ignore the grid dimensions. It raises
  `TypeError` for a keyword argument the taper does not take, such as
  `sidelobe_dB` for `'hamming'`, which both paths used to ignore.
  `'uniform'` is accepted by name

## [1.8.0] - 2026-11-25

Feature release: the Phase 3 additions from the review roadmap. Each new
function is checked against a textbook closed form, a published example
or Monte Carlo simulation in the test suite.

### Added

- `pattern_summary()`: beam direction (located when not given),
  directivity, half-power and first-null beamwidths and peak sidelobe in
  two cuts through the beam, the peak sidelobe over the whole front
  hemisphere, and grating lobes. `compute_first_null_beamwidth()` for 1D
  cuts
- `bayliss_taper_1d()` and `bayliss_taper_2d()`: Bayliss difference
  tapers (Haupt eqs. 3.33-3.35); peak sidelobes within 0.4 dB of design
  for 32-128 elements, exact boresight null
- `random_error_sidelobe_level()`: average sidelobe level from random
  amplitude, phase and position errors and element failures (exact form
  of Haupt eqs. 2.118-2.122), within 0.3 dB of Monte Carlo
- `dipole_mutual_impedance()` and `dipole_impedance_matrix()`:
  induced-EMF impedances of parallel thin dipoles (Balanis eq. 8-68),
  matching Balanis's side-by-side and collinear closed forms to 1e-8 ohm
- `phased_array.doa`: `generate_snapshots`, `sample_covariance`,
  `bartlett_spectrum`, `capon_spectrum`, `music_spectrum`, `root_music`,
  `esprit`, `estimate_num_sources` (MDL/AIC), `find_spectrum_peaks`,
  `crb_ula_single_source`; root-MUSIC reaches 1.04x and ESPRIT 1.42x the
  Cramer-Rao bound in the tests
- `phased_array.synthesis`: `binomial_taper_1d`, `woodward_lawson_weights`,
  `least_squares_weights` (Haupt Tables 3.1 and 3.2 reproduced)
- `phased_array.io`: `read_touchstone` / `write_touchstone` (Touchstone
  v1 S-parameters) and `load_element_pattern_csv`;
  `GriddedElementPattern.from_table`
- `patch_design()` and `rectangular_patch_element()`: transmission-line
  design equations and the cavity-model patch field (Balanis Ch. 14);
  Example 14.1 gives 89.5 and 77.2 deg E- and H-plane beamwidths
- User guide pages for DOA, synthesis and data import; API entries for
  functions added in 1.6.0 that were missing from the reference

### Changed

- `quantization_sidelobe_level()` evaluates the exact expectation through
  `random_error_sidelobe_level()` (values change by under 0.001 dB)

### Notes

- Haupt's worked Bayliss example (p. 141) uses the Taylor parameter, and
  Table 3.2 lists 0.667 for the N = 6 binomial efficiency where the
  weights give 0.677; the tests do not use those values.

## [1.7.0] - 2026-11-25

Maintenance release: supported Python versions, packaging metadata, a
faster array factor, local random generators, and docs whose code runs
in CI.

### Changed

- **Behavior change:** Python 3.10 or newer is required (3.9 reached end
  of life in Oct 2025). Dependency floors move to the oldest releases
  with Python 3.10 wheels: numpy>=1.21.3, scipy>=1.7.2,
  matplotlib>=3.5.0. CI tests Python 3.10 through 3.14
- **Behavior change:** `frequency_to_k()` and `frequency_to_wavelength()`
  use the exact speed of light, 299792458 m/s, like the wideband module
  (they used 3e8; 10 GHz is 2.998 cm, k changes by 0.07%)
- **Behavior change:** `analyze_instantaneous_bandwidth()` bisects for
  the bandwidth at which squint reaches the tolerance instead of
  extrapolating linearly from the first failing bandwidth. Results rise
  slightly in simple cases (16x16 phase-only, 2 deg tolerance:
  23.8/11.7/6.9/4.0% at 15/30/45/60 deg, was 22.2/11.1/6.5/3.7%) and a
  lot where a grating lobe makes squint jump (a hybrid case went from
  5.4% to 35%)
- `array_factor_vectorized()` and `array_factor_uv()` evaluate in angle
  chunks with bounded memory (87 MiB peak for 4096 elements on a 181x361
  grid instead of a 4 GiB intermediate) and factor the sum over x and y
  when elements lie on a rectilinear lattice. Measured with
  `benchmarks/bench_array_factor.py`: 3.7x, 7.0x and 14.8x faster than a
  NumPy loop over elements for 8x8, 16x16 and 32x32 arrays; random
  positions run at 0.9x. The previous "50-100x faster" claim was not
  supported by measurement (the old code ran at 0.8-0.9x the element
  loop) and has been replaced in the README, docs and notebook
- `mutual_coupling_matrix_theoretical()` is vectorized (was an O(N^2)
  Python loop) and built in place, peaking near 34 N^2 bytes; results are
  identical
- `array_factor_vectorized()` and `array_factor_uv()` broadcast scalar
  weights for every geometry, and use the lattice path only for grids of
  256 or more angles, so single-direction calls keep their 1.6 speed
- Random functions (`thin_array_random`, `thin_array_density_tapered`,
  `thin_array_genetic_algorithm`, `simulate_element_failures`) no longer
  call `np.random.seed`, which reset the caller's global random stream.
  An int seed uses a local `RandomState` and reproduces the results of
  earlier releases for the same seed; `seed=None` draws from NumPy's
  global generator as before; a `numpy.random.Generator` or
  `RandomState` can be passed instead

### Added

- `analyze_graceful_degradation(..., seed=...)`
- `quantization_lobes(..., element_spacing=...)` folds lobe positions by
  the array's pattern period, so lobes that alias into visible space are
  reported where they appear
- `phased_array/py.typed`: type checkers now use the inline annotations
- `benchmarks/bench_array_factor.py`

### Fixed

- `compute_beam_squint()` documented the squint sign backwards

### Documentation

- Every Python code block in the Sphinx docs runs in CI
  (`tests/test_docs_snippets.py`, marker `docs`), as does
  `Phased_Array_Demo.ipynb` (`tests/test_notebooks.py`); Sphinx and Read
  the Docs build with warnings as errors
- Fixed the remaining outdated examples (visualization, wideband,
  geometry, polarization, quickstart, theory, troubleshooting) and the
  cookbook recipes that printed wrong sidelobe numbers from fixed index
  ranges; the scan-limit values for 0.6 and 0.7 wavelength spacing are
  41.8 and 25.4 deg

### Packaging

- PEP 639 license metadata (`license = "MIT"`, `license-files`), which
  needs setuptools>=77
- ruff replaces the flake8 check; mypy runs as an informational CI job
- The release workflow runs the tests and checks that the tag matches
  the package version before building

## [1.6.0] - 2026-11-24

Correctness release. A review against Balanis (*Antenna Theory*, 3rd ed.)
and Haupt (*Antenna Arrays: A Computational Approach*) found the core
pattern, directivity and taper math correct, and these defects in the
surrounding modules. `tests/test_textbook_benchmarks.py` now pins the
package to textbook values.

### Changed

- **Behavior change:** `array_factor_fft()` used the opposite sign from
  the `exp(+j k r.u)` array-factor convention, so a steered beam appeared
  at the mirror angle, and its u/v axes were off by half a bin. It now
  equals `array_factor_uv()` on the returned grid (FFT bin centers,
  `u[n_u // 2] == 0`) and raises `ValueError` when `n_u < Nx` or
  `n_v < Ny` instead of silently returning fewer points
- **Behavior change:** `compute_pattern_cuts()` takes its second cut on
  the great circle through the beam direction, orthogonal to the
  `phi0` plane (unchanged when `theta0_deg=0`), and normalizes both cuts
  to one shared peak. Before, the second cut passed through broadside and
  was normalized to its own maximum, so for a 10x10 array scanned to
  30 deg it was drawn at 0 dB although it peaked 17 dB below the beam.
  Values below -100 dB relative to the peak are now clipped at -100 dB
- **Behavior change:** `adaptive_weights_gsc()` adapted on `y = w^H x`
  while its weights are applied as `w^T a`, so it nulled the mirror image
  of the interferer. It now uses `y = w^T x` like `adaptive_weights_smi()`,
  scales the quiescent weights for unit look-direction response (was
  `sqrt(N)`), and uses normalized LMS with default `mu=0.1`. The previous
  raw LMS step diverged to NaN for the documented example
- **Behavior change:** `active_reflection_coefficient()`,
  `active_impedance()`, `vswr_vs_scan()` and
  `active_scan_impedance_matrix()` assumed `C = I + S`, while
  `mutual_coupling_matrix_measured()` returns the impedance form
  `(I + S)(I - S)^-1` by default (|Gamma| 0.895 instead of 0.517 on a
  random 4-port). They take a `formulation` argument (default
  `'impedance'`) and compute `(S w)_n / w_n`. Results for matrices from
  `mutual_coupling_matrix_theoretical()` change; pass
  `formulation='voltage'` for the previous numbers
- **Behavior change:** `rotate_pattern()` returns the input grid with the
  rotated pattern. It used to return the input points rotated forward,
  which did not match the returned pattern, and it now raises
  `ValueError` for non-2D input instead of returning 1D data unrotated.
  Phi grids such as `[-pi, pi]` are handled; they used to lose half the
  sphere to zero fill
- **Behavior change:** `create_rectangular_subarrays()` puts elements
  left over by a non-divisible split into partial edge subarrays. They
  were silently added to subarray 0 (10x10 with 4x4 subarrays: 52
  elements in subarray 0; a beam steered to 10 deg peaked at 1.4 deg)
- **Behavior change:** `create_elliptical_array(grid_type='triangular')`
  uses an equilateral lattice centered on the ellipse. It sized rows with
  `dy` instead of the `sqrt(3)/2` pitch and stopped short of `+b`
  (9.09 of 10 wavelengths). The rectangular grid is unchanged
- `monopulse_weights()` splits the difference halves about the array
  centroid and gives elements on the split line zero weight: odd-sized
  arrays now have an exact boresight null (5x5 was -14 dB), and an
  uncentred array no longer returns the sum pattern for `delta_az`. It
  raises `ValueError` when the array has no extent in the split direction
  (e.g. `delta_el` on a linear array along x) instead of returning zeros
- `compute_half_power_beamwidth()` uses the exact `10*log10(0.5)`
  threshold instead of -3.0 dB

### Fixed

- `compute_beam_squint()` and `compute_pattern_vs_frequency()` reported
  zero squint for `'hybrid'` steering because the element phase shifts
  were recomputed at every frequency. `steering_vector_hybrid()` gains
  `center_frequency` (default: `frequency`); phase shifts are set there
  and only the subarray delays scale. 32x32 array, 8x8 subarrays, 45 deg,
  20% band: phase 6.83 deg, hybrid 0.33 deg (was 0.0), TTD 0.0
- `surface_wave_scan_angle()` always returned `sqrt(er)` as the surface
  wave index, so it put blindness at broadside for any substrate height.
  It now solves the grounded-slab TM0 dispersion relation; er = 12.8,
  h = 0.06, d = 0.5 gives 45.6 deg, consistent with Pozar and Schaubert
  (1984), and stays valid for substrates many wavelengths thick. Returns
  90 when no blind angle falls in visible space
- `compute_scan_loss()` used unit weights as the broadside reference, so
  an amplitude taper counted as scan loss (-8.8 dB at broadside for a
  Taylor -35 dB taper); it now uses `|weights|` steered to broadside and
  includes `geometry.z`
- `analyze_graceful_degradation()` measured the -3 dB main-beam skirt as
  the "sidelobe" (-3.7 dB for a uniform 16x16 array) and reported no
  change for steered weights. It now takes a cut through the beam,
  measures the peak sidelobe outside the first nulls, and returns
  `sidelobe_ref_dB`. The beam direction is refined below a beamwidth, so
  large arrays steered off the principal planes are cut through the beam
- `GriddedElementPattern` returned zero field for half of a
  `[-pi, pi]` phi grid; queries now wrap into the grid's own range and an
  open full-turn grid is closed at the 2*pi seam
- Thinning functions set `element_indices` relative to the input
  geometry and dropped `tx`/`ty`/`tz`; indices now map to the original
  array and tangents are kept
- `create_rectangular_array()`, `create_triangular_array()` and
  `create_elliptical_array()` raised `UFuncTypeError` for integer spacing
  and wavelength
- `taylor_taper_1d()` returned NaN for a positive `sidelobe_dB`; both
  signs are accepted, as in `chebyshev_taper_1d()`
- `chebyshev_taper_1d()` no longer emits SciPy's spectral-analysis
  warning
- `compute_sinr_improvement()`, `plot_adapted_pattern()` and
  `analyze_quantization_effect()` ignored `geometry.z`
- `plot_pattern_uv_space()` raised `UnboundLocalError` with grating
  circles but no visible-region circle
- `analyze_instantaneous_bandwidth()` reported `ibw_ratio` 1.5 when the
  bandwidth exceeded the search range; at the +/-50% limit it is 3.0
- `mutual_coupling_matrix_theoretical()` raises `ValueError` for an
  unknown `coupling_model` instead of returning zero coupling

### Added

- `array_manifold()`: the received signal vector `exp(+j k r.u)` (the
  conjugate of `steering_vector()`), for building snapshots
- `compute_peak_sidelobe_level()` for 1D cuts
- `quantization_sidelobe_level()` (average sidelobe floor from
  uncorrelated phase quantization, Haupt eq. 2.119) and
  `quantization_lobes()` (positions `u_s (1 + m 2^B)` and levels
  `1 / |1 + m 2^B|`, within 0.6 dB of simulation)
- `export_pattern_2d_csv(angle_unit=...)`, with a warning when
  degree-labelled values look like radians
- `tests/test_textbook_benchmarks.py` and regression tests for each fix
  (308 -> 458 tests)
- Docs: new Conventions page (units, sign convention, snapshot rule,
  field vs power, hemisphere vs full-sphere directivity, coupling forms)

### Deprecated

- `quantization_sidelobe_increase()`: it returns `20*log10(2*sigma)`,
  which does not depend on array size or taper and is 10-25 dB off both
  textbook models. Use `quantization_sidelobe_level()` or
  `quantization_lobes()`

### Security

- `load_pattern_npz()` loads with `allow_pickle=False`; a crafted `.npz`
  could previously run code on load

### Documentation

- Getting Started (`concepts.rst`): fixed calls with wrong argument names
  and order, dB conversion of field magnitude with `10*log10` (halving
  every dB value), the grating-lobe scan table (0.55/0.60/0.70 lambda give
  54.9/41.8/25.4 deg, not 65/56/46), and positions described as
  wavelengths instead of meters
- Beamforming and Impairments guides: snapshots built with
  `array_manifold()`, and every example matches the current signatures

## [1.5.0] - 2026-09-26

### Changed

- **Behavior change:** `element_pattern()` now returns a field amplitude
  instead of a power quantity. Every pattern utility multiplies the
  element pattern into the (field) array factor and then takes
  `|EP * AF|**2`, so the old power-valued return was squared a second
  time. Previously a `max_gain_dBi=6` element added 12 dB, and the
  default `cos_exp_theta=1.0` rolled off as cos^2 in power (-6 dB at
  60 degrees) instead of cos^1 (-3 dB). Now `max_gain_dBi` is applied as
  `10**(dBi/20)` and `cos_exp_theta` is the power-pattern exponent, with
  the field using half of it. Absolute pattern levels and off-broadside
  roll-off from `total_pattern`, `compute_full_pattern`,
  `compute_pattern_cuts` and `array_factor_conformal` change for anyone
  passing `element_pattern` or `element_pattern_cosine_tapered`
  (thanks @bhicks-leolabs, #10)

### Fixed

- `element_pattern_cosine_tapered()` now yields the requested half-power
  beamwidth; before the fix its pattern was -6 dB (not -3 dB) at
  `theta_3dB_deg`
- `element_pattern()` no longer emits a NaN `RuntimeWarning` for rear
  hemisphere angles with a fractional exponent (including the default
  after the change above, and rear-facing elements in
  `array_factor_conformal`)

## [1.4.1] - 2026-09-05

### Fixed

- `compute_directivity` no longer calls `np.trapz`, which NumPy removed
  in 2.4 (deprecated in 2.0). The function raised `AttributeError` on
  any NumPy 2.4 or newer install. It now uses
  `scipy.integrate.trapezoid`, which is available across the supported
  NumPy 1.x and 2.x range; SciPy is already a required dependency
- `compute_directivity` now weights each theta row by the exact solid
  angle of its spherical cell. This exactly integrates isotropic
  patterns and can reduce quadrature error for pole-peaked patterns;
  it is not a general elimination of integration bias. Method
  contributed by @bhicks-leolabs (#8)
- Grid validation accepts uniformly sampled `float32` coordinates
  while still rejecting materially non-uniform grids. Integration uses
  float64 coordinates and shared midpoint cell boundaries to avoid gaps
  from rounded spacing, with a stable solid-angle formula for narrow
  polar caps
- The uniformity tolerance scales with the axis span rather than the
  array dtype. Upcasting an accepted `float32` grid to `float64`
  changes no coordinate value and no longer turns the call into a
  `ValueError`
- `compute_directivity` rejects a phi axis spanning more than 2*pi.
  A grid built in degrees previously returned a directivity below 1,
  which is not physically reachable, with no error
- `compute_directivity` converts its inputs with `np.asarray`, so
  nested sequences raise the documented `ValueError` instead of
  `AttributeError`

### Changed

- `compute_directivity` validates its grid and raises `ValueError` with
  an actionable message for inputs it cannot integrate: non-2D or
  mismatched arrays, non-finite values, a single-sample axis, an
  `indexing='xy'` or transposed mesh, non-uniform or descending
  spacing, theta outside [0, pi], or phi spanning more than 2*pi.
  Previously such inputs returned a plausible-looking number
- `compute_directivity` docstring now states the grid contract, the
  piecewise-constant power approximation, and that exact isotropic
  integration is an invariant rather than a general accuracy
  guarantee: for smooth patterns that vanish at the poles the previous
  `sin(theta)` rule can still be the more accurate of the two. It also
  records that `compute_full_pattern` output cannot be passed in
  directly, since that function returns 1D axes and a dB pattern
- `conda.recipe/meta.yaml` tracks 1.4.1; its `sha256` is reset and must
  be refilled from the published 1.4.1 sdist before submission

### Added

- `tests/test_directivity.py`: acceptance tests against the public API
  on `create_theta_phi_grid` output, and regression tests covering
  analytic directivities (isotropic, short dipole, `cos(theta)**10`,
  an azimuth-dependent pattern), convergence at 10, 5, 2.5 and 1.25
  degree theta spacing, partial-sphere and partial-azimuth grids,
  amplitude and phase invariance, float32 grids, narrow polar caps,
  analytic half-wavelength linear arrays, and grid validation.
  `compute_directivity` previously had no tests
- CI `deps` job explicitly testing three dependency sets:
  Python 3.9 with the oldest declared minimums
  (NumPy 1.20.0, SciPy 1.7.0, Matplotlib 3.5.0), Python 3.11 with
  NumPy 1.26.4, and Python 3.12 with NumPy 2.4 or newer. Requirements
  are individually quoted and resolved together with the project;
  `pip check` rejects inconsistent dependency environments

## [1.4.0] - 2026-07-20

### Added

#### Vector (Polarized) Pattern Engine
- New `phased_array/vector_patterns.py` module wiring the v1.3.0
  polarization math into the pattern engine: polarized element models
  produce complex (E_theta, E_phi) components that multiply the array
  factor
- `VectorPattern` dataclass with `power`, `power_dB()`, `co_cross()`
  (Ludwig-3 x/y reference), `axial_ratio_map()`, and `xpd_map()`
- Polarized element factories: `dipole_element()` (x/y/z Hertzian
  dipole), `ideal_patch_element()` (cos^n co-pol, zero cross-pol),
  `cos_q_polarized_element()` (arbitrary Jones state; successor to the
  deprecated `cos_exp_phi`), `crossed_dipole_element()` (CP turnstile)
- `GriddedElementPattern` for measured/simulated element patterns
  (interpolated, usable anywhere an element function is accepted),
  with `from_scalar()` constructor
- `vector_total_pattern()`, `compute_full_vector_pattern()`,
  `compute_co_cross_pattern_cuts()`, `dual_pol_weights()`
- Conformal support: `element_rotation_matrices()`,
  `global_to_local_angles()`, and `vector_array_factor_conformal()`
  evaluate each element in its local frame and rotate fields back to
  the global spherical basis; `ArrayGeometry` gains optional element
  tangent fields (`tx`, `ty`, `tz`) to set the local polarization
  reference
- 36 new tests (`tests/test_vector_patterns.py`)

### Changed
- `array_factor_conformal()` now passes local (theta, phi) — both
  derived from the element's rotation matrix — to the element pattern
  function instead of local theta with global phi. Results are
  unchanged for the bundled phi-independent element models; custom
  phi-dependent callables now receive correct local angles
- Dropped Python 3.8 support (EOL October 2024); `requires-python >= 3.9`

## [1.3.2] - 2026-07-20

### Fixed
- `overlapped_subarray_weights()` raised `ImportError` for non-overlapped
  architectures (it imported `compute_subarray_weights` from the wrong
  module)
- `mutual_coupling_matrix_measured()` now implements the documented
  impedance formulation C = (I + S)(I - S)^-1. Pass
  `formulation='voltage'` to reproduce the previous C = I + S behavior
- `azel_to_thetaphi()` and `thetaphi_to_azel()` used inconsistent az/el
  conventions and were not mutual inverses. Both now use the documented
  convention (boresight +z, azimuth toward +x, elevation toward +y) and
  round-trip exactly
- `create_concentric_rings_array()` produced in-plane element normals
  (zero for the center element); all normals are now +z, consistent
  with the other planar array factories
- `compute_half_power_beamwidth()` now interpolates the -3 dB crossings
  instead of snapping to grid samples
- Docstring examples for `compute_null_depth`,
  `analyze_graceful_degradation`, `compute_beam_squint`, and
  `stokes_parameters` called functions with wrong arguments or asserted
  wrong expected values; all module docstrings now run as doctests in CI
- Importing the package no longer emits a `SyntaxWarning` from an
  invalid escape sequence in a docstring

### Deprecated
- The unused `cos_exp_phi` parameter of `element_pattern()` now emits a
  `DeprecationWarning` when set; the basic element model is
  phi-symmetric

### Added
- Test coverage for `utils.py` and `visualization.py` (previously
  untested): 48 new tests plus a doctest suite over all modules

## [1.3.1] - 2026-02-01

### Fixed
- Fixed import ordering in `__init__.py` and `beamforming.py` to satisfy isort linting

## [1.3.0] - 2026-02-01

### Added

#### Polarization Module (Issue #2)
- New `phased_array/polarization.py` module for polarization analysis
- `jones_vector()` - Create Jones vectors for polarization states
- `stokes_parameters()` - Compute Stokes parameters (S0, S1, S2, S3)
- `axial_ratio()` - Calculate polarization ellipse axial ratio
- `tilt_angle()` - Calculate polarization ellipse tilt angle
- `cross_pol_discrimination()` - Compute XPD between polarizations
- `polarization_loss_factor()` - Calculate PLF for polarization mismatch
- `co_pol_pattern()` - Extract co-polar component of radiation pattern
- `cross_pol_pattern()` - Extract cross-polar component of radiation pattern
- `ludwig3_decomposition()` - Ludwig-3 co/cross-pol decomposition

#### Coordinate Transforms (Issue #3)
- New `phased_array/coordinates.py` module for coordinate system conversions
- `antenna_to_radar()` - Convert antenna (theta/phi) to radar (az/el) coordinates
- `radar_to_antenna()` - Convert radar (az/el) to antenna (theta/phi) coordinates
- `antenna_to_cone()` - Convert antenna to cone/clock coordinates
- `cone_to_antenna()` - Convert cone/clock to antenna coordinates
- `rotation_matrix_roll()` - 3x3 rotation matrix for roll (x-axis)
- `rotation_matrix_pitch()` - 3x3 rotation matrix for pitch (y-axis)
- `rotation_matrix_yaw()` - 3x3 rotation matrix for yaw (z-axis)
- `rotate_pattern()` - Rotate radiation pattern by Euler angles with interpolation

#### Beam Spoiling (Issue #4)
- `quadratic_phase_spoil()` - Apply quadratic phase distribution for beam broadening
- `compute_spoil_factor()` - Calculate spoil factor for desired beamwidth
- `spoiled_beam_gain()` - Estimate gain of spoiled beam
- `spoiled_beamwidth()` - Estimate beamwidth of spoiled beam

#### Overlapped Subarrays (Issue #5)
- Extended `SubarrayArchitecture` dataclass with overlapped subarray support
  - New fields: `overlapped`, `subarray_elements`, `overlap_weights`
  - New method: `get_element_subarrays()` - Get subarrays containing an element
- `create_overlapped_subarrays()` - Create overlapped subarray architecture
- `overlapped_subarray_weights()` - Compute element weights for overlapped subarrays
- `compute_overlapped_pattern()` - Compute radiation pattern for overlapped architecture

#### Adaptive Beamforming SMI/GSC (Issue #6)
- `adaptive_weights_smi()` - Sample Matrix Inversion (MVDR) adaptive weights
- `adaptive_weights_gsc()` - Generalized Sidelobe Canceller adaptive weights
- `compute_sinr_improvement()` - Calculate SINR improvement from adaptation
- `plot_adapted_pattern()` - Visualize quiescent vs adapted patterns

#### Active Impedance/VSWR (Issue #7)
- `active_reflection_coefficient()` - Compute active reflection coefficient with coupling
- `active_impedance()` - Compute active impedance from reflection coefficient
- `vswr_vs_scan()` - Calculate VSWR for all elements versus scan angle
- `mismatch_loss()` - Compute mismatch loss from reflection coefficient
- `active_scan_impedance_matrix()` - Compute active impedance for all elements at scan angle

### Changed
- Updated `__init__.py` to export all 33 new functions
- Version bumped to 1.3.0

### Tests
- Added `tests/test_polarization.py` with 26 tests
- Added `tests/test_coordinates.py` with 15 tests
- Added `TestBeamSpoiling` class to `tests/test_beamforming.py` (7 tests)
- Added `TestAdaptiveBeamforming` class to `tests/test_beamforming.py` (4 tests)
- Added `TestOverlappedSubarrays` class to `tests/test_geometry.py` (8 tests)
- Added `TestActiveImpedance` class to `tests/test_impairments.py` (12 tests)

## [1.2.0] - Previous Release

### Added
- Wideband/TTD (True Time Delay) support
- Subarray configuration in Array Design
- Comprehensive Sphinx documentation

## [1.1.0] - Earlier Release

### Added
- Export module: patterns, weights, geometry, and coupling matrices to
  CSV, JSON, and NPZ formats
- Summary report generation
- Export buttons in the Streamlit app pages

## [1.0.0] - Initial Release

### Added
- Core array factor computation (vectorized and FFT-based)
- Rectangular, triangular, circular, elliptical array geometries
- Conformal array support (cylindrical, spherical)
- Sparse/thinned array generation
- Beamforming with amplitude tapers (Taylor, Chebyshev, etc.)
- Null steering (projection and LCMV methods)
- Multi-beam pattern generation
- Impairment models (mutual coupling, quantization, failures, scan blindness)
- 2D and polar pattern visualization
- Interactive 3D visualization with Plotly
- UV-space pattern representation
