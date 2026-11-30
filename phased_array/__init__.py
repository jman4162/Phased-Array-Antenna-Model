"""
Phased Array Antenna Modeling Package

A comprehensive Python library for computing and visualizing phased array
antenna radiation patterns, including:

- Vectorized array factor computation with bounded memory and a fast
  path for elements on a rectilinear lattice
- FFT-based pattern computation for uniform rectangular arrays
- Various array geometries (rectangular, circular, conformal, sparse)
- Beamforming techniques (tapering, null steering, multi-beam)
- Direction-of-arrival estimation (Bartlett, Capon, MUSIC, root-MUSIC, ESPRIT)
- Linear array factor synthesis (binomial, Woodward-Lawson, least squares)
- Realistic impairments (mutual coupling, quantization, failures, scan blindness)
- Vector (polarized) patterns: co/cross-pol, axial ratio, XPD, conformal
- Data import: Touchstone S-parameter files and tabulated element patterns
- Interactive 3D visualization with Plotly
- UV-space pattern representation

Example
-------
>>> import phased_array as pa
>>> import numpy as np
>>>
>>> # Create a 10x10 rectangular array, half-wavelength spacing
>>> geom = pa.create_rectangular_array(10, 10, dx=0.5, dy=0.5)
>>>
>>> # Compute steering weights for 30 deg scan
>>> k = pa.wavelength_to_k(1.0)  # normalized wavelength
>>> weights = pa.steering_vector(k, geom.x, geom.y, theta0_deg=30, phi0_deg=0)
>>>
>>> # Apply Taylor taper for sidelobe control
>>> taper = pa.taylor_taper_2d(10, 10, sidelobe_dB=-30)
>>> weights = weights * taper
>>>
>>> # Compute and plot pattern
>>> theta, phi, pattern_dB = pa.compute_full_pattern(geom.x, geom.y, weights, k)
"""

__version__ = "1.8.0"

# Pattern summary
from .analysis import pattern_summary
# Beamforming functions
from .beamforming import (  # Amplitude tapers; Null steering; Multiple beams; Beam spoiling; Adaptive
    adaptive_weights_gsc, adaptive_weights_smi, apply_taper_to_geometry,
    bayliss_taper_1d, bayliss_taper_2d, chebyshev_taper_1d, chebyshev_taper_2d,
    compute_beam_isolation, compute_null_depth, compute_sinr_improvement,
    compute_spoil_factor, compute_taper_directivity_loss,
    compute_taper_efficiency, cosine_on_pedestal_taper_1d,
    cosine_on_pedestal_taper_2d, cosine_taper_1d, cosine_taper_2d,
    gaussian_taper_1d, gaussian_taper_2d, hamming_taper_1d, hamming_taper_2d,
    hanning_taper_1d, hanning_taper_2d, monopulse_weights,
    multi_beam_weights_orthogonal, multi_beam_weights_superposition,
    null_steering_lcmv, null_steering_projection, plot_adapted_pattern,
    quadratic_phase_spoil, spoiled_beam_gain, spoiled_beamwidth,
    taylor_taper_1d, taylor_taper_2d, taylor_taper_circular)
# Coordinate transformation functions
from .coordinates import (antenna_to_cone, antenna_to_radar, cone_to_antenna,
                          radar_to_antenna, rotate_pattern,
                          rotation_matrix_pitch, rotation_matrix_roll,
                          rotation_matrix_yaw)
# Core computation functions
from .core import (array_factor_fft, array_factor_uv, array_factor_vectorized,
                   array_manifold, compute_directivity,
                   compute_first_null_beamwidth, compute_full_pattern,
                   compute_half_power_beamwidth, compute_pattern_cuts,
                   compute_peak_sidelobe_level, element_pattern,
                   element_pattern_cosine_tapered, steering_vector,
                   total_pattern)
# Direction-of-arrival estimation
from .doa import (bartlett_spectrum, capon_spectrum, crb_ula_single_source,
                  esprit, estimate_num_sources, find_spectrum_peaks,
                  generate_snapshots, music_spectrum, root_music,
                  sample_covariance)
# Export functions
from .export import (export_array_config_json, export_coupling_matrix_csv,
                     export_geometry_csv, export_pattern_2d_csv,
                     export_pattern_csv, export_pattern_npz,
                     export_summary_report, export_uv_pattern_csv,
                     export_weights_csv, load_pattern_npz)
# Geometry classes and functions
from .geometry import (ArrayGeometry, SubarrayArchitecture,
                       array_factor_conformal, compute_overlapped_pattern,
                       compute_subarray_weights, create_circular_array,
                       create_concentric_rings_array, create_cylindrical_array,
                       create_elliptical_array, create_overlapped_subarrays,
                       create_rectangular_array, create_rectangular_subarrays,
                       create_spherical_array, create_triangular_array,
                       overlapped_subarray_weights, thin_array_density_tapered,
                       thin_array_genetic_algorithm, thin_array_random)
# Impairment models
from .impairments import (  # Mutual coupling; Phase quantization; Element failures; Scan blindness; Active impedance
    active_element_pattern, active_impedance, active_reflection_coefficient,
    active_scan_impedance_matrix, analyze_graceful_degradation,
    analyze_quantization_effect, apply_mutual_coupling, apply_scan_blindness,
    compute_scan_loss, dipole_impedance_matrix, dipole_mutual_impedance,
    mismatch_loss, mutual_coupling_matrix_measured,
    mutual_coupling_matrix_theoretical, quantization_lobes,
    quantization_rms_error, quantization_sidelobe_increase,
    quantization_sidelobe_level, quantize_phase, random_error_sidelobe_level,
    scan_blindness_model, simulate_element_failures, surface_wave_scan_angle,
    vswr_vs_scan)
# Data import (Touchstone, tabulated element patterns)
from .io import load_element_pattern_csv, read_touchstone, write_touchstone
# Polarization functions
from .polarization import (axial_ratio, co_pol_pattern,
                           cross_pol_discrimination, cross_pol_pattern,
                           jones_vector, ludwig3_decomposition,
                           polarization_loss_factor, stokes_parameters,
                           tilt_angle)
# Array factor synthesis
from .synthesis import (binomial_taper_1d, least_squares_weights,
                        woodward_lawson_weights)
# Utility functions
from .utils import (azel_to_thetaphi, create_theta_phi_grid, create_uv_grid,
                    db_to_linear, deg2rad, frequency_to_k,
                    frequency_to_wavelength, is_visible_region, linear_to_db,
                    normalize_pattern, rad2deg, theta_phi_to_uv,
                    thetaphi_to_azel, uv_to_theta_phi, wavelength_to_k)
# Vector (polarized) pattern functions
from .vector_patterns import (GriddedElementPattern, VectorPattern,
                              compute_co_cross_pattern_cuts,
                              compute_full_vector_pattern,
                              cos_q_polarized_element, crossed_dipole_element,
                              dipole_element, dual_pol_weights,
                              element_rotation_matrices,
                              global_to_local_angles, ideal_patch_element,
                              patch_design, rectangular_patch_element,
                              vector_array_factor_conformal,
                              vector_total_pattern)
# Visualization functions
from .visualization import (  # 2D matplotlib plots; UV-space; 3D Plotly plots; Wideband
    compute_pattern_uv_space, create_pattern_animation_plotly,
    plot_array_geometry, plot_array_geometry_3d_plotly, plot_beam_squint,
    plot_comparison_patterns, plot_pattern_2d,
    plot_pattern_3d_cartesian_plotly, plot_pattern_3d_plotly,
    plot_pattern_contour, plot_pattern_polar, plot_pattern_uv_plotly,
    plot_pattern_uv_space, plot_pattern_vs_frequency,
    plot_pattern_vs_frequency_plotly, plot_subarray_delays)
# Wideband / TTD functions
from .wideband import (analyze_instantaneous_bandwidth, compare_steering_modes,
                       compute_beam_squint, compute_pattern_vs_frequency,
                       compute_subarray_delays_ttd,
                       compute_subarray_weights_hybrid, steering_delays_ttd,
                       steering_vector_hybrid, steering_vector_ttd)

__all__ = [
    # Version
    "__version__",
    # Core
    "steering_vector",
    "array_manifold",
    "array_factor_vectorized",
    "array_factor_uv",
    "array_factor_fft",
    "element_pattern",
    "element_pattern_cosine_tapered",
    "total_pattern",
    "compute_pattern_cuts",
    "compute_full_pattern",
    "compute_directivity",
    "compute_half_power_beamwidth",
    "compute_peak_sidelobe_level",
    "compute_first_null_beamwidth",
    "pattern_summary",
    # Utils
    "deg2rad",
    "rad2deg",
    "azel_to_thetaphi",
    "thetaphi_to_azel",
    "theta_phi_to_uv",
    "uv_to_theta_phi",
    "is_visible_region",
    "wavelength_to_k",
    "frequency_to_wavelength",
    "frequency_to_k",
    "db_to_linear",
    "linear_to_db",
    "normalize_pattern",
    "create_theta_phi_grid",
    "create_uv_grid",
    # Geometry
    "ArrayGeometry",
    "SubarrayArchitecture",
    "create_rectangular_array",
    "create_triangular_array",
    "create_elliptical_array",
    "create_circular_array",
    "create_concentric_rings_array",
    "create_cylindrical_array",
    "create_spherical_array",
    "thin_array_random",
    "thin_array_density_tapered",
    "thin_array_genetic_algorithm",
    "create_rectangular_subarrays",
    "compute_subarray_weights",
    "array_factor_conformal",
    # Geometry - Overlapped subarrays
    "create_overlapped_subarrays",
    "overlapped_subarray_weights",
    "compute_overlapped_pattern",
    # Beamforming - Amplitude tapers
    "taylor_taper_1d",
    "taylor_taper_2d",
    "taylor_taper_circular",
    "bayliss_taper_1d",
    "bayliss_taper_2d",
    "chebyshev_taper_1d",
    "chebyshev_taper_2d",
    "hamming_taper_1d",
    "hamming_taper_2d",
    "hanning_taper_1d",
    "hanning_taper_2d",
    "cosine_taper_1d",
    "cosine_taper_2d",
    "cosine_on_pedestal_taper_1d",
    "cosine_on_pedestal_taper_2d",
    "gaussian_taper_1d",
    "gaussian_taper_2d",
    "compute_taper_efficiency",
    "compute_taper_directivity_loss",
    "apply_taper_to_geometry",
    # Beamforming - Null steering
    "null_steering_projection",
    "null_steering_lcmv",
    "compute_null_depth",
    # Beamforming - Multi-beam
    "multi_beam_weights_superposition",
    "multi_beam_weights_orthogonal",
    "compute_beam_isolation",
    "monopulse_weights",
    # Beamforming - Beam spoiling
    "quadratic_phase_spoil",
    "compute_spoil_factor",
    "spoiled_beam_gain",
    "spoiled_beamwidth",
    # Beamforming - Adaptive (SMI/GSC)
    "adaptive_weights_smi",
    "adaptive_weights_gsc",
    "compute_sinr_improvement",
    "plot_adapted_pattern",
    # Direction-of-arrival estimation
    "generate_snapshots",
    "sample_covariance",
    "bartlett_spectrum",
    "capon_spectrum",
    "music_spectrum",
    "root_music",
    "esprit",
    "estimate_num_sources",
    "find_spectrum_peaks",
    "crb_ula_single_source",
    # Synthesis
    "binomial_taper_1d",
    "woodward_lawson_weights",
    "least_squares_weights",
    # Impairments
    "mutual_coupling_matrix_theoretical",
    "mutual_coupling_matrix_measured",
    "dipole_mutual_impedance",
    "dipole_impedance_matrix",
    "apply_mutual_coupling",
    "active_element_pattern",
    "quantize_phase",
    "quantization_rms_error",
    "quantization_sidelobe_increase",
    "quantization_sidelobe_level",
    "quantization_lobes",
    "random_error_sidelobe_level",
    "analyze_quantization_effect",
    "simulate_element_failures",
    "analyze_graceful_degradation",
    "surface_wave_scan_angle",
    "scan_blindness_model",
    "apply_scan_blindness",
    "compute_scan_loss",
    # Impairments - Active impedance/VSWR
    "active_reflection_coefficient",
    "active_impedance",
    "vswr_vs_scan",
    "mismatch_loss",
    "active_scan_impedance_matrix",
    # Visualization
    "plot_pattern_2d",
    "plot_pattern_polar",
    "plot_pattern_contour",
    "plot_array_geometry",
    "compute_pattern_uv_space",
    "plot_pattern_uv_space",
    "plot_pattern_3d_plotly",
    "plot_pattern_3d_cartesian_plotly",
    "plot_array_geometry_3d_plotly",
    "plot_pattern_uv_plotly",
    "plot_comparison_patterns",
    "create_pattern_animation_plotly",
    # Export
    "export_pattern_csv",
    "export_pattern_2d_csv",
    "export_uv_pattern_csv",
    "export_weights_csv",
    "export_geometry_csv",
    "export_array_config_json",
    "export_pattern_npz",
    "load_pattern_npz",
    "export_coupling_matrix_csv",
    "export_summary_report",
    # Data import
    "read_touchstone",
    "write_touchstone",
    "load_element_pattern_csv",
    # Wideband / TTD
    "steering_vector_ttd",
    "steering_delays_ttd",
    "steering_vector_hybrid",
    "compute_subarray_delays_ttd",
    "compute_beam_squint",
    "analyze_instantaneous_bandwidth",
    "compute_pattern_vs_frequency",
    "compute_subarray_weights_hybrid",
    "compare_steering_modes",
    # Wideband visualization
    "plot_beam_squint",
    "plot_pattern_vs_frequency",
    "plot_pattern_vs_frequency_plotly",
    "plot_subarray_delays",
    # Polarization
    "jones_vector",
    "stokes_parameters",
    "axial_ratio",
    "tilt_angle",
    "cross_pol_discrimination",
    "polarization_loss_factor",
    "co_pol_pattern",
    "cross_pol_pattern",
    "ludwig3_decomposition",
    # Coordinates
    "antenna_to_radar",
    "radar_to_antenna",
    "antenna_to_cone",
    "cone_to_antenna",
    "rotation_matrix_roll",
    "rotation_matrix_pitch",
    "rotation_matrix_yaw",
    "rotate_pattern",
    # Vector (polarized) patterns
    "VectorPattern",
    "GriddedElementPattern",
    "dipole_element",
    "ideal_patch_element",
    "patch_design",
    "rectangular_patch_element",
    "cos_q_polarized_element",
    "crossed_dipole_element",
    "vector_total_pattern",
    "compute_full_vector_pattern",
    "compute_co_cross_pattern_cuts",
    "dual_pol_weights",
    "element_rotation_matrices",
    "global_to_local_angles",
    "vector_array_factor_conformal",
]
