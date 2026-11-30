"""
Unit tests for phased_array.beamforming module.
"""

import numpy as np
import pytest
import phased_array as pa


class TestAmplitudeTapers:
    """Tests for amplitude taper functions."""

    def test_taylor_taper_shape(self):
        """Taylor taper should have correct shape."""
        taper = pa.taylor_taper_1d(16, sidelobe_dB=-30)
        assert len(taper) == 16

    def test_taylor_taper_2d_shape(self):
        """2D Taylor taper should have correct shape."""
        taper = pa.taylor_taper_2d(8, 6, sidelobe_dB=-30)
        assert len(taper) == 48

    def test_taylor_taper_symmetry(self):
        """Taylor taper should be symmetric."""
        taper = pa.taylor_taper_1d(16, sidelobe_dB=-30)
        assert np.allclose(taper, taper[::-1])

    def test_taylor_taper_peak_at_center(self):
        """Taylor taper should peak at center."""
        taper = pa.taylor_taper_1d(17, sidelobe_dB=-30)
        center_idx = len(taper) // 2
        assert np.argmax(taper) == center_idx

    def test_chebyshev_taper_shape(self):
        """Chebyshev taper should have correct shape."""
        taper = pa.chebyshev_taper_1d(16, sidelobe_dB=-30)
        assert len(taper) == 16

    def test_chebyshev_taper_symmetry(self):
        """Chebyshev taper should be symmetric."""
        taper = pa.chebyshev_taper_1d(16, sidelobe_dB=-30)
        assert np.allclose(taper, taper[::-1])

    def test_hamming_taper_shape(self):
        """Hamming taper should have correct shape."""
        taper = pa.hamming_taper_2d(8, 8)
        assert len(taper) == 64

    def test_uniform_taper_efficiency(self):
        """Uniform taper should have 100% efficiency."""
        taper = np.ones(16)
        efficiency = pa.compute_taper_efficiency(taper)
        assert np.isclose(efficiency, 1.0)

    def test_tapered_efficiency_less_than_unity(self):
        """Tapered windows should have efficiency < 100%."""
        taper = pa.taylor_taper_1d(16, sidelobe_dB=-30)
        efficiency = pa.compute_taper_efficiency(taper)
        assert 0 < efficiency < 1.0

    def test_taper_efficiency_range(self):
        """Taper efficiency should be in valid range."""
        for taper_func in [pa.hamming_taper_1d, pa.hanning_taper_1d, pa.cosine_taper_1d]:
            taper = taper_func(16)
            efficiency = pa.compute_taper_efficiency(taper)
            assert 0.3 < efficiency < 1.0  # Typical range

    def test_directivity_loss_negative_or_zero(self):
        """Directivity loss should be <= 0 dB."""
        taper = pa.taylor_taper_1d(16, sidelobe_dB=-30)
        loss = pa.compute_taper_directivity_loss(taper)
        assert loss <= 0

    def test_gaussian_taper(self):
        """Gaussian taper should peak at center and decay."""
        taper = pa.gaussian_taper_1d(17, sigma=0.4)
        center_idx = len(taper) // 2

        assert np.argmax(taper) == center_idx
        assert taper[0] < taper[center_idx]
        assert taper[-1] < taper[center_idx]


class TestNullSteering:
    """Tests for null steering functions."""

    def test_null_depth(self):
        """Null steering should create deep null at specified direction."""
        geom = pa.create_rectangular_array(12, 12, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)

        null_dir = [(25, 0)]  # theta=25 deg, phi=0

        weights = pa.null_steering_projection(
            geom, k,
            theta_main_deg=0, phi_main_deg=0,
            null_directions=null_dir
        )

        depth = pa.compute_null_depth(weights, geom, k, 25, 0, 0, 0)

        # Null should be at least 20 dB below main beam
        assert depth < -20

    def test_null_steering_maintains_main_beam(self):
        """Null steering should maintain main beam direction."""
        geom = pa.create_rectangular_array(16, 16, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)

        weights = pa.null_steering_projection(
            geom, k,
            theta_main_deg=0, phi_main_deg=0,
            null_directions=[(30, 0)]
        )

        # Check main beam is still near broadside
        theta = np.linspace(0, np.pi/2, 91)
        phi = np.zeros_like(theta)

        AF = pa.array_factor_vectorized(
            theta.reshape(-1, 1), phi.reshape(-1, 1),
            geom.x, geom.y, weights, k
        ).ravel()

        peak_idx = np.argmax(np.abs(AF))
        peak_theta = np.rad2deg(theta[peak_idx])

        # Peak should be within 5 degrees of broadside
        assert peak_theta < 5

    def test_lcmv_unity_constraint(self):
        """LCMV with unity gain constraint should achieve unity gain."""
        geom = pa.create_rectangular_array(8, 8, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)

        # Unity gain at broadside
        constraints = [(0, 0, 1.0 + 0j)]

        weights = pa.null_steering_lcmv(geom, k, constraints)

        # Compute response at constraint direction
        theta = np.array([[0.0]])
        phi = np.array([[0.0]])
        AF = pa.array_factor_vectorized(theta, phi, geom.x, geom.y, weights, k)

        # Should have approximately unity response
        assert np.isclose(np.abs(AF.item()), 1.0, atol=0.1)


class TestMultiBeam:
    """Tests for multiple beam functions."""

    def test_multi_beam_superposition(self):
        """Superposition multi-beam should create multiple peaks."""
        geom = pa.create_rectangular_array(16, 16, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)

        beam_dirs = [(0, 0), (30, 0)]

        weights = pa.multi_beam_weights_superposition(geom, k, beam_dirs)

        # Compute pattern
        theta = np.linspace(0, np.pi/2, 91)
        phi = np.zeros_like(theta)

        AF = pa.array_factor_vectorized(
            theta.reshape(-1, 1), phi.reshape(-1, 1),
            geom.x, geom.y, weights, k
        ).ravel()

        pattern_dB = pa.linear_to_db(np.abs(AF)**2)
        pattern_dB -= np.max(pattern_dB)

        # Should have two peaks above -6 dB
        peaks_above_6dB = np.sum(pattern_dB > -6)
        assert peaks_above_6dB > 2

    def test_multi_beam_orthogonal_returns_list(self):
        """Orthogonal multi-beam should return list of weight vectors."""
        geom = pa.create_rectangular_array(8, 8, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)

        beam_dirs = [(0, 0), (20, 0), (20, 90)]

        weight_list = pa.multi_beam_weights_orthogonal(geom, k, beam_dirs)

        assert len(weight_list) == 3
        for weights in weight_list:
            assert len(weights) == geom.n_elements

    def test_monopulse_sum_pattern(self):
        """Monopulse sum pattern should be normal steering."""
        geom = pa.create_rectangular_array(8, 8, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)

        weights_sum = pa.monopulse_weights(geom, k, 0, 0, mode='sum')
        weights_steer = pa.steering_vector(k, geom.x, geom.y, 0, 0)

        assert np.allclose(weights_sum, weights_steer)

    def test_monopulse_delta_has_null_on_axis(self):
        """Monopulse delta pattern should have null on axis."""
        geom = pa.create_rectangular_array(16, 16, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)

        weights_delta = pa.monopulse_weights(geom, k, 0, 0, mode='delta_az')

        # Response on axis
        theta = np.array([[0.0]])
        phi = np.array([[0.0]])
        AF = pa.array_factor_vectorized(theta, phi, geom.x, geom.y, weights_delta, k)

        # Should be near zero on axis
        assert np.abs(AF.item()) < 0.1 * geom.n_elements


class TestBeamSpoiling:
    """Tests for beam spoiling functions."""

    def test_quadratic_phase_spoil_shape(self):
        """Spoiled weights should have correct shape."""
        geom = pa.create_rectangular_array(16, 16, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)

        weights = pa.quadratic_phase_spoil(
            geom, k, theta0_deg=0, phi0_deg=0, spoil_factor=2.0
        )

        assert weights.shape == (geom.n_elements,)

    def test_spoil_broadens_beam(self):
        """Spoiling should broaden the beam."""
        geom = pa.create_rectangular_array(16, 16, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)

        weights_normal = pa.steering_vector(k, geom.x, geom.y, 0, 0)
        weights_spoiled = pa.quadratic_phase_spoil(
            geom, k, theta0_deg=0, phi0_deg=0, spoil_factor=2.0
        )

        # Compute patterns
        theta = np.linspace(0, np.pi/4, 91)
        phi = np.zeros_like(theta)

        AF_normal = pa.array_factor_vectorized(
            theta.reshape(-1, 1), phi.reshape(-1, 1),
            geom.x, geom.y, weights_normal, k
        ).ravel()

        AF_spoiled = pa.array_factor_vectorized(
            theta.reshape(-1, 1), phi.reshape(-1, 1),
            geom.x, geom.y, weights_spoiled, k
        ).ravel()

        # Find 3-dB beamwidth
        pattern_normal = 20 * np.log10(np.abs(AF_normal) / np.max(np.abs(AF_normal)))
        pattern_spoiled = 20 * np.log10(np.abs(AF_spoiled) / np.max(np.abs(AF_spoiled)))

        bw_normal = np.sum(pattern_normal > -3)
        bw_spoiled = np.sum(pattern_spoiled > -3)

        assert bw_spoiled > bw_normal

    def test_compute_spoil_factor(self):
        """Spoil factor should be positive for beam broadening."""
        geom = pa.create_rectangular_array(16, 16, 0.5, 0.5)
        sf = pa.compute_spoil_factor(geom, desired_beamwidth_deg=12.0,
                                     unspoiled_beamwidth_deg=6.0)
        assert sf > 0

    def test_compute_spoil_factor_no_broadening(self):
        """Spoil factor should be zero if no broadening needed."""
        geom = pa.create_rectangular_array(16, 16, 0.5, 0.5)
        sf = pa.compute_spoil_factor(geom, desired_beamwidth_deg=6.0,
                                     unspoiled_beamwidth_deg=6.0)
        assert sf == 0.0

    def test_spoiled_beamwidth_formula(self):
        """Spoiled beamwidth should follow the formula."""
        bw = pa.spoiled_beamwidth(6.0, spoil_factor=2.0)
        expected = 6.0 * np.sqrt(1 + 2.0**2)
        assert np.isclose(bw, expected)

    def test_spoiled_beam_gain_reduced(self):
        """Spoiling should reduce gain."""
        gain_unspoiled = 10 * np.log10(256) + 5  # 256 elements, 5 dBi each
        gain_spoiled = pa.spoiled_beam_gain(256, 5.0, spoil_factor=2.0)
        assert gain_spoiled < gain_unspoiled

    def test_axis_options(self):
        """All axis options should work."""
        geom = pa.create_rectangular_array(8, 8, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)

        for axis in ['both', 'x', 'y']:
            weights = pa.quadratic_phase_spoil(
                geom, k, theta0_deg=0, phi0_deg=0,
                spoil_factor=1.0, axis=axis
            )
            assert weights.shape == (geom.n_elements,)


class TestAdaptiveBeamforming:
    """Tests for adaptive beamforming functions."""

    def test_smi_output_shape(self):
        """SMI should return correct shape."""
        geom = pa.create_rectangular_array(8, 8, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)

        n_snapshots = 50
        interference = np.random.randn(n_snapshots, geom.n_elements) + \
                       1j * np.random.randn(n_snapshots, geom.n_elements)

        weights = pa.adaptive_weights_smi(
            geom, k, theta_desired_deg=0, phi_desired_deg=0,
            interference_data=interference, diagonal_loading=0.01
        )

        assert weights.shape == (geom.n_elements,)

    def test_smi_maintains_look_direction(self):
        """SMI should maintain response in look direction."""
        geom = pa.create_rectangular_array(8, 8, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)

        # White noise only (no directional interference)
        n_snapshots = 100
        interference = 0.1 * (np.random.randn(n_snapshots, geom.n_elements) +
                              1j * np.random.randn(n_snapshots, geom.n_elements))

        weights = pa.adaptive_weights_smi(
            geom, k, theta_desired_deg=0, phi_desired_deg=0,
            interference_data=interference, diagonal_loading=0.1
        )

        # Check response at look direction
        theta = np.array([[0.0]])
        phi = np.array([[0.0]])
        AF = pa.array_factor_vectorized(theta, phi, geom.x, geom.y, weights, k)

        # Should have significant response (not nulled)
        assert np.abs(AF.item()) > 0.5

    def test_gsc_output_shape(self):
        """GSC should return correct shapes."""
        geom = pa.create_rectangular_array(8, 8, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)

        n_snapshots = 50
        interference = np.random.randn(n_snapshots, geom.n_elements) + \
                       1j * np.random.randn(n_snapshots, geom.n_elements)

        weights, B = pa.adaptive_weights_gsc(
            geom, k, theta_desired_deg=0, phi_desired_deg=0,
            interference_data=interference
        )

        assert weights.shape == (geom.n_elements,)
        assert B.shape[0] == geom.n_elements

    def test_sinr_improvement(self):
        """SINR improvement should be non-negative for null steering."""
        geom = pa.create_rectangular_array(12, 12, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)

        # Quiescent weights
        w_q = pa.steering_vector(k, geom.x, geom.y, 0, 0)

        # Adapted weights with null at interference
        w_adapted = pa.null_steering_projection(
            geom, k, theta_main_deg=0, phi_main_deg=0,
            null_directions=[(25, 0)]
        )

        sinr_b, sinr_a, imp = pa.compute_sinr_improvement(
            w_q, w_adapted, geom, k,
            signal_direction=(0, 0),
            interference_directions=[(25, 0)],
            signal_power=1.0, interference_powers=[10.0], noise_power=0.1
        )

        assert imp > 0  # Should improve SINR


def _physical_snapshots(geom, k, theta_deg, phi_deg, inr_db, n_snap, seed=0):
    """Plane-wave interferer + unit noise, using the physical manifold."""
    rng = np.random.default_rng(seed)
    a = pa.array_manifold(k, geom.x, geom.y, theta_deg, phi_deg, geom.z)
    amp = 10 ** (inr_db / 20)
    s = amp * (rng.standard_normal(n_snap) + 1j * rng.standard_normal(n_snap)) / np.sqrt(2)
    noise = (rng.standard_normal((n_snap, geom.n_elements))
             + 1j * rng.standard_normal((n_snap, geom.n_elements))) / np.sqrt(2)
    return np.outer(s, a) + noise


def _response(geom, k, w, theta_deg, phi_deg):
    """Array response w^T a(theta, phi)."""
    a = pa.array_manifold(k, geom.x, geom.y, theta_deg, phi_deg, geom.z)
    return w @ a


class TestSnapshotConvention:

    def test_array_manifold_is_conjugate_steering_vector(self):
        geom = pa.create_cylindrical_array(8, 4, 2.0, 0.5)
        k = pa.wavelength_to_k(1.0)
        a = pa.array_manifold(k, geom.x, geom.y, 25, 40, geom.z)
        s = pa.steering_vector(k, geom.x, geom.y, 25, 40, geom.z)
        np.testing.assert_allclose(a, np.conj(s))

    def test_manifold_matches_array_factor(self):
        geom = pa.create_rectangular_array(6, 5, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)
        rng = np.random.default_rng(1)
        w = rng.standard_normal(geom.n_elements) + 1j * rng.standard_normal(geom.n_elements)
        a = pa.array_manifold(k, geom.x, geom.y, 33, 70)
        af = pa.array_factor_vectorized(np.array([np.deg2rad(33)]), np.array([np.deg2rad(70)]),
                                        geom.x, geom.y, w, k)
        assert w @ a == pytest.approx(af[0])


class TestAdaptiveNullDirection:
    """SMI and GSC must null the interferer, not its mirror image."""

    @pytest.fixture
    def scenario(self):
        geom = pa.create_rectangular_array(8, 1, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)
        X = _physical_snapshots(geom, k, 35, 0, inr_db=20, n_snap=400)
        return geom, k, X

    def test_smi_nulls_interferer(self, scenario):
        geom, k, X = scenario
        w = pa.adaptive_weights_smi(geom, k, 0, 0, X, diagonal_loading=0.01)
        assert abs(_response(geom, k, w, 0, 0)) == pytest.approx(1.0)
        assert 20 * np.log10(abs(_response(geom, k, w, 35, 0))) < -40

    def test_gsc_nulls_interferer(self, scenario):
        geom, k, X = scenario
        w, B = pa.adaptive_weights_gsc(geom, k, 0, 0, X)
        assert np.all(np.isfinite(w))
        assert abs(_response(geom, k, w, 0, 0)) == pytest.approx(1.0)
        # Single-pass NLMS null depth is noise-limited (SMI gets ~-54 dB);
        # the point is that the null is at +35 deg, not the mirror -35 deg.
        null_db = 20 * np.log10(abs(_response(geom, k, w, 35, 0)))
        mirror_db = 20 * np.log10(abs(_response(geom, k, w, 35, 180)))
        assert null_db < -30
        assert mirror_db - null_db > 15
        # Blocking matrix rejects the look direction: B^T a0 = 0
        a0 = pa.array_manifold(k, geom.x, geom.y, 0, 0)
        np.testing.assert_allclose(B.T @ a0, 0, atol=1e-10)

    def test_gsc_stable_for_strong_interference(self):
        geom = pa.create_rectangular_array(8, 8, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)
        X = _physical_snapshots(geom, k, 35, 20, inr_db=40, n_snap=200, seed=4)
        w, _ = pa.adaptive_weights_gsc(geom, k, 0, 0, X, mu=0.01)
        assert np.all(np.isfinite(w))
        w, _ = pa.adaptive_weights_gsc(geom, k, 0, 0, X)
        assert 20 * np.log10(abs(_response(geom, k, w, 35, 20))) < -40


class TestMonopulseNull:

    @pytest.mark.parametrize("mode", ["delta_az", "delta_el"])
    @pytest.mark.parametrize("n", [5, 6])
    def test_boresight_null_odd_and_even(self, mode, n):
        geom = pa.create_rectangular_array(n, n, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)
        w_sum = pa.monopulse_weights(geom, k, 0, 0, 'sum')
        w_d = pa.monopulse_weights(geom, k, 0, 0, mode)
        ratio = abs(_response(geom, k, w_d, 0, 0)) / abs(_response(geom, k, w_sum, 0, 0))
        assert ratio < 1e-10

    def test_uncentred_array_is_split_about_centroid(self):
        geom = pa.create_rectangular_array(6, 6, 0.5, 0.5, center=False)
        k = pa.wavelength_to_k(1.0)
        w_d = pa.monopulse_weights(geom, k, 20, 0, 'delta_az')
        w_sum = pa.monopulse_weights(geom, k, 20, 0, 'sum')
        assert abs(_response(geom, k, w_d, 20, 0)) < 1e-9 * abs(_response(geom, k, w_sum, 20, 0))
        assert not np.allclose(w_d, w_sum)


class TestTaperInputs:

    def test_taylor_accepts_either_sign(self):
        np.testing.assert_allclose(pa.taylor_taper_1d(16, 30), pa.taylor_taper_1d(16, -30))
        assert np.all(np.isfinite(pa.taylor_taper_1d(16, 30)))

    def test_chebyshev_no_spectral_analysis_warning(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pa.chebyshev_taper_1d(16, -20)
            pa.chebyshev_taper_2d(8, 8, -25)


class TestSinrUsesZ:

    def test_matched_weights_give_array_gain_for_3d_array(self):
        geom = pa.create_cylindrical_array(8, 3, 1.5, 0.5)
        k = pa.wavelength_to_k(1.0)
        w = pa.steering_vector(k, geom.x, geom.y, 40, 30, geom.z)
        sinr, _, _ = pa.compute_sinr_improvement(
            w, w, geom, k, signal_direction=(40, 30),
            interference_directions=[], signal_power=1.0,
            interference_powers=[], noise_power=1.0)
        assert sinr == pytest.approx(10 * np.log10(geom.n_elements), abs=1e-6)


class TestMonopulseNoDifferencePlane:

    def test_linear_array_has_no_elevation_difference(self):
        geom = pa.create_rectangular_array(8, 1, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)
        with pytest.raises(ValueError, match="delta_el"):
            pa.monopulse_weights(geom, k, 0, 0, 'delta_el')
        w = pa.monopulse_weights(geom, k, 0, 0, 'delta_az')
        assert np.max(np.abs(w)) == pytest.approx(1.0)


def _difference_psl_and_peak(n, w):
    """Peak sidelobe (dB) beyond the right difference lobe, and the lobe's u."""
    geom = pa.create_rectangular_array(n, 1, 0.5, 0.5)
    k = pa.wavelength_to_k(1.0)
    angles, cut, _ = pa.compute_pattern_cuts(geom.x, geom.y, w, k, n_points=40001)
    right = angles >= 0
    a, c = angles[right], cut[right]
    i = int(np.argmax(c))
    j = i
    while j < c.size - 1 and c[j + 1] <= c[j]:
        j += 1
    return c[j + 1:].max() - c.max(), np.sin(np.deg2rad(a[i]))


class TestBaylissTaper:

    @pytest.mark.parametrize("n", [16, 33, 64])
    def test_antisymmetric_with_exact_boresight_null(self, n):
        w = pa.bayliss_taper_1d(n, -30)
        np.testing.assert_allclose(w[::-1], -w, atol=1e-14)
        assert np.max(np.abs(w)) == pytest.approx(1.0)
        geom = pa.create_rectangular_array(n, 1, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)
        af = pa.array_factor_vectorized(np.array([0.0]), np.array([0.0]), geom.x, geom.y, w, k)
        assert abs(af[0]) < 1e-12 * np.sum(np.abs(w))

    @pytest.mark.parametrize("n, sll, nbar", [
        (32, -20, 5), (32, -25, 5), (32, -30, 5),
        (64, -20, 5), (64, -30, 5), (64, -35, 6),
        (128, -25, 5), (128, -30, 5), (128, -35, 6),
    ])
    def test_sidelobes_at_design_level(self, n, sll, nbar):
        psl, _ = _difference_psl_and_peak(n, pa.bayliss_taper_1d(n, sll, nbar))
        assert abs(psl - sll) < 0.5

    def test_small_nbar_falls_short(self):
        psl, _ = _difference_psl_and_peak(64, pa.bayliss_taper_1d(64, -35, nbar=4))
        assert psl > -34.0  # documented: deep designs need nbar >= 6

    @pytest.mark.parametrize("sll", [-20, -30])
    def test_peak_position_near_haupt_3_35(self, sll):
        from phased_array.beamforming import _bayliss_parameters
        n = 128
        _, u_peak = _difference_psl_and_peak(n, pa.bayliss_taper_1d(n, sll))
        z_pred = _bayliss_parameters(sll)[2]
        # sampled designs sit 2-6% beyond the polynomial fit (largest at -20 dB)
        assert u_peak * n * 0.5 == pytest.approx(z_pred, rel=0.07)

    def test_2d_difference_has_null_plane(self):
        geom = pa.create_rectangular_array(16, 12, 0.5, 0.5)
        k = pa.wavelength_to_k(1.0)
        w = pa.bayliss_taper_2d(16, 12, -30, axis='x', sum_sidelobe_dB=-25)
        theta = np.deg2rad(np.linspace(0, 80, 41))
        af_null = pa.array_factor_vectorized(theta, np.full(41, np.pi / 2), geom.x, geom.y, w, k)
        af_diff = pa.array_factor_vectorized(theta, np.zeros(41), geom.x, geom.y, w, k)
        assert np.max(np.abs(af_null)) < 1e-10 * np.max(np.abs(af_diff))
        w_el = pa.bayliss_taper_2d(16, 12, -30, axis='y')
        assert w_el.shape == (192,)
        np.testing.assert_allclose(w_el.reshape(16, 12)[:, ::-1], -w_el.reshape(16, 12), atol=1e-14)

    def test_invalid_inputs(self):
        with pytest.raises(ValueError, match="nbar"):
            pa.bayliss_taper_1d(16, -30, nbar=1)
        with pytest.raises(ValueError, match="axis"):
            pa.bayliss_taper_2d(4, 4, axis='z')


class TestBaylissInputs:

    def test_single_element_axis_raises(self):
        with pytest.raises(ValueError, match="at least 2 elements"):
            pa.bayliss_taper_1d(1)
        with pytest.raises(ValueError, match="at least 2 elements"):
            pa.bayliss_taper_2d(16, 1, axis='y')

    def test_non_integer_nbar_raises(self):
        with pytest.raises(ValueError, match="integer"):
            pa.bayliss_taper_1d(32, -30, nbar=5.5)

    @pytest.mark.parametrize("sll", [-5, -50])
    def test_outside_fit_range_warns(self, sll):
        with pytest.warns(UserWarning, match="15-40 dB"):
            pa.bayliss_taper_1d(64, sll, nbar=8)

    def test_sum_axis_matches_taylor_default(self):
        w = pa.bayliss_taper_2d(8, 6, -30, axis='x', sum_sidelobe_dB=-25).reshape(8, 6)
        ty = pa.taylor_taper_1d(6, -25)
        np.testing.assert_allclose(w / w[:, :1], np.tile(ty / ty[0], (8, 1)), atol=1e-12)


def _taylor_circular_pattern(u, sidelobe_dB, nbar):
    """Taylor's circular-aperture space factor (Taylor 1960), F(0) = 1.

    The uniform-aperture factor 2 J1(pi u) / (pi u) with its first nbar - 1
    zeros moved to z_n = sigma sqrt(A^2 + (n - 1/2)^2).
    """
    from scipy.special import j1, jn_zeros

    A = np.arccosh(10 ** (abs(sidelobe_dB) / 20)) / np.pi
    mu = jn_zeros(1, nbar) / np.pi
    sigma = mu[-1] / np.hypot(A, nbar - 0.5)
    z = sigma * np.hypot(A, np.arange(1, nbar) - 0.5)
    x = np.pi * u
    space = 2 * j1(x) / x
    return space * np.prod(1 - (u[:, None] / z) ** 2, 1) / np.prod(1 - (u[:, None] / mu[:-1]) ** 2, 1)


class TestCircularTaylor:

    @pytest.mark.parametrize("sll, nbar", [(-25, 3), (-30, 4), (-40, 6)])
    def test_hankel_transform_matches_taylor_pattern(self, sll, nbar):
        from scipy.special import j0

        nodes, wts = np.polynomial.legendre.leggauss(200)
        rho, wts = (nodes + 1) / 2, wts / 2
        g = pa.taylor_taper_circular(rho, sll, nbar)
        u = np.linspace(0.01, 10, 400)
        pattern = (wts * rho * g * j0(np.pi * u[:, None] * rho)).sum(1)
        pattern /= (wts * rho * g).sum()
        np.testing.assert_allclose(pattern, _taylor_circular_pattern(u, sll, nbar), atol=1e-10)

    def test_unit_at_center_and_either_sign(self):
        rho = np.linspace(0, 1, 11)
        g = pa.taylor_taper_circular(rho, -30)
        assert g[0] == pytest.approx(1.0)
        np.testing.assert_allclose(pa.taylor_taper_circular(rho, 30), g)

    @pytest.mark.parametrize("bad", [-0.1, 1.01])
    def test_radius_outside_aperture_raises(self, bad):
        with pytest.raises(ValueError, match="between 0 and 1"):
            pa.taylor_taper_circular(np.array([0.0, bad]))

    @pytest.mark.parametrize("nbar", [0, 2.5])
    def test_invalid_nbar_raises(self, nbar):
        with pytest.raises(ValueError, match="integer"):
            pa.taylor_taper_circular(np.array([0.0, 1.0]), -30, nbar)

    @pytest.mark.parametrize("sll", [-15, -10, 0])
    def test_sidelobe_above_uniform_aperture_level_raises(self, sll):
        # -10 dB used to return negative weights and an edge 20x the center
        with pytest.raises(ValueError, match="17.57"):
            pa.taylor_taper_circular(np.array([0.0, 1.0]), sll)

    def test_sidelobe_just_below_uniform_aperture_level_is_accepted(self):
        g = pa.taylor_taper_circular(np.linspace(0, 1, 101), -17.6, nbar=2)
        assert np.all(np.diff(g) <= 0)


def _isotropic_summary(geom, w):
    return pa.pattern_summary(geom.x, geom.y, w.astype(complex), 2 * np.pi,
                              theta0_deg=0, phi0_deg=0)


class TestApplyTaperToGeometry:

    @pytest.mark.parametrize("grid, sll, nbar", [
        ("rectangular", -25, 3), ("triangular", -30, 4), ("rectangular", -35, 5)])
    def test_taylor_on_circular_aperture_tracks_design(self, grid, sll, nbar):
        geom = pa.create_elliptical_array(a=8, b=8, dx=0.5, grid_type=grid)
        w = pa.apply_taper_to_geometry(geom, 'taylor', sidelobe_dB=sll, nbar=nbar)
        psl = _isotropic_summary(geom, w)['peak_sidelobe_dB']
        assert psl == pytest.approx(sll, abs=1.5)

    def test_taylor_on_elliptical_aperture_tapers_both_axes(self):
        geom = pa.create_elliptical_array(a=8, b=5, dx=0.5, grid_type='triangular')
        w = pa.apply_taper_to_geometry(geom, 'taylor', sidelobe_dB=-30)
        s = _isotropic_summary(geom, w)
        np.testing.assert_allclose(s['sll_dB'], -30, atol=1.5)
        assert s['peak_sidelobe_dB'] == pytest.approx(-30, abs=1.5)

    def test_taylor_accepts_either_sign(self):
        geom = pa.create_elliptical_array(a=4, b=4, dx=0.5)
        np.testing.assert_allclose(
            pa.apply_taper_to_geometry(geom, 'taylor', sidelobe_dB=30),
            pa.apply_taper_to_geometry(geom, 'taylor', sidelobe_dB=-30))

    @pytest.mark.parametrize("name, expected", [
        ('hamming', lambda n: np.hamming(n)),
        ('hanning', lambda n: np.hanning(n)),
        ('cosine', lambda n: pa.cosine_taper_1d(n)),
        ('gaussian', lambda n: pa.gaussian_taper_1d(n, 0.3)),
    ])
    def test_radial_window_on_a_line_matches_1d_window(self, name, expected):
        line = pa.ArrayGeometry(x=np.linspace(-3, 3, 13), y=np.zeros(13))
        kwargs = {'sigma': 0.3} if name == 'gaussian' else {}
        w = pa.apply_taper_to_geometry(line, name, **kwargs)
        np.testing.assert_allclose(w, expected(13), atol=1e-12)

    @pytest.mark.parametrize("jitter", [1e-6, 1e-3, 1e-2])
    def test_radial_window_on_jittered_line_matches_1d_window(self, jitter):
        # Small y position errors must not be scaled up to the size of the x extent
        y = jitter * np.random.default_rng(0).standard_normal(13)
        line = pa.ArrayGeometry(x=np.linspace(-3, 3, 13), y=y)
        w = pa.apply_taper_to_geometry(line, 'hamming')
        np.testing.assert_allclose(w, np.hamming(13), atol=1e-4)

    @pytest.mark.parametrize("name, kwargs, dims", [
        ('taylor', {'sll': -40}, {}),
        ('taylor', {'sll': -40}, {'Nx': 8, 'Ny': 8}),
        ('hamming', {'sidelobe_dB': -30}, {}),
        ('hamming', {'sidelobe_dB': -30}, {'Nx': 8, 'Ny': 8}),
        ('gaussian', {'sidelobe_dB': -30}, {}),
        ('uniform', {'sigma': 0.3}, {}),
    ])
    def test_unexpected_keyword_raises(self, name, kwargs, dims):
        geom = pa.create_rectangular_array(8, 8, 0.5, 0.5)
        with pytest.raises(TypeError, match="unexpected keyword"):
            pa.apply_taper_to_geometry(geom, name, **kwargs, **dims)

    @pytest.mark.parametrize("dims", [{'Nx': 8}, {'Ny': 8}])
    def test_only_one_grid_dimension_raises(self, dims):
        geom = pa.create_rectangular_array(8, 8, 0.5, 0.5)
        with pytest.raises(ValueError, match="both Nx and Ny"):
            pa.apply_taper_to_geometry(geom, 'taylor', **dims)

    def test_chebyshev_without_grid_dimensions_raises(self):
        geom = pa.create_elliptical_array(a=4, b=3, dx=0.5)
        with pytest.raises(ValueError, match="Nx and Ny"):
            pa.apply_taper_to_geometry(geom, 'chebyshev', sidelobe_dB=-30)

    @pytest.mark.parametrize("dims", [{}, {'Nx': 8, 'Ny': 8}])
    def test_unknown_taper_raises(self, dims):
        geom = pa.create_rectangular_array(8, 8, 0.5, 0.5)
        with pytest.raises(ValueError, match="Unknown taper"):
            pa.apply_taper_to_geometry(geom, 'tayler', **dims)

    @pytest.mark.parametrize("dims", [{}, {'Nx': 8, 'Ny': 8}])
    def test_uniform_returns_ones(self, dims):
        geom = pa.create_rectangular_array(8, 8, 0.5, 0.5)
        np.testing.assert_array_equal(pa.apply_taper_to_geometry(geom, 'uniform', **dims), np.ones(64))

    @pytest.mark.parametrize("name", ['taylor', 'uniform'])
    def test_grid_dimensions_must_match_element_count(self, name):
        geom = pa.create_rectangular_array(8, 8, 0.5, 0.5)
        with pytest.raises(ValueError, match="64 elements"):
            pa.apply_taper_to_geometry(geom, name, Nx=8, Ny=6)

    def test_grid_dimensions_use_separable_taper(self):
        geom = pa.create_rectangular_array(8, 6, 0.5, 0.5)
        np.testing.assert_allclose(
            pa.apply_taper_to_geometry(geom, 'chebyshev', Nx=8, Ny=6, sidelobe_dB=-30),
            pa.chebyshev_taper_2d(8, 6, -30))
