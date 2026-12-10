"""Check temporal integrals across the periodic FFT boundary."""

import numpy as np
import pint
import pytest
from axiprop.containers import ScalarFieldEnvelope

from axiprop_utils import analyze_field
from axiprop_utils.pulse import create_gaussian_pulse, create_gaussian_pulse_3d

ureg = pint.get_application_registry()


@pytest.mark.parametrize('is_3d', [False, True], ids=['axisymmetric', 'cartesian'])
def test_temporal_integrals_preserve_wrapped_pulse(is_3d):
    """Preserve fluence and energy when a pulse is split across the time boundary."""
    kwargs = {
        'wavelength': 800 * ureg.nm,
        'energy': 1 * ureg.mJ,
        'duration_fwhm': 8 * ureg.fs,
        'radius': 10 * ureg.um,
        't_axis': (np.arange(64) - 32) * 2 * ureg.fs,
    }
    if is_3d:
        envelope = create_gaussian_pulse_3d(
            **kwargs,
            x_axis=np.linspace(-30, 30, 41) * ureg.um,
            y_axis=np.linspace(-30, 30, 45) * ureg.um,
        )
        r_axis = (envelope.r, envelope.x, envelope.y)
    else:
        envelope = create_gaussian_pulse(**kwargs, r_axis=np.linspace(0, 30, 41) * ureg.um)
        r_axis = envelope.r

    wrapped = ScalarFieldEnvelope(envelope.k0, envelope.t)
    wrapped.import_field(np.roll(envelope.Field, 32, axis=0), r_axis=r_axis)
    centered_stats = analyze_field(envelope)
    wrapped_stats = analyze_field(wrapped)

    # A sample permutation preserves these integrals to floating-point summation accuracy.
    np.testing.assert_allclose(
        wrapped_stats['fluence'].m_as('J/cm^2'), centered_stats['fluence'].m_as('J/cm^2'), rtol=1e-12
    )
    np.testing.assert_allclose(wrapped_stats['energy'].m_as('J'), centered_stats['energy'].m_as('J'), rtol=1e-12)
    # Parseval's identity provides an independent spectral check using all FFT bins.
    domega = wrapped_stats['omega'][1] - wrapped_stats['omega'][0]
    spectral_energy = (wrapped_stats['spectral_power'].sum() * domega).to('J')
    np.testing.assert_allclose(wrapped_stats['energy'].m_as('J'), spectral_energy.m_as('J'), rtol=1e-12)
