from pathlib import Path

import numpy as np
import pint

from axiprop_utils import create_gaussian_pulse, read_from_lasy, save_to_lasy

ureg = pint.get_application_registry()


def test_write_read(tmp_path: Path):
    wavelength = 1 * ureg.um
    energy = 1 * ureg.J
    duration_fwhm = 30 * ureg.fs
    radius = 10 * ureg.um

    t_axis = np.linspace(-4 * duration_fwhm, 4 * duration_fwhm, 100)
    r_axis = np.linspace(0, 3 * radius, 100)

    scl = create_gaussian_pulse(
        wavelength, energy, duration_fwhm=duration_fwhm, radius=radius, t_axis=t_axis, r_axis=r_axis
    )

    lasy_file = tmp_path / 'profile.h5'

    save_to_lasy(scl, lasy_file)

    scl_read = read_from_lasy(lasy_file)

    np.testing.assert_allclose(scl.r, scl_read.r)
    np.testing.assert_allclose(scl.t, scl_read.t)
    np.testing.assert_allclose(scl.Field, scl_read.Field)
    np.testing.assert_allclose(scl.Field_ft, scl_read.Field_ft)


def test_import_radial_damping(tmp_path):
    """Taper only the radial edge without renormalizing the remaining field."""
    envelope = create_gaussian_pulse(
        800 * ureg.nm,
        1 * ureg.mJ,
        20 * ureg.fs,
        15 * ureg.um,
        t_axis=np.linspace(-20, 20, 33) * ureg.fs,
        r_axis=np.linspace(0, 20, 25) * ureg.um,
        n_dump_r=0,
        n_dump_t=0,
    )
    filename = tmp_path / 'pulse.h5'
    save_to_lasy(envelope, filename)
    loaded = read_from_lasy(filename, n_dump_r=3)
    # Measure floating-point error relative to the peak, including samples tapered to zero.
    atol = np.max(abs(envelope.Field)) * 1e-13
    np.testing.assert_allclose(loaded.Field[:, -1], 0, atol=atol)
    np.testing.assert_allclose(loaded.Field[:, :-3], envelope.Field[:, :-3], rtol=1e-12, atol=atol)
    assert loaded.Energy < envelope.Energy
