import numpy as np
from axiprop.containers import ScalarFieldEnvelope

import typing


def create_gaussian_pulse(
    wavelength,
    energy,
    duration_fwhm,
    radius,
    *,
    t_axis,
    r_axis,
    transverse_order=2,
    n_dump_r: int = 4,
    n_dump_t: int = 4,
):
    """Initialize a Gaussian pulse as a ScalarFieldEnvelope.

    Parameters
    ----------
    wavelength : pint.Quantity
        central wavelength of the pulse
    energy : pint.Quantity
        the total energy in the pulse
    duration_fwhm : pint.Quantity
        the FWHM duration
    radius : pint.Quantity
        the radius of the distribution.
    t_axis : pint.Quantity (array)
        array of times
    r_axis : pint.Quantity (array)
        array of r coordinates
    transverse_order : int, optional
        The number N in the exp(-(r/R)^N) transverse profile, default 2.
    n_dump_r, n_dump_t : int, optional
        Number of samples tapered at transverse and temporal boundaries,
        respectively. Each defaults to 4; zero disables that taper. The
        tapered pulse is normalized to the requested energy.

    Returns
    -------
    axiprop.containers.ScalarFieldEnvelope
        The envelope containing the Gaussian pulse
    """
    k0 = 2 * np.pi / wavelength
    tau = duration_fwhm / np.sqrt(2 * np.log(2))

    envelope = ScalarFieldEnvelope(k0.m_as('1/m'), t_axis.m_as('s'), n_dump_r=n_dump_r, n_dump_t=n_dump_t)
    envelope.make_gaussian_pulse(
        r_axis.m_as('m'),
        tau.m_as('s'),
        radius.m_as('m'),
        a0=1.0,
        n_ord=transverse_order,
        Energy=energy.m_as('J'),
        transform=True,
    )
    return envelope


def create_gaussian_pulse_3d(
    wavelength,
    energy,
    duration_fwhm,
    radius,
    *,
    t_axis,
    x_axis,
    y_axis,
    transverse_order=2,
    n_dump_r: int = 4,
    n_dump_t: int = 4,
):
    """Initialize a 3D Gaussian pulse as a ScalarFieldEnvelope.

    Parameters
    ----------
    wavelength : pint.Quantity
        central wavelength of the pulse
    energy : pint.Quantity
        the total energy in the pulse
    duration_fwhm : pint.Quantity
        the FWHM duration
    radius : pint.Quantity or tuple of pint.Quantity
        the radius of the distribution.
        May be a pair for different x and y radii.
    t_axis : pint.Quantity (array)
        array of times
    x_axis : pint.Quantity (array)
        array of x coordinates
    y_axis : pint.Quantity (array)
        array of y coordinates
    transverse_order : int or tuple of int, optional
        The number N in the exp(-(r/R)^N) transverse profile, default 2.
        May be a pair for different x and y orders.
    n_dump_r, n_dump_t : int, optional
        Number of samples tapered at transverse and temporal boundaries,
        respectively. Each defaults to 4; zero disables that taper. The
        tapered pulse is normalized to the requested energy.

    Returns
    -------
    axiprop.containers.ScalarFieldEnvelope
        The envelope containing the Gaussian pulse
    """
    from axiprop_utils.utils import ensure_tuple, generate_r_axis

    radius_x, radius_y = ensure_tuple(radius)
    transverse_order_x, transverse_order_y = ensure_tuple(transverse_order)

    radius_x = radius_x.m_as('m')
    radius_y = radius_y.m_as('m')
    t_axis = t_axis.m_as('s')
    x_axis = x_axis.m_as('m')
    y_axis = y_axis.m_as('m')

    k0 = 2 * np.pi / wavelength.m_as('m')
    tau = duration_fwhm.m_as('s') / np.sqrt(2 * np.log(2))

    x_profile = np.exp(-((x_axis / radius_x) ** transverse_order_x))
    y_profile = np.exp(-((y_axis / radius_y) ** transverse_order_y))
    t_profile = np.exp(-((t_axis / tau) ** 2))

    field = t_profile[:, None, None] * x_profile[None, :, None] * y_profile[None, None, :]

    envelope = ScalarFieldEnvelope(k0, t_axis, n_dump_r=n_dump_r, n_dump_t=n_dump_t)
    envelope.import_field(field, r_axis=generate_r_axis(x_axis, y_axis), transform=True, make_copy=True)

    energy_scaling = np.sqrt(energy.m_as('J') / envelope.Energy)
    envelope.Field *= energy_scaling
    envelope.Field_ft *= energy_scaling

    return envelope
