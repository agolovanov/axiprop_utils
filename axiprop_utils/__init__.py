import typing
import warnings
from importlib.metadata import version as _version
from pathlib import Path

import numpy as np
import pint
from axiprop.containers import ScalarFieldEnvelope

from .axiparabola import (
    AxiparabolaPolynomial,
    ConstantIntensityAxiparabola,
    axiparabola_segmented_mirror,
    mirror_axiparabola,
)
from .optical_elements import (
    AxisymmetricMask,
    AxisymmetricMirror,
    Hole,
    ParabolicMirror,
    SegmentedParabolicMirror,
    SuperGaussianHole,
)
from .pulse import create_gaussian_pulse

if typing.TYPE_CHECKING:
    from typing import Any, Tuple

    import matplotlib
    import matplotlib.figure
    from axiprop.lib import (
        PropagatorFFT2,
        PropagatorFFT2Fresnel,
        PropagatorResampling,
        PropagatorResamplingFresnel,
        PropagatorSymmetric,
    )
    from axiprop.steppers import StepperFresnel, StepperNonParaxial

__version__ = _version('axiprop_utils')

ureg = pint.get_application_registry()


def mirror_reflection(kz, s):
    """Calculates a phase term from the reflection on a mirror with sag s for a given spectrum represented by the longitudinal wavevector kz.

    The formula is exp(-2i * s * kz), which corresponds to the phase acquired by a wave reflecting on a mirror with sag s.
    The factor of 2 accounts for the round trip of the wave to the mirror and back.

    Parameters
    ----------
    kz : np.ndarray of shape (N_kz,)
        the longitudinal wavevector axis
    s : np.ndarray of shape (N_s,)
        the sag of the mirror as a function of radius

    Returns
    -------
    np.ndarray of shape (N_kz, N_s)
        the phase term representing the reflection on the mirror

    """

    kz2d = (kz * np.ones((*kz.shape, *s.shape)).T).T
    phi = -2 * s[None, :] * kz2d
    if isinstance(phi, pint.Quantity):
        phi = phi.m_as('')
    return np.exp(1j * phi)


def mirror_parabolic(kz, r, f0):
    """Calculate the spectral multiplier produced by a parabolic mirror.

    .. deprecated::
        Use :class:`ParabolicMirror` instead.
    """
    warnings.warn(
        'mirror_parabolic() is deprecated; use ParabolicMirror instead',
        DeprecationWarning,
        stacklevel=2,
    )
    return ParabolicMirror(f0).spectral_multiplier(kz, r)


def hole(r, r_hole, *, l_smooth=None, order_smooth=2):
    """Introduce a hole with optional smooth boundaries.

    .. deprecated::
        Use :class:`Hole` instead.

    Parameters
    ----------
    r : np.ndarray
        The radial coordinate.
    r_hole : float
        The radius of the hole.
    l_smooth : float, optional
        The characteristic width of the smooth transition, by default None (which corresponds to a hard hole).
    order_smooth : int, optional
        The order of the smooth supergaussian transition, by default 2

    Returns
    -------
    np.ndarray
        The suppression mask.
    """
    warnings.warn('hole() is deprecated; use Hole instead', DeprecationWarning, stacklevel=2)
    r = r if isinstance(r, pint.Quantity) else r * ureg.m
    r_hole = r_hole if isinstance(r_hole, pint.Quantity) else r_hole * ureg.m
    if l_smooth is not None and not isinstance(l_smooth, pint.Quantity):
        l_smooth = l_smooth * ureg.m
    return Hole(r_hole, l_smooth=l_smooth, order_smooth=order_smooth).transmission(r)


def hole_supergaussian(r, r_hole, order: int):
    """Introduce a supergaussian-shaped suppression at the axis.

    The formula is 1 - exp(-(r/r_hole)^order).

    .. deprecated::
        Use :class:`SuperGaussianHole` instead.

    Parameters
    ----------
    r : np.ndarray
        The radial coordinate.
    r_hole : float
        The radius of the hole.
    order : int
        The order of the supergaussian.

    Returns
    -------
    np.ndarray
        The suppression mask.
    """
    warnings.warn('hole_supergaussian() is deprecated; use SuperGaussianHole instead', DeprecationWarning, stacklevel=2)
    r = r if isinstance(r, pint.Quantity) else r * ureg.m
    r_hole = r_hole if isinstance(r_hole, pint.Quantity) else r_hole * ureg.m
    return SuperGaussianHole(r_hole, order).transmission(r)


def is_envelope_3d(envelope: ScalarFieldEnvelope) -> bool:
    """Check if the envelope is 3D (2D in the transverse direction).

    Parameters
    ----------
    envelope : ScalarFieldEnvelope
        the envelope.

    Returns
    -------
    bool
        True if the envelope is 3D, False otherwise.
    """
    if len(envelope.Field.shape) == 3:
        return True
    else:
        return False


def plot_field(
    field: ScalarFieldEnvelope | dict,
    *,
    r_units: pint.Unit | str = 'um',
    lambda_lim: 'Tuple[pint.Quantity, pint.Quantity] | None' = None,
    t_lim: 'Tuple[pint.Quantity, pint.Quantity] | None' = None,
    r_lim: pint.Quantity | None = None,
    figtitle: str | None = None,
    return_figure: bool = False,
) -> 'Tuple[matplotlib.figure.Figure, Any]':
    """Plot the scalar field envelope.

    Parameters
    ----------
    field : ScalarFieldEnvelope | dict
        either the envelope or the result of `analyze_field` run on it.
    r_units : pint.Unit | str, optional
        units to be used for the r axis, by default 'um'
    lambda_lim : Tuple[pint.Quantity, pint.Quantity], optional
        limits for the wavelength axis, by default None
    t_lim : Tuple[pint.Quantity, pint.Quantity], optional
        limits for the time axis, by default None
    r_lim : pint.Quantity, optional
        upper limit for the r axis, by default None
    figtitle : str, optional
        the title of the figure, by default None
    return_figure : bool, optional
        whether to return the figure and axes, by default False

    Returns
    -------
    Tuple[matplotlib.figure.Figure, Any] or None
        figure and axes created by matplotlib for further customization (if return_figure is True)
    """
    import matplotlib.pyplot as plt
    import mpl_utils
    from mpl_utils import remove_grid

    from axiprop_utils.utils import ensure_tuple

    c = ureg('speed_of_light')

    if isinstance(field, ScalarFieldEnvelope):
        field = analyze_field(field)

    is_3d = field['3d']

    omega_axis = field['omega']
    t_axis = field['t']
    lambda_axis = field['lambda']
    if is_3d:
        x_axis = field['x'].to(r_units)
        y_axis = field['y'].to(r_units)
    else:
        r_axis = field['r'].to(r_units)
    omega0 = field['omega0']
    power = field['power']

    if is_3d:
        fig, axes_grid = plt.subplots(figsize=(7, 6), ncols=3, nrows=3)
    else:
        fig, axes_grid = plt.subplots(figsize=(7, 4), ncols=3, nrows=2)
    axes_iter = iter(axes_grid.flatten())

    print(f'Peak field {field["max_field"]:.3g~}')
    print(f'Peak a0 {field["a0"]:.3g}')
    print(f'Peak power {np.max(power):.3g~}')
    print(f'Energy {field["energy"]:.3g~}')
    print(f'Duration {field["duration_global"]:.3g~} (global), {field["duration_on_axis"]:.3g~} (on-axis)')
    if is_3d:
        print(f'x size: {field["x_fwhm"]:.3g~} (FWHM), {field["w0_x"]:.3g~} (1/e^2 spot size equivalent)')
        print(f'y size: {field["y_fwhm"]:.3g~} (FWHM), {field["w0_y"]:.3g~} (1/e^2 spot size equivalent)')
    else:
        print(f'Transverse size: {field["d_fwhm"]:.3g~} (FWHM), {field["w0"]:.3g~} (1/e^2 spot size equivalent)')

    if t_lim is None:
        t_lim = np.min(t_axis), np.max(t_axis)

    if lambda_lim is None:
        lambda_lim = (np.min(lambda_axis), np.max(lambda_axis))

    if r_lim is None:
        if is_3d:
            x_lim = (np.min(x_axis), np.max(x_axis))
            y_lim = (np.min(y_axis), np.max(y_axis))
        else:
            r_lim = (np.min(r_axis), np.max(r_axis))
    else:
        if is_3d:
            xmax, ymax = ensure_tuple(r_lim.to(r_units))
            x_lim = (-xmax, xmax)
            y_lim = (-ymax, ymax)
        else:
            r_lim = (np.min(r_axis), r_lim.to(r_units))

    omega_lim = (2 * np.pi * c / lambda_lim[1], 2 * np.pi * c / lambda_lim[0])
    omega_relative_lim = tuple((omega / omega0).m_as('') for omega in omega_lim)

    if is_3d:
        ax = next(axes_iter)
        extent = mpl_utils.calculate_extent(t_axis, x_axis)
        ax.imshow(np.sqrt(field['intensity_x'].T.magnitude), extent=extent, aspect='auto', origin='lower')
        ax.set_xlabel(f'Duration, {t_axis.units}')
        ax.set_ylabel(f'$x$, {x_axis.units}')
        ax.set_xlim(t_lim)
        ax.set_ylim(x_lim)
        remove_grid(ax)

        ax = next(axes_iter)
        extent = mpl_utils.calculate_extent(t_axis, y_axis)
        ax.imshow(np.sqrt(field['intensity_y'].T.magnitude), extent=extent, aspect='auto', origin='lower')
        ax.set_xlabel(f'Duration, {t_axis.units}')
        ax.set_ylabel(f'$y$, {y_axis.units}')
        ax.set_xlim(t_lim)
        ax.set_ylim(y_lim)
        remove_grid(ax)
    else:
        ax = next(axes_iter)
        extent = mpl_utils.calculate_extent(t_axis, r_axis)
        ax.imshow(np.sqrt(field['intensity'].T.magnitude), extent=extent, aspect='auto', origin='lower')
        ax.set_xlabel(f'Duration, {t_axis.units}')
        ax.set_ylabel(f'Radius, {r_axis.units}')
        ax.set_xlim(t_lim)
        ax.set_ylim(r_lim)
        remove_grid(ax)

    ax = next(axes_iter)
    ax.plot(t_axis, power)
    ax.set_xlabel(f'Duration, {t_axis.units}')
    ax.set_ylabel(f'Power, {power.units}')
    ax.set_xlim(t_lim)
    ax.set_ylim(ymin=0)

    if is_3d:
        ax = next(axes_iter)
        extent = mpl_utils.calculate_extent(x_axis, y_axis)
        ax.imshow(field['fluence'].magnitude, extent=extent, aspect='auto', origin='lower')
        ax.set_xlabel(f'$x$, {x_axis.units}')
        ax.set_ylabel(f'$y$, {y_axis.units}')
        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)
        remove_grid(ax)

        ax = next(axes_iter)
        ax.plot(x_axis, field['fluence_x'].to('J/cm^2'))
        ax.set_xlabel(f'$x$, {x_axis.units}')
        ax.set_ylabel('Fluence, J/cm$^2$')
        ax.set_xlim(x_lim)
        ax.set_ylim(ymin=0)

        ax = next(axes_iter)
        ax.plot(y_axis, field['fluence_y'].to('J/cm^2'))
        ax.set_xlabel(f'$y$, {y_axis.units}')
        ax.set_ylabel('Fluence, J/cm$^2$')
        ax.set_xlim(y_lim)
        ax.set_ylim(ymin=0)
    else:
        ax = next(axes_iter)
        ax.plot(r_axis, field['fluence'].to('J/cm^2'))
        ax.set_xlabel(f'Radius, {r_axis.units}')
        ax.set_ylabel('Fluence, J/cm$^2$')
        ax.set_xlim(r_lim)
        ax.set_ylim(ymin=0)

    omega_rel = (omega_axis / omega0).m_as('')
    if is_3d:
        ax = next(axes_iter)
        extent = mpl_utils.calculate_extent(omega_rel, x_axis)
        ax.imshow(np.sqrt(field['spectral_intensity_x'].T.magnitude), extent=extent, aspect='auto', origin='lower')
        ax.set_xlim(omega_relative_lim)
        ax.set_ylim(x_lim)
        ax.set_xlabel(r'$\omega/\omega_0$')
        ax.set_ylabel(f'$x$, {x_axis.units}')
        remove_grid(ax)

        ax = next(axes_iter)
        extent = mpl_utils.calculate_extent(omega_rel, y_axis)
        ax.imshow(np.sqrt(field['spectral_intensity_y'].T.magnitude), extent=extent, aspect='auto', origin='lower')
        ax.set_xlim(omega_relative_lim)
        ax.set_ylim(y_lim)
        ax.set_xlabel(r'$\omega/\omega_0$')
        ax.set_ylabel(f'$y$, {y_axis.units}')
        remove_grid(ax)
    else:
        ax = next(axes_iter)
        extent = mpl_utils.calculate_extent(omega_rel, r_axis)
        ax.imshow(np.sqrt(field['spectral_intensity'].T.magnitude), extent=extent, aspect='auto', origin='lower')
        ax.set_xlim(omega_relative_lim)
        ax.set_ylim(r_lim)
        ax.set_xlabel(r'$\omega/\omega_0$')
        ax.set_ylabel(f'Radius, {r_axis.units}')
        remove_grid(ax)

    ax = next(axes_iter)
    ax.plot(lambda_axis[lambda_axis > 0], field['spectral_power_lambda'][lambda_axis > 0].to('mJ/nm'))
    ax.set_xlim(lambda_lim)
    ax.set_ylim(ymin=0)
    ax.set_xlabel('Wavelength, nm')
    ax.set_ylabel('Spectral power, mJ/nm')

    fig.suptitle(figtitle)

    if return_figure:
        return fig, axes_grid


def analyze_field(
    scl: ScalarFieldEnvelope,
    *,
    r_units='um',
    plot_field=False,
    **plot_kwargs,
):
    from pic_utils.functions import fwhm, fwhm_radial

    is_3d = is_envelope_3d(scl)

    if not plot_field and plot_kwargs:
        raise ValueError(f'Additional parameters supplied: {plot_kwargs.keys()}, but plot_field is False')

    c = ureg('speed_of_light')
    eps0 = ureg('vacuum_permittivity')
    e = ureg('elementary_charge')
    m = ureg('electron_mass')

    t_axis = (scl.t * ureg.s).to('fs')

    k0 = scl.k0 * ureg('1/m')
    omega0 = scl.omega0 * ureg('1/s')
    if is_3d:
        x_axis = (scl.x * ureg.m).to(r_units)
        y_axis = (scl.y * ureg.m).to(r_units)
        dx = x_axis[1] - x_axis[0]
        dy = y_axis[1] - y_axis[0]
        ix_center = len(x_axis) // 2
        iy_center = len(y_axis) // 2
    else:
        r_axis = (scl.r * ureg.m).to(r_units)
        dr = r_axis[1] - r_axis[0]
    dt = t_axis[1] - t_axis[0]

    E = scl.Field * ureg('V/m')

    if is_3d:
        phase_x = np.angle(E.magnitude[:, :, iy_center])
        phase_y = np.angle(E.magnitude[:, ix_center, :])
    else:
        phase = np.angle(E.magnitude)

    intensity = (c * eps0 * np.abs(E) ** 2 / 2).to('W/cm^2')
    if is_3d:
        intensity_x = intensity[:, :, iy_center]
        intensity_y = intensity[:, ix_center, :]
        intensity_axis = intensity_x[:, ix_center]
    else:
        intensity_axis = intensity[:, 0]
    max_intensity = np.max(intensity)

    max_field = np.max(np.abs(E)).to('V/m')
    a0 = (e * max_field / m / c / omega0).m_as('')

    if is_3d:
        power = np.trapezoid(np.trapezoid(intensity, dx=dy, axis=2), dx=dx, axis=1).to('TW')
    else:
        power = np.trapezoid(intensity * r_axis * 2 * np.pi, dx=dr).to('TW')
    # FFT samples cover a period of Nt * dt, including the interval across the time boundary.
    energy = (np.sum(power) * dt).to('J')
    duration = fwhm(power, t_axis)
    on_axis_duration = fwhm(intensity_axis, t_axis)
    fluence = (np.sum(intensity, axis=0) * dt).to('J/cm^2')
    if is_3d:
        fluence_x = fluence[:, iy_center]
        fluence_y = fluence[ix_center, :]

    del E

    k_axis = np.fft.fftshift(scl.k_freq) / ureg.m
    omega_axis = (c * k_axis).to('1/s')
    lambda_axis = (2 * np.pi / k_axis).to('nm')
    domega = omega_axis[1] - omega_axis[0]

    E_ft = np.fft.fftshift(scl.Field_ft, axes=0)

    if is_3d:
        spectral_phase_x = np.angle(E_ft[:, :, iy_center])
        spectral_phase_y = np.angle(E_ft[:, ix_center, :])
    else:
        spectral_phase = np.angle(E_ft)

    spectral_intensity = (np.pi * c * eps0 * np.abs(E_ft * ureg('V/m') / domega) ** 2).to('J s / cm^2')
    if is_3d:
        spectral_intensity_x = spectral_intensity[:, :, iy_center]
        spectral_intensity_y = spectral_intensity[:, ix_center, :]
        spectral_power = np.trapezoid(np.trapezoid(spectral_intensity, dx=dy, axis=2), dx=dx, axis=1).to('J s')
    else:
        spectral_power = 2 * np.pi * np.trapezoid(spectral_intensity * r_axis, dx=dr).to('J s')
    spectral_power_lambda = (spectral_power * 2 * np.pi * c / lambda_axis**2).to('mJ/nm')

    if is_3d:
        x_fwhm = fwhm(fluence_x, x_axis)
        y_fwhm = fwhm(fluence_y, y_axis)
        w0_x = x_fwhm / np.sqrt(2 * np.log(2))
        w0_y = y_fwhm / np.sqrt(2 * np.log(2))
    else:
        d_fwhm = fwhm_radial(fluence, r_axis)
        r_fwhm = d_fwhm / 2
        w0 = d_fwhm / np.sqrt(2 * np.log(2))

    output = {
        'envelope': scl,
        'k0': k0,
        'omega0': omega0,
        'a0': a0,
        'max_intensity': max_intensity,
        'intensity_axis': intensity_axis,
        'spectral_power': spectral_power,
        'k': k_axis,
        'power': power,
        't': t_axis,
        'lambda': lambda_axis,
        'omega': omega_axis,
        'spectral_power_lambda': spectral_power_lambda,
        'fluence': fluence,
        'energy': energy,
        'max_field': max_field,
        'duration_global': duration,
        'duration_on_axis': on_axis_duration,
    }

    if is_3d:
        output['x'] = x_axis
        output['y'] = y_axis
        output['intensity_x'] = intensity_x
        output['intensity_y'] = intensity_y
        output['spectral_intensity_x'] = spectral_intensity_x
        output['spectral_intensity_y'] = spectral_intensity_y
        output['fluence_x'] = fluence_x
        output['fluence_y'] = fluence_y
        output['3d'] = True
        output['x_fwhm'] = x_fwhm
        output['y_fwhm'] = y_fwhm
        output['w0_x'] = w0_x
        output['w0_y'] = w0_y
        output['phase_x'] = phase_x
        output['phase_y'] = phase_y
        output['spectral_phase_x'] = spectral_phase_x
        output['spectral_phase_y'] = spectral_phase_y
    else:
        output['r'] = r_axis
        output['intensity'] = intensity
        output['spectral_intensity'] = spectral_intensity
        output['3d'] = False
        output['d_fwhm'] = d_fwhm
        output['r_fwhm'] = r_fwhm
        output['w0'] = w0
        output['phase'] = phase
        output['spectral_phase'] = spectral_phase

    if plot_field:
        plot_field_func = globals()['plot_field']  # hack around shadowing by the local parameter
        fig, axes = plot_field_func(output, r_units=r_units, return_figure=True, **plot_kwargs)
        output['figure'] = fig
        output['axes'] = axes

    return output


def analyze_time_series(
    field_array, z_axis, t_axis, r_axis, k0, is_3d=False, show_progress=True, *, include_field: bool = True
) -> dict:
    """Calculate diagnostics from propagated spectral envelopes.

    Parameters
    ----------
    field_array : np.ndarray
        The spectral envelopes indexed by axial position.
    z_axis : pint.Quantity
        The axial positions.
    t_axis : pint.Quantity
        The time grid of an envelope.
    r_axis : pint.Quantity or tuple of pint.Quantity
        The radial grid for an axisymmetric envelope or the x and y grids for a 3D envelope.
    k0 : float
        The central wavenumber in inverse meters.
    is_3d : bool, optional
        Whether the envelopes have a Cartesian transverse grid, by default False.
    show_progress : bool, optional
        Whether to display a progress bar, by default True.
    include_field : bool, optional
        Whether to include the input spectral envelopes under the ``'field'`` key, by default True.

    Returns
    -------
    dict
        The axes, field diagnostics, and optionally the input spectral envelopes.
    """
    from pic_utils.functions import fwhm, fwhm_radial
    from tqdm.auto import tqdm

    from axiprop_utils.utils import generate_r_axis

    c = ureg('speed_of_light')

    z_size = len(z_axis)
    t_size = len(t_axis)

    if is_3d:
        x_axis, y_axis = r_axis
        x_size = len(x_axis)
        y_size = len(y_axis)
        r_axis_import = generate_r_axis(x_axis, y_axis)
    else:
        r_size = len(r_axis)
        r_axis_import = r_axis.m_as('m')

    intensity_axis = np.ones((z_size, t_size))
    max_intensity = np.ones(z_size)

    if not is_3d:
        max_intensity_transverse = np.ones((z_size, r_size))  # TODO implement for 3D case

    a0 = np.zeros(z_size)
    power = np.ones((z_size, t_size))
    duration_axis = np.ones(z_size)
    peak_position_axis = np.ones(z_size)
    centroid_position_axis = np.ones(z_size)
    duration = np.ones(z_size)
    energy = np.zeros(z_size)

    if is_3d:
        fluence_x = np.ones((z_size, x_size))
        fluence_y = np.ones((z_size, y_size))
        x_fwhm = np.zeros(z_size)
        y_fwhm = np.zeros(z_size)
        w0_x = np.zeros(z_size)
        w0_y = np.zeros(z_size)
    else:
        fluence = np.ones((z_size, r_size))
        d_fwhm = np.zeros(z_size)
        r_fwhm = np.zeros(z_size)
        w0 = np.zeros(z_size)

    for i, z in enumerate(tqdm(z_axis, disable=not show_progress)):
        t_loc = (t_axis.min() + z_axis[i] / c).to('s').magnitude

        sclDiag = ScalarFieldEnvelope(k0=k0, t_axis=t_axis.m_as('s'), n_dump_r=0, n_dump_t=0)
        sclDiag.import_field_ft(
            field_array[i],
            t_loc=t_loc,
            r_axis=r_axis_import,
            transform=True,
            clean_boundaries=False,
            clean_boundaries_r=False,
            clean_boundaries_t=False,
        )
        analysis = analyze_field(sclDiag)

        max_intensity[i] = analysis['max_intensity'].m_as('W/cm^2')
        intensity_axis[i] = analysis['intensity_axis'].m_as('W/cm^2')

        power[i] = analysis['power'].m_as('TW')

        duration[i] = fwhm(power[i], t_axis).m_as('fs')
        duration_axis[i] = fwhm(intensity_axis[i], t_axis).m_as('fs')

        peak_position_axis[i] = t_axis[np.argmax(intensity_axis[i])].m_as('fs')
        centroid_position_axis[i] = (np.sum(intensity_axis[i] * t_axis) / np.sum(intensity_axis[i])).m_as('fs')

        a0[i] = analysis['a0']
        energy[i] = analysis['energy'].m_as('J')

        if is_3d:
            fluence_x[i] = analysis['fluence_x'].m_as('J/cm^2')
            fluence_y[i] = analysis['fluence_y'].m_as('J/cm^2')
            x_fwhm[i] = analysis['x_fwhm'].m_as('um')
            y_fwhm[i] = analysis['y_fwhm'].m_as('um')
            w0_x[i] = analysis['w0_x'].m_as('um')
            w0_y[i] = analysis['w0_y'].m_as('um')
        else:
            fluence[i] = analysis['fluence'].m_as('J/cm^2')
            d_fwhm[i] = analysis['d_fwhm'].m_as('um')
            r_fwhm[i] = analysis['r_fwhm'].m_as('um')
            w0[i] = analysis['w0'].m_as('um')
            max_intensity_transverse[i] = np.max(analysis['intensity'], axis=0).m_as('W/cm^2')

    max_intensity = max_intensity * ureg('W/cm^2')
    intensity_axis = intensity_axis * ureg('W/cm^2')
    power = power * ureg('TW')
    duration = duration * ureg('fs')
    duration_axis = duration_axis * ureg('fs')
    peak_position_axis = peak_position_axis * ureg('fs')
    centroid_position_axis = centroid_position_axis * ureg('fs')
    energy = energy * ureg('J')

    if is_3d:
        fluence_x = fluence_x * ureg('J/cm^2')
        fluence_y = fluence_y * ureg('J/cm^2')
        x_fwhm = x_fwhm * ureg('um')
        y_fwhm = y_fwhm * ureg('um')
        w0_x = w0_x * ureg('um')
        w0_y = w0_y * ureg('um')
    else:
        fluence = fluence * ureg('J/cm^2')
        d_fwhm = d_fwhm * ureg('um')
        r_fwhm = r_fwhm * ureg('um')
        w0 = w0 * ureg('um')
        max_intensity_transverse = max_intensity_transverse * ureg('W/cm^2')

    if len(z_axis) > 1:
        dv_centroid = np.gradient((c * centroid_position_axis).m_as('m'), z_axis.m_as('m'))
    else:
        dv_centroid = np.zeros_like(centroid_position_axis) * ureg('m/s')

    res = {
        'z': z_axis,
        't': t_axis,
        'k0': k0 / ureg.m,
        'a0': a0,
        'max_intensity': max_intensity,
        'intensity_axis': intensity_axis,
        'power': power,
        'energy': energy,
        'duration': duration,
        'duration_axis': duration_axis,
        'peak_position_axis': peak_position_axis,
        'centroid_position_axis': centroid_position_axis,
        'dv_centroid': dv_centroid,
    }

    if include_field:
        res['field'] = field_array

    if is_3d:
        res['x'] = x_axis
        res['y'] = y_axis
        res['fluence_x'] = fluence_x
        res['fluence_y'] = fluence_y
        res['x_fwhm'] = x_fwhm
        res['y_fwhm'] = y_fwhm
        res['w0_x'] = w0_x
        res['w0_y'] = w0_y
    else:
        res['r'] = r_axis
        res['fluence'] = fluence
        res['d_fwhm'] = d_fwhm
        res['r_fwhm'] = r_fwhm
        res['w0'] = w0
        res['max_intensity_transverse'] = max_intensity_transverse

    res['omega0'] = (res['k0'] * c).to('1/s')
    res['lambda0'] = (2 * np.pi / res['k0']).to('um')

    return res


def create_symmetric_propagator(envelope: ScalarFieldEnvelope) -> 'PropagatorSymmetric':
    from axiprop.lib import PropagatorSymmetric

    return PropagatorSymmetric((np.max(envelope.r), envelope.r.size), envelope.k_freq)


def create_resampling_propagator(
    envelope: ScalarFieldEnvelope, R_new: pint.Quantity, Nr_new: int
) -> 'PropagatorResampling':
    from axiprop.lib import PropagatorResampling

    return PropagatorResampling(r_axis=envelope.r, kz_axis=envelope.k_freq, r_axis_new=(R_new.m_as('m'), Nr_new))


def create_resampling_propagator_fresnel(
    envelope: ScalarFieldEnvelope,
    R_new: pint.Quantity,
    Nr_new: int,
    *,
    design_distance: pint.Quantity,
    **prop_kwargs,
) -> 'PropagatorResamplingFresnel':
    """Create an axisymmetric Fresnel propagator with radial resampling.

    The design distance determines the numerical sampling of the Fresnel
    transform. For propagation to a single plane, it should equal the
    propagation distance. When evaluating several nearby planes, it should
    normally be the smallest positive propagation distance.

    Parameters
    ----------
    envelope : ScalarFieldEnvelope
        Envelope defining the input radial and longitudinal-wavenumber grids.
    R_new : pint.Quantity
        Radial extent of the output grid.
    Nr_new : int
        Number of points in the output radial grid.
    design_distance : pint.Quantity
        Positive reference propagation distance used to construct the
        Fresnel-transform grid.
    **prop_kwargs
        Additional arguments passed to ``PropagatorResamplingFresnel``.

    Returns
    -------
    PropagatorResamplingFresnel
        The configured propagator.
    """
    from axiprop.lib import PropagatorResamplingFresnel

    if is_envelope_3d(envelope):
        raise ValueError('A radial resampling propagator can only be created based on an axisymmetric envelope')

    design_distance_m = design_distance.m_as('m')
    if design_distance_m <= 0:
        raise ValueError('The Fresnel design distance must be positive')

    return PropagatorResamplingFresnel(
        r_axis=envelope.r,
        kz_axis=envelope.k_freq,
        dz=design_distance_m,
        r_axis_new=(R_new.m_as('m'), Nr_new),
        **prop_kwargs,
    )


def create_propagator_3d(envelope: ScalarFieldEnvelope) -> 'PropagatorFFT2':
    from axiprop.lib import PropagatorFFT2

    if not is_envelope_3d(envelope):
        raise ValueError('A 3D propagator can only be created based on a 3D envelope')

    x_axis_def = (np.ptp(envelope.x), envelope.x.size)
    y_axis_def = (np.ptp(envelope.y), envelope.y.size)

    return PropagatorFFT2(x_axis_def, y_axis_def, envelope.k_freq)


def create_propagator_3d_fresnel(
    envelope: ScalarFieldEnvelope,
    **prop_kwargs,
) -> 'PropagatorFFT2Fresnel':
    from axiprop.lib import PropagatorFFT2Fresnel

    if not is_envelope_3d(envelope):
        raise ValueError('A 3D propagator can only be created based on a 3D envelope')

    x_axis_def = (np.ptp(envelope.x), envelope.x.size)
    y_axis_def = (np.ptp(envelope.y), envelope.y.size)

    return PropagatorFFT2Fresnel(x_axis_def, y_axis_def, envelope.k_freq, **prop_kwargs)


def create_default_propagator(envelope: ScalarFieldEnvelope) -> 'PropagatorSymmetric | PropagatorFFT2Fresnel':
    """Create a default propagator for the envelope.

    For 3D envelopes, a PropagatorFFT2Fresnel is created.
    For 2D envelopes, a PropagatorSymmetric is created.

    Parameters
    ----------
    envelope : ScalarFieldEnvelope
        the envelope

    Returns
    -------
    PropagatorSymmetric | PropagatorFFT2Fresnel
        the propagator
    """
    if is_envelope_3d(envelope):
        return create_propagator_3d_fresnel(envelope)
    else:
        return create_symmetric_propagator(envelope)


def get_propagator_r_axis(
    propagator: 'StepperNonParaxial | StepperFresnel',
) -> 'np.ndarray | Tuple[np.ndarray, np.ndarray, np.ndarray]':
    """Get the r axis of the propagator, as required by ScalarFieldEnvelope import.

    For 3D propagators, the r axis is a tuple of r, x and y axes.

    Parameters
    ----------
    propagator : StepperNonParaxial | StepperFresnel
        the propagator

    Returns
    -------
    np.ndarray | Tuple[np.ndarray, np.ndarray, np.ndarray]
        the r axis
    """
    from axiprop.lib import PropagatorFFT2Fresnel, PropagatorResampling, PropagatorResamplingFresnel

    from axiprop_utils.utils import generate_r_axis

    if isinstance(propagator, PropagatorResampling):
        return propagator.r_new
    elif isinstance(propagator, PropagatorResamplingFresnel):
        return propagator.r_new
    elif isinstance(propagator, PropagatorFFT2Fresnel):
        return generate_r_axis(*propagator.r_new)
    elif hasattr(propagator, 'x'):
        return (propagator.r, propagator.x, propagator.y)
    else:
        return propagator.r


def calculate_time_series(
    envelope: ScalarFieldEnvelope, z_axis: pint.Quantity, prop=None, *, show_progress=True, include_field: bool = True
) -> dict:
    """Propagate an envelope and calculate diagnostics at each axial position.

    Parameters
    ----------
    envelope : ScalarFieldEnvelope
        The input envelope.
    z_axis : pint.Quantity
        Axial positions at which to calculate diagnostics.
    prop : StepperNonParaxial or StepperFresnel, optional
        The propagator to use. By default, one is created for the envelope.
    show_progress : bool, optional
        Whether to display progress bars, by default True.
    include_field : bool, optional
        Whether to retain the propagated spectral envelopes under the ``'field'`` key, by default True.
        Set to False to release the field array after computing the diagnostics.

    Returns
    -------
    dict
        The axes, field diagnostics, and optionally the propagated spectral envelopes.
    """
    is_3d = is_envelope_3d(envelope)

    if prop is None:
        prop = create_default_propagator(envelope)

    field_propagated = prop.steps(envelope.Field_ft, z_axis=z_axis.m_as('m'), show_progress=show_progress)
    t_axis = envelope.t * ureg.s
    r_axis = get_propagator_r_axis(prop)
    if isinstance(r_axis, tuple):
        r_axis = (r_axis[1] * ureg.m, r_axis[2] * ureg.m)
    else:
        r_axis = r_axis * ureg.m

    return analyze_time_series(
        field_propagated,
        z_axis,
        t_axis,
        r_axis,
        envelope.k0,
        is_3d=is_3d,
        show_progress=show_progress,
        include_field=include_field,
    )


def envelope_from_time_series(time_series: dict, iteration):
    c = ureg('speed_of_light')

    k0 = time_series['k0'].m_as('1/m')
    t_loc = (time_series['t'].min() + time_series['z'][iteration] / c).m_as('s')
    r_axis = time_series['r'].m_as('m')
    t_axis = time_series['t'].m_as('s')

    scl = ScalarFieldEnvelope(k0=k0, t_axis=t_axis, n_dump_r=0, n_dump_t=0)
    scl.import_field_ft(
        time_series['field'][iteration],
        t_loc=t_loc,
        r_axis=r_axis,
        transform=True,
        clean_boundaries=False,
        clean_boundaries_r=False,
        clean_boundaries_t=False,
    )
    return scl


def apply_spectral_multiplier(envelope: ScalarFieldEnvelope, multiplier: np.ndarray) -> ScalarFieldEnvelope:
    """Apply spectral multiplier to the envelope.

    Parameters
    ----------
    envelope : ScalarFieldEnvelope
        the envelope to be modified
    multiplier : np.ndarray
        the spectral multiplier array

    Returns
    -------
    ScalarFieldEnvelope
        The new envelope with the applied multiplier
    """
    is_3d = is_envelope_3d(envelope)
    if is_3d:
        r_axis = (envelope.r, envelope.x, envelope.y)
    else:
        r_axis = envelope.r

    envelope_new = ScalarFieldEnvelope(k0=envelope.k0, t_axis=envelope.t, n_dump_r=0, n_dump_t=0)
    envelope_new.import_field_ft(
        envelope.Field_ft * multiplier,
        r_axis=r_axis,
        transform=True,
        clean_boundaries=False,
        clean_boundaries_r=False,
        clean_boundaries_t=False,
    )
    return envelope_new


def save_to_lasy(envelope: ScalarFieldEnvelope, filename: str | Path):
    """Save an envelope to the lasy envelope format.

    Parameters
    ----------
    envelope : ScalarFieldEnvelope
        the envelope to be saved
    filename : str | Path
        The name of the file.
        If it doesn't have an extension, .h5 will be assumed.

    Raises
    ------
    FileNotFoundError
        if lasy fails to write an expected file.
    """
    from axiprop.utils import export_to_lasy

    filename = Path(filename)
    if not filename.suffix:
        filename = filename.with_suffix('.h5')
    write_dir = filename.parent
    file_format = filename.suffix[1:]
    prefix = filename.stem
    expected_lasy_filename = write_dir / f'{prefix}_00000.{file_format}'
    final_filename = filename

    laser = export_to_lasy(([envelope], np.array([0])), dimensions='rt')
    laser.write_to_file(prefix, file_format=file_format, write_dir=write_dir.resolve())

    if expected_lasy_filename.exists():
        expected_lasy_filename.rename(final_filename)
    else:
        raise FileNotFoundError(f'File {expected_lasy_filename} was not created by the lasy writer')


def read_from_lasy(filename: Path | str, energy_coeff: float = 1.0, *, n_dump_r: int = 0) -> ScalarFieldEnvelope:
    """Read a scalar field envelope from a lasy file.

    Parameters
    ----------
    filename : Path | str
        path to the input file
    energy_coeff : float, optional
        factor to adjust the energy after reading, by default 1.0
    n_dump_r : int, optional
        Number of samples tapered at the outer radial boundary. Zero (the
        default) disables damping. Tapering removes energy; the result
        is not renormalized. Temporal damping is not applied.

    Returns
    -------
    ScalarFieldEnvelope
        the resulting envelope

    """
    from axiprop.utils import import_from_lasy_grid
    from lasy.profiles.from_openpmd_profile import FromOpenPMDProfile
    from lasy.utils.grid import Grid

    profile = FromOpenPMDProfile(str(filename), envelope_name='laserEnvelope')
    if profile.dim != 'rt' or profile.array.shape[0] != 1:
        raise NotImplementedError('Only axisymmetric LASY fields with azimuthal mode zero are supported')
    r_axis, t_axis = profile.axes['r'], profile.axes['t']
    grid = Grid('rt', (r_axis[0], t_axis[0]), (r_axis[-1], t_axis[-1]), (r_axis.size, t_axis.size), n_azimuthal_modes=1)
    # Exclude LASY's extra mirrored radial sample, if present, without interpolation.
    grid.set_temporal_field(profile.array[:, -r_axis.size :, :])
    containers, _ = import_from_lasy_grid(grid, 'rt', profile.omega0, nr_boundary=n_dump_r)
    scl = containers[0]
    scaling = np.sqrt(energy_coeff)
    scl.Field *= scaling
    scl.Field_ft *= scaling
    return scl


def add_pulse_front_curvature(
    envelope: ScalarFieldEnvelope, pfc: pint.Quantity, *, return_correction_terms: bool = False
) -> ScalarFieldEnvelope | tuple[ScalarFieldEnvelope, pint.Quantity]:
    """Add pulse front curvature (PFC) to the envelope.

    Parameters
    ----------
    envelope : ScalarFieldEnvelope
        The input envelope
    pfc : pint.Quantity
        The pulse front curvature value
    return_correction_terms : bool, optional
        Whether to return the applied radial delay along with the envelope, by default False

    Returns
    -------
    ScalarFieldEnvelope
        The envelope with added pulse front curvature.
        If `return_correction_terms` is True, also returns (envelope, tau_delay).
    """
    tau_delay = pfc * (envelope.r * ureg.m) ** 2
    envelope = apply_radial_delay(envelope, tau_delay)

    if return_correction_terms:
        return envelope, tau_delay
    else:
        return envelope


def propagate_envelope(
    envelope: ScalarFieldEnvelope,
    distance: pint.Quantity,
    propagator: 'StepperNonParaxial | StepperFresnel',
) -> ScalarFieldEnvelope:
    """Propagate an envelope to a specific coordinate.

    Parameters
    ----------
    envelope : ScalarFieldEnvelope
        Envelope to be propagated
    distance : pint.Quantity
        Propagation distance
    propagator : StepperNonParaxial | StepperFresnel
        The propagator

    Returns
    -------
    ScalarFieldEnvelope
        Envelope after the propagation.
    """
    c = ureg('speed_of_light')

    t_loc = envelope.t.min() + (distance / c).m_as('s')
    E_propagated = propagator.step(envelope.Field_ft, distance.m_as('m'))

    r_axis = get_propagator_r_axis(propagator)

    new_envelope = ScalarFieldEnvelope(envelope.k0, envelope.t, n_dump_r=0, n_dump_t=0)
    new_envelope.import_field_ft(
        E_propagated,
        t_loc=t_loc,
        r_axis=r_axis,
        transform=True,
        clean_boundaries=False,
        clean_boundaries_r=False,
        clean_boundaries_t=False,
    )
    return new_envelope


def calculate_fluence_radius(envelope: ScalarFieldEnvelope | dict, threshold: float) -> pint.Quantity:
    """Calculate the radius at which the fluence drops below a certain threshold.

    Only works for 2D envelopes.

    Parameters
    ----------
    envelope : ScalarFieldEnvelope | dict
        The envelope or the result of `analyze_field` run on it.
    threshold : float
        The threshold for the fluence.

    Returns
    -------
    pint.Quantity
        The radius at which the fluence drops below the threshold.

    Raises
    ------
    NotImplementedError
        If the envelope is 3D.
    """
    if isinstance(envelope, ScalarFieldEnvelope):
        envelope = analyze_field(envelope)

    if envelope['3d']:
        raise NotImplementedError('Fluence radius can only be calculated for 2D envelopes')

    r = envelope['r']
    fluence = envelope['fluence']

    max_fluence = np.max(fluence)

    return r[::-1][np.argmax(fluence[::-1] > threshold * max_fluence)]


def apply_radial_delay(envelope: ScalarFieldEnvelope, tau_delay: np.array | pint.Quantity) -> ScalarFieldEnvelope:
    """Add a radial delay to the pulse.

    Parameters
    ----------
    envelope : ScalarFieldEnvelope
        the pulse to be modified
    tau_delay : np.array | pint.Quantity
        the radial delay as a function of radius. Should have the same shape as the envelope.r axis.

    Returns
    -------
    ScalarFieldEnvelope
        the pulse with the added radial delay
    """
    if isinstance(tau_delay, pint.Quantity):
        tau_delay = tau_delay.m_as('s')

    spectral_phase = np.exp(1j * (envelope.omega[:, np.newaxis] - envelope.omega0) * tau_delay)
    return apply_spectral_multiplier(envelope, spectral_phase)


def apply_radial_GDD(envelope: ScalarFieldEnvelope, radial_GDD: np.array | pint.Quantity) -> ScalarFieldEnvelope:
    """Add a radial GDD to the pulse.

    Parameters
    ----------
    envelope : ScalarFieldEnvelope
        the pulse to be modified
    radial_GDD : np.array | pint.Quantity
        the radial GDD as a function of radius. Should have the same shape as the envelope.r axis.

    Returns
    -------
    ScalarFieldEnvelope
        the pulse with the added radial GDD
    """
    if isinstance(radial_GDD, pint.Quantity):
        radial_GDD = radial_GDD.m_as('s^2')

    spectral_phase = np.exp(0.5j * (envelope.omega[:, np.newaxis] - envelope.omega0) ** 2 * radial_GDD)
    return apply_spectral_multiplier(envelope, spectral_phase)
