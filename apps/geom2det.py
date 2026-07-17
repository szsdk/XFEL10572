import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    import emcfile as ef
    import matplotlib.pylab as plt

    return ef, np, plt


@app.cell
def _():
    from extra_geom import AGIPD_1MGeometry

    return (AGIPD_1MGeometry,)


@app.cell
def _(AGIPD_1MGeometry):
    geom = AGIPD_1MGeometry.from_crystfel_geom("/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/tmp/agipd_from_motor_260626.geom")
    return (geom,)


@app.cell
def _(ef, np):
    def compute_polarization(
        polarization: str, polx: float, poly: float, norm: float
    ) -> float:
        """Returns polarization given pixel coordinates and type

        Parameters
        ----------
            polarization: Can be 'x', 'y' or 'none'
            polx, poly: x and y coordinates of pixel
            norm: Distance of pixel from interaction point

        Returns
        -------
            float
        """
        if polarization.lower() == "x":
            return 1.0 - (polx**2) / (norm**2)
        elif polarization.lower() == "y":
            return 1.0 - (poly**2) / (norm**2)
        elif polarization.lower() == "none":
            return 1.0 - (polx**2 + poly**2) / (2 * norm**2)
        raise Exception("Please set the polarization direction as x, y or none!")

    def geom2det(
        geom, detd, polarization="x", photon_energy=None
    ) -> ef.Detector:
        """
        sak_spi extra_geom LPD_1MGeometry from_crystfel_geom input.geom @ geom2det _ - write output.h5
        """
        #detd = geom.metadata["crystfel"]["clen"]
        pixsize = geom.pixel_size

        min_angle = np.arctan(pixsize / detd)
        qmin = 2.0 * np.sin(0.5 * min_angle)
        ewald_rad = detd / pixsize
        if photon_energy is None:
            wavelength = 12398.419 / geom.metadata["crystfel"]["photon_energy"]
        else:
            wavelength = 12398.419 / photon_energy
        print(wavelength, "A")
        q_sep = qmin / wavelength * (detd / ewald_rad / pixsize)

        print("Getting pixel positions")
        ps = geom.get_pixel_positions().reshape(-1, 3)
        x = ps[:, 0]
        y = ps[:, 1]
        z = detd
        norm = np.sqrt(x * x + y * y + z * z)

        qscaling = 1.0 / wavelength / q_sep
        qx = x * qscaling / norm
        qy = y * qscaling / norm
        qz = qscaling * (z / norm - 1.0)

        corr = detd * (pixsize * pixsize) / np.power(norm, 3.0)
        print("Computing polarization")
        corr *= compute_polarization(polarization, x, y, norm)
        radius = np.sqrt(x * x + y * y)
        rmax = min(np.abs(x.max()), np.abs(x.min()), np.abs(y.max()), np.abs(y.min()))
        raw_mask = np.zeros(corr.shape, dtype="u1")
        raw_mask[radius > rmax] = ef.PixelType.CORNER
        return ef.detector(
            coor=np.array([qx, qy, qz]).T,
            factor=corr,
            mask=raw_mask,
            detd=detd / pixsize,
            ewald_rad=ewald_rad,
            norm_flag=False,
            check_consistency=False,
        )

    return (geom2det,)


@app.cell
def _(geom, geom2det):
    det = geom2det(geom, 1.7, photon_energy=6_000)
    return (det,)


@app.cell
def _(geom):
    geom.metadata
    return


@app.cell
def _(det, ef):
    detr = ef.det_render(det)
    return (detr,)


@app.cell
def _(det, detr, plt):
    plt.figure(dpi=300)
    plt.imshow(detr.render(det.coor[:, 0]))
    return


@app.cell
def _(det, np):
    np.linalg.norm(det.coor, axis=1).max()
    return


@app.cell
def _(det):
    det.ewald_rad
    return


if __name__ == "__main__":
    app.run()
