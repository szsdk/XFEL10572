import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import emcfile as ef

    return (ef,)


@app.cell
def _():
    import matplotlib.pylab as plt

    return (plt,)


@app.cell
def _(ef):
    inten = ef.read_array("/gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/neoemc_3d/pattern_55634_bin4_3d_fluence_beta00001_q4to11_grid255_r80_400_i80/reconstruction.h5::intensity")
    return (inten,)


@app.cell
def _(inten, plt):
    plt.imshow(inten[:, :, inten.shape[0]//2]**0.2, vmax=1)
    return


@app.cell
def _(inten, plt):
    plt.imshow(inten[:, inten.shape[0]//2, :]**0.2, vmax=1)
    return


@app.cell
def _(inten, plt):
    plt.imshow(inten[inten.shape[0]//2, :]**0.2, vmax=1)
    return


@app.cell
def _():
    from skimage.measure import marching_cubes
    import trimesh

    return marching_cubes, trimesh


@app.cell
def _(inten, np):
    # Match the fifth-root contrast used by the orthogonal slice plots.  A
    # factor-two spatial reduction keeps surface extraction and rendering
    # responsive for the 255^3 reconstruction.
    contour_stride = 2
    contour_volume = np.nan_to_num(
        np.asarray(inten, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    contour_volume = np.power(np.clip(contour_volume, 0.0, None), 0.2)
    contour_volume = contour_volume[::contour_stride, ::contour_stride, ::contour_stride]
    return contour_stride, contour_volume


@app.cell
def _(contour_stride, contour_volume, marching_cubes, np, trimesh):
    contour_peak = float(contour_volume.max())
    contour_levels = contour_peak * np.array([0.30, 0.42, 0.55])
    contour_colors = (
        (76, 201, 240, 45),
        (249, 199, 79, 85),
        (249, 65, 68, 170),
    )
    contour_center = (np.asarray(contour_volume.shape) - 1) * contour_stride / 2
    _contour_meshes = []

    for contour_level, contour_color in zip(
        contour_levels, contour_colors, strict=True
    ):
        _vertices, _faces, _, _ = marching_cubes(
            contour_volume,
            level=float(contour_level),
            spacing=(contour_stride,) * 3,
            step_size=2,
            allow_degenerate=False,
        )
        _vertices -= contour_center
        _surface = trimesh.Trimesh(
            vertices=_vertices,
            faces=_faces,
            process=False,
        )
        _surface.visual.face_colors = contour_color
        _contour_meshes.append(_surface)

    contour_scene = trimesh.Scene(_contour_meshes)
    contour_scene.show()
    return


@app.cell
def _():
    from spb_pipeline.db import open_databases

    return (open_databases,)


@app.cell
def _():
    from spb_pipeline.config import DEFAULT_CONFIG, PipelineConfig, load_config

    return (load_config,)


@app.cell
def _(config, open_databases):
    _, _, bin4_database = open_databases(config)
    return (bin4_database,)


@app.cell
def _():
    import polars as pl

    return (pl,)


@app.cell
def _(pl):
    selections = pl.read_parquet("/gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/neoemc_3d/pattern_55634_bin4_3d_fluence_beta00001_q4to11_grid255_r80_400_i80/selection.parquet")
    return (selections,)


@app.cell
def _(bin4_database, selections):
    p = bin4_database.query(selections)
    return (p,)


@app.cell
def _(load_config):
    config = load_config("/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/XFEL10572/configs/current.toml")
    return (config,)


@app.cell
def _(config, ef):
    det = ef.detector(config.reconstruction_detector_file)
    return (det,)


@app.cell
def _(det, ef):
    detr = ef.det_render(det)
    return (detr,)


@app.cell
def _(p):
    img_s =  p.sum(0)
    return (img_s,)


@app.cell
def _(detr, img_s, plt):
    plt.imshow(detr.render( img_s ).data, vmax=1.e4)
    return


@app.cell
def _():
    import numpy as np

    return (np,)


@app.cell
def _(det, detr, np, plt):
    plt.imshow(detr.render(np.linalg.norm(det.coor, axis=1)>80).data)
    return


if __name__ == "__main__":
    app.run()
