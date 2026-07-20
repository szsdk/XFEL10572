import time
from copy import deepcopy
from functools import partial

import cupy as cp
import emcfile as ef
import neoemc as ne
import neoemc.cuda as nc
import neoemc.cuda.model as nm
import numpy as np
import polars as pl
from mpi4py import MPI

from . import (
    EMC2DArgs,
    convert_detectors_to_2d,
    detector_pixel_selection,
    logger,
)


def initialize_data(data, pixel_space):
    convert_detectors_to_2d(data, pixel_space)

    env = ne.misc.DotDict()
    env.data_h = data
    env.data = nc.to_cuda(data)
    env.res_stg = ne.rescaling_fluence(data)
    env.para = ne.misc.DotDict()
    env.para.update_res = True
    # print("WARNING: update_res is not updating !!!")
    # env.para.update_res = False
    env.para.reset_res_ratio = 0.2
    env.para.beta_imporve = 2
    env.res_updater_type = nm.UpdateRescalingFactor
    env.data_lpd = ne.photon_dataset.get_expand_dataset(env.data)
    env.photon_counts = [cp.array(d.patterns.sum(axis=1)) for d in data]

    return env


def compress_model(models, idx, env: ne.misc.DotDict, compressor) -> dict:
    logs = {
        "name": "compress model",
        "iteration": idx,
    }

    logs["update rescaling"] = env.para.update_res
    if env.para.update_res:
        res_updater = env.res_updater_type(env.photon_counts)
    else:
        res_updater = None

    t0 = time.time()
    for m, cnd, tt, rotw in zip(models, env.lpd, env.tomo_total, env.latent):
        compress = compressor(
            m.inten_.shape, res_updater=res_updater, normalize_first=True
        )
        compress.compress_slices(
            cnd,
            env.data,
            env.res_stg,
            rotw,
            tomo_total=tt,
        )
        m.inten_, weight = compress.get_new_inten(sym_type=m.para.sym_type)
        if m.para.store_weight:
            m.weight_ = weight

    logs["time"] = time.time() - t0
    if env.para.update_res:
        env.res_stg.update(res_updater.update(mean1=True))
    return logs


def reconstruction(
    a, models, env, num_iter, communite_iter: int = 5, num_single: int = 1
):
    comm = MPI.COMM_WORLD
    for i in range(num_iter):
        t0 = time.time()
        # env.latent = [ne.inplane_quats(360 + i * 2)] * len(models)
        env.latent = [ne.inplane_quats(260 + i * 2)] * (len(models) - num_single) + [
            ne.inplane_quats(1)
        ] * num_single
        if i % 6 == 4:
            logger.debug(ne.improve_beta(models, i, env))

        logger.debug(ne.gen_lpd(models, i, env))
        # normalize_lpd(env.lpd)
        logger.debug(
            compress_model(models, i, env, partial(nm.compressor, merger="rotate"))
        )
        for m in models[:-num_single]:
            nin = m.inten_
            if np.median(nin, axis=0).max() > np.median(nin, axis=1).max():
                nin = nin.T
            m.inten_ = (nin + nin[::-1]) / 2
        if i < communite_iter:
            new_intens = []
            ms = models[:-num_single]
            for mi, m in enumerate(ms):
                ma = ms[(mi - 1) % len(ms)].inten_
                mb = ms[(mi + 1) % len(ms)].inten_
                wa = ms[(mi - 1) % len(ms)].weight_.sum()
                w = ms[mi].weight_.sum()
                wb = ms[(mi + 1) % len(ms)].weight_.sum()
                new_intens.append(
                    (ma * wa + w * m.inten_ + wb * mb) / (wa + 8 * w + wb)
                )
            for m, nin in zip(ms, new_intens):
                m.inten_ = nin

        if comm.rank == 0:
            logger.info(f"{i}: {time.time() - t0:.4f} s")
        if i % 10 == 9:
            write(a, models)


def write(a, models):
    pl.DataFrame(
        {
            "model_id": np.array(a.models, dtype=np.uint32),
            "model": np.array([m.inten_ for m in models], dtype=np.float32),
        }
    ).write_parquet(a.output_fn)


def initialize_models(env, den_size, num_model):
    return [
        nm.Poisson(
            np.random.rand(*[den_size] * 2) * 0.1 + 10,
            env.res_stg,
            beta=0.001,
            store_weight=True,
        )
        for _ in range(num_model)
    ]


def run(a: EMC2DArgs):
    np.random.seed(a.seed)
    det = ef.detector(a.detector_fn)

    dn = deepcopy(det)
    pidx = detector_pixel_selection(
        dn,
        a.minimum_detector_radius,
        a.maximum_detector_radius,
    )
    dn = dn[pidx]
    # pn = pn[:, pidx]
    pn = a.pattern_fn.data(pidx)
    logger.info(pn)
    logger.info(dn)

    env = initialize_data(ne.dataset([(pn, dn)]), a.pixel_space)
    models = initialize_models(env, env.data_h[0].detector.den_size, len(a.models))
    reconstruction(a, models, env, a.num_iterations, num_single=a.num_single)
    write(a, models)
