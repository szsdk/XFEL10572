from copy import deepcopy
from functools import partial
from pathlib import Path

import cupy as cp
import emcfile as ef
import neoemc as ne
import neoemc.cuda as nc
import neoemc.cuda.model as nm
import neoemc.simulation as sim
import numpy as np
import polars as pl

from . import LogLikeliArgs, logger


def initialize_data(data):
    for _, det in data:
        ef.get_2ddet(det, inplace=True)

    env = ne.misc.DotDict()
    env.data_h = data
    env.data = nc.to_cuda(data)
    # env.res_stg = ne.rescaling_fluence(data)
    env.para = ne.misc.DotDict()
    env.para.update_res = True
    # env.para.reset_res_ratio = 0.
    # env.para.beta_imporve = 2
    env.res_updater_type = nm.UpdateRescalingFactor
    # env.data_lpd = ne.photon_dataset.get_expand_dataset(env.data)
    env.data_lpd = env.data
    # env.photon_counts = [cp.array(d.patterns.sum(axis=1)) for d in data]
    env.photon_counts = [d.patterns.sum(axis=1) for d in data]
    env.latent = [ne.inplane_quats(367)]  # prime number close to 360

    return env


def loglikeli(env, m):
    # m = models[0]
    m0 = m.copy()
    det = env.data_h[0].detector
    m0[np.isnan(m0)] = 0
    env.res_stg = ne.rescaling_fluence(
        [pc / ne.dd_aaverage(m0, det) for pc in env.photon_counts],
    )
    m = [nm.Poisson(m, env.res_stg, beta=1, store_weight=False)]
    ne.gen_lpd(m, 0, env)
    # ll: log likelihood
    ll = env.lpd.sum_prob.data + env.photon_counts[0] * np.log(env.res_stg.factors.data)
    del env.lpd
    return ll


def top_n(df, n):
    return (
        df.group_by("hit_id")
        .agg(pl.all().top_k_by("loglikeli", n))
        .explode("model_id", "loglikeli")
    )


def run(a: LogLikeliArgs):
    det = ef.detector(a.detector_fn)

    dn = deepcopy(det)
    dn.mask[(np.linalg.norm(dn.coor, axis=1) < 15) & (dn.mask == 0)] = 2
    dn.mask[(np.linalg.norm(dn.coor, axis=1) > 250)] = 2
    pidx = dn.mask == 0
    dn = dn[pidx]
    pn = a.pattern_fn.data(pidx)
    logger.info(pn)
    logger.info(dn)
    hit_ids = a.pattern_fn.patterns.hit_ids()
    env = initialize_data(ne.dataset([(pn, dn)]))

    ans = {
        "hit_id": [],
        "model_id": [],
        "loglikeli": [],
    }
    # for mi, m in zip(models["model_id"], models["model"].to_numpy()):
    for mi, m in a.iter_model():
        ll = loglikeli(env, m)
        logger.info(f"calculated log likelihood for model {mi}")
        ans["hit_id"].append(hit_ids)
        ans["model_id"].append(np.full_like(hit_ids, mi, dtype=np.uint32))
        ans["loglikeli"].append(ll)

    for k, v in ans.items():
        ans[k] = np.concatenate(v)
    result = pl.DataFrame(ans).sort(pl.col.hit_id)
    if a.top_k is not None:
        result = top_n(result, a.top_k)
    result.write_parquet(a.output_fn, compression="zstd", compression_level=9)
