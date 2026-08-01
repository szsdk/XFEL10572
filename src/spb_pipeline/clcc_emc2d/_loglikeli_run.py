from copy import deepcopy

import emcfile as ef
import neoemc as ne
import neoemc.cuda as nc
import neoemc.cuda.model as nm
import numpy as np
import polars as pl

from . import (
    LogLikeliArgs,
    convert_detectors_to_2d,
    detector_pixel_selection,
    logger,
)
from .likelihood_metadata import summarize_orientation_likelihood


def initialize_data(data, pixel_space, inplane_rotations):
    convert_detectors_to_2d(data, pixel_space)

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
    env.latent = [ne.inplane_quats(inplane_rotations)]

    return env


def loglikeli(env, m, beta):
    # m = models[0]
    m0 = m.copy()
    det = env.data_h[0].detector
    m0[np.isnan(m0)] = 0
    env.res_stg = ne.rescaling_fluence(
        [pc / ne.dd_aaverage(m0, det) for pc in env.photon_counts],
    )
    m = [nm.Poisson(m, env.res_stg, beta=beta, store_weight=False)]
    ne.gen_lpd(m, 0, env)
    photon_count = np.asarray(env.photon_counts[0])
    fluence_scale = np.asarray(env.res_stg.factors.data)
    # NeoEMC stores the per-frame best sampled orientation on the underlying
    # single-model distribution.  MultipleSparseDistribution.__getitem__ does
    # not copy max_prob, so read it directly before deleting env.lpd.
    max_orientation = env.lpd.dists_[0].max_prob.data.copy()
    ll = env.lpd.sum_prob.data + photon_count * np.log(fluence_scale)
    diagnostics = summarize_orientation_likelihood(
        ll,
        max_orientation,
        fluence_scale,
        photon_count,
        len(env.latent[0]),
    )
    diagnostics["likelihood_beta"] = np.full(
        ll.shape, beta, dtype=np.result_type(ll.dtype, np.float32)
    )
    del env.lpd
    return diagnostics


def top_n(df, n):
    grouped = df.group_by("hit_id").agg(pl.all().top_k_by("loglikeli", n))
    return grouped.explode(
        [column for column in grouped.columns if column != "hit_id"]
    )


def run(a: LogLikeliArgs):
    det = ef.detector(a.detector_fn)

    dn = deepcopy(det)
    pidx = detector_pixel_selection(
        dn,
        a.minimum_detector_radius,
        a.maximum_detector_radius,
    )
    dn = dn[pidx]
    pn = a.pattern_fn.data(pidx)
    logger.info(pn)
    logger.info(dn)
    hit_ids = a.pattern_fn.patterns.hit_ids()
    env = initialize_data(
        ne.dataset([(pn, dn)]),
        a.pixel_space,
        a.inplane_rotations,
    )

    ans = {"hit_id": [], "model_id": []}
    # for mi, m in zip(models["model_id"], models["model"].to_numpy()):
    for mi, m in a.iter_model():
        diagnostics = loglikeli(env, m, a.beta)
        logger.info(f"calculated log likelihood for model {mi}")
        ans["hit_id"].append(hit_ids)
        ans["model_id"].append(np.full_like(hit_ids, mi, dtype=np.uint32))
        for name, values in diagnostics.items():
            ans.setdefault(name, []).append(values)

    for k, v in ans.items():
        ans[k] = np.concatenate(v)
    result = pl.DataFrame(ans).sort(pl.col.hit_id)
    if a.top_k is not None:
        result = top_n(result, a.top_k)
    result.write_parquet(
        a.output_fn,
        compression="zstd",
        compression_level=a.parquet_compression_level,
    )
