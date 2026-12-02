"""Measure photon, diffuse-background and projected Friedel statistics."""

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


class Quality:
    """Feature geometry for one detector, in the loader's ordered pixel basis."""

    def __init__(self, detector):
        self.exposure = detector.factor
        q = detector.coor
        radius = np.linalg.norm(q, axis=1)
        self.signal = radius <= 220
        self.analysis = radius <= 400
        self.background = radius >= 420
        self.fit = radius <= 240
        self.radial = np.digitize(radius, np.linspace(40, 220, 19)[1:-1])
        self.harmonic = np.exp(2j * np.arctan2(q[:, 1], q[:, 0]))
        self.harmonic_mean = np.average(
            self.harmonic[self.signal], weights=self.exposure[self.signal]
        )

        inner = np.flatnonzero(radius <= 180)
        distances, partners = cKDTree(q[inner, :2]).query(-q[inner, :2])
        local = np.arange(len(inner))
        paired = (distances <= 4.5) & (partners > local) & (partners[partners] == local)
        plus, minus = inner[paired], inner[partners[paired]]
        angle = np.arctan2(q[plus, 1], q[plus, 0]) % np.pi
        sector = np.minimum((angle / np.pi * 12).astype(int), 11)
        ring = np.digitize(radius[plus], [75, 110, 145])
        channel = ring * 12 + sector
        self.pos = self._sums(plus, channel, len(q), 48)
        self.neg = self._sums(minus, channel, len(q), 48)
        self.pos_exposure = self.exposure @ self.pos
        self.neg_exposure = self.exposure @ self.neg
        if not (len(plus) and self.signal.any() and self.background.any()):
            raise ValueError("Detector has insufficient quality-feature support")

    @staticmethod
    def _sums(pixels, channels, num_pixels, num_channels):
        return csr_matrix(
            (np.ones(len(pixels)), (pixels, channels)),
            shape=(num_pixels, num_channels),
        )

    def compute(self, counts, ids):
        def photons(pixels):
            return np.asarray(counts[:, pixels].sum(axis=1)).ravel()

        signal = photons(self.signal)
        bg = photons(self.background)
        fit = photons(self.fit)
        diffuse_rate = bg / self.exposure[self.background].sum()
        # Jeffreys half count keeps the ratio finite for empty outer annuli.
        sbr = (signal / self.exposure[self.signal].sum()) / (
            (bg + 0.5) / self.exposure[self.background].sum()
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            diffuse_fraction = diffuse_rate * self.exposure[self.fit].sum() / fit
            moment = (
                counts[:, self.signal] @ self.harmonic[self.signal]
            ) / signal - self.harmonic_mean
        p = (counts @ self.pos).toarray()
        m = (counts @ self.neg).toarray()
        total = p + m
        ratio = np.divide(
            self.pos_exposure, self.pos_exposure + self.neg_exposure,
            out=np.full(48, 0.5), where=(self.pos_exposure + self.neg_exposure) > 0,
        )
        delta = p - total * ratio
        variance = total * ratio * (1 - ratio)
        chi2 = np.sum(
            np.divide(delta**2, variance, out=np.zeros_like(delta), where=variance > 0),
            axis=1,
        )
        dof = np.count_nonzero(variance, axis=1)
        pair_photons = total.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            reduced = chi2 / dof
            asymmetry = 2 * np.abs(delta).sum(axis=1) / pair_photons

        pixels = np.flatnonzero(self.signal)
        matrix = self._sums(pixels, self.radial[pixels], counts.shape[1], 18)
        radial = (counts @ matrix).toarray()
        radial_exposure = self.exposure @ matrix
        log_rate = np.log((radial + 0.5) / radial_exposure)
        ringiness = np.sqrt(np.mean(np.diff(log_rate, n=2, axis=1)**2, axis=1))
        return pl.DataFrame({
            "frame_id": ids,
            "photons_r40_400": photons(self.analysis),
            "photons_r40_220": signal,
            "photons_r40_240": fit,
            "photons_r420_600": bg,
            "diffuse_per_exposure": diffuse_rate,
            "estimated_diffuse_fraction": diffuse_fraction,
            "signal_background_ratio": sbr,
            "anisotropy_m2": np.abs(moment),
            "anisotropy_azimuth_rad": np.angle(moment) / 2,
            "friedel_pair_photons": pair_photons,
            "friedel_populated_cells": dof,
            "friedel_reduced_pearson": reduced,
            "friedel_asymmetry": asymmetry,
            "radial_ringiness": ringiness,
        }).with_columns(pl.col(pl.Float32, pl.Float64).fill_nan(None))
