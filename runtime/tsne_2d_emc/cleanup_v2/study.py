"""Resolve a named refit and its comparison dataset."""

import os

from prepare import ROOT as V2

STUDY = os.environ.get("XFEL10572_STUDY", "v2")
ROOT, BASELINE, JOB_PREFIX = {
    "v2": (V2, V2.with_name("expanded-r40-400"), "c148"),
    "reject388": (V2.with_name("cleanup-v2-reject388-r40-400"), V2, "c151"),
}[STUDY]
