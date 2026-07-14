"""JobHelper job definitions for reproducible VDS production."""

from __future__ import annotations

from job_helper import JobArgBase
from spb_pipeline.config import load_config


class VDSJob(JobArgBase):
    """Build and validate one processed-data VDS file."""

    run_number: int
    config_file: str
    source: str = "proc"
    force: bool = False

    def run(self) -> None:
        from .generate import generate
        from .validate import validate

        config = load_config(self.config_file)
        output = generate(config, self.run_number, self.source, self.force)
        validate(output, config.detector_file)
