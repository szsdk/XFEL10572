"""JobHelper definitions for VDS metadata production."""

from job_helper import JobArgBase

from spb_pipeline.config import load_config


class VDSMetadataJob(JobArgBase):
    """Build one run's VDS metadata Parquet file."""

    run_number: int
    config_file: str
    force: bool = False

    def run(self) -> None:
        from .vds_metadata import write_run

        write_run(load_config(self.config_file), self.run_number, self.force)
