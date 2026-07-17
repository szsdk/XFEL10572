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


class ThroughHitsJob(JobArgBase):
    """Compatibility job for metadata and REDU-flagged EMC production."""

    run_number: int
    config_file: str
    force: bool = False

    def run(self) -> None:
        from pathlib import Path
        from .through_hits import run_pipeline

        run_pipeline(Path(self.config_file), self.run_number, self.force)


class SaveHitsJob(JobArgBase):
    """Export one run's REDU-flagged frames to full and bin4 EMC files."""

    run_number: int
    config_file: str
    force: bool = False
    workers: int | None = None

    def run(self) -> None:
        from .save_hits import export_run

        export_run(
            load_config(self.config_file),
            self.run_number,
            force=self.force,
            workers=self.workers,
        )
