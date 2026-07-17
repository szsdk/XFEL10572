"""JobHelper jobs for reconstruction stages."""

from job_helper import JobArgBase

from spb_pipeline.config import load_config


class NeoEMC2DJob(JobArgBase):
    runs: list[int]
    config_file: str
    num_classes: int = 16
    num_iterations: int = 5
    seed: int = 333
    beta_start: float = 0.10
    beta_multiplier: float = 1.10
    beta_interval: int = 8
    result_label: str | None = None

    def run(self) -> None:
        from .neoemc_2d import reconstruct

        reconstruct(
            load_config(self.config_file), self.runs,
            self.num_classes, self.num_iterations, self.seed,
            self.beta_start, self.beta_multiplier, self.beta_interval, self.result_label,
        )
