from dataclasses import asdict, dataclass
from datetime import date, timedelta

MAX_TABLES = 50


@dataclass(frozen=True)
class GeneratorConfig:
    """Settings for one synthetic warehouse. Defaults are small enough for tests."""

    n_tables: int = 5
    n_days: int = 120
    start_date: date = date(2025, 1, 1)
    seed: int = 42
    country: str = "US"
    anomalies_per_table: float = 3.0
    # Anomalies start no earlier than this, so detectors have clean history to learn from.
    warmup_days: int = 28
    min_base_rows: int = 40
    max_base_rows: int = 400

    def __post_init__(self) -> None:
        if not 1 <= self.n_tables <= MAX_TABLES:
            raise ValueError(f"n_tables must be between 1 and {MAX_TABLES}")
        if self.n_days < self.warmup_days + 14:
            raise ValueError("n_days must be at least warmup_days + 14")
        if not 0 < self.min_base_rows <= self.max_base_rows:
            raise ValueError("need 0 < min_base_rows <= max_base_rows")
        if self.anomalies_per_table < 0:
            raise ValueError("anomalies_per_table must be >= 0")

    @property
    def end_date(self) -> date:
        return self.start_date + timedelta(days=self.n_days - 1)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["start_date"] = self.start_date.isoformat()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "GeneratorConfig":
        return cls(**{**d, "start_date": date.fromisoformat(d["start_date"])})


FULL_SCALE = GeneratorConfig(n_tables=50, n_days=365, min_base_rows=200, max_base_rows=2000)
