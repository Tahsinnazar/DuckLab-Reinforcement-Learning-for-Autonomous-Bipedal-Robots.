from dataclasses import dataclass
@dataclass(frozen=True)
class Config:
    sitting_duration: float = .25
    standing_duration: float = 2.0
    bonuses: tuple = (1., 2., 3., 4.)
CONFIG = Config()
