from dataclasses import dataclass


@dataclass
class Page:
    page: int | None
    text: str
