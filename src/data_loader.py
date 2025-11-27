from pathlib import Path
from typing import Optional

import pandas as pd

from .data_catalog import DataCatalog


class DataLoader:
    """
    Handles locating and loading the raw CSV into a pandas DataFrame.
    """

    def __init__(self, catalog: Optional[DataCatalog] = None) -> None:
        self.catalog = catalog or DataCatalog()

    def load(self, dataset_path: Path | str | None = None) -> pd.DataFrame:
        """
        Load the specified CSV, or default to the latest dataset in the catalog.
        """
        path: Optional[Path]
        if dataset_path is None:
            path = self.catalog.latest()
            if path is None:
                raise FileNotFoundError("No datasets found in the data directory.")
        else:
            path = Path(dataset_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        read_kwargs = {"header": 0}
        if self._has_section_header(path):
            read_kwargs["header"] = 1
        return pd.read_csv(path, **read_kwargs)

    @staticmethod
    def _has_section_header(path: Path) -> bool:
        """
        Detects the leading descriptive header row (e.g., 'GROUP STATS,...').
        """
        first_line = path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
        return "GROUP STATS" in first_line.upper()
