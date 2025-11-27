from pathlib import Path
from typing import List, Optional


class DataCatalog:
    """
    Simple registry for datasets in the data/ folder. It keeps the path
    handling in one place so notebooks can stay lean.
    """

    def __init__(self, data_dir: Path | str = None) -> None:
        base_dir = Path(data_dir) if data_dir else Path(__file__).resolve().parent.parent / "data"
        self.data_dir = base_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def list_datasets(self) -> List[Path]:
        """
        Return all CSV datasets sorted by modified time (newest last).
        """
        datasets = sorted(self.data_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime)
        return datasets

    def latest(self) -> Optional[Path]:
        """
        Grab the newest CSV dataset if one exists.
        """
        datasets = self.list_datasets()
        return datasets[-1] if datasets else None

    def resolve(self, name: str) -> Path:
        """
        Build a full path inside the data directory.
        """
        return self.data_dir / name
