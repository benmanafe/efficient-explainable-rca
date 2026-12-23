from pathlib import Path


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def get_query_path(dataset_root: str | Path, cloudbed: str) -> Path:
    return Path(dataset_root) / cloudbed / "query.csv"


def get_record_path(dataset_root: str | Path, cloudbed: str) -> Path:
    return Path(dataset_root) / cloudbed / "record.csv"


def get_telemetry_path(dataset_root: str | Path, cloudbed: str,
                       date_folder: str, data_type: str, file_name: str) -> Path:
    return Path(dataset_root) / cloudbed / "telemetry" / date_folder / data_type / file_name


def verify_file(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0
