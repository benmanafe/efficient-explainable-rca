import re
from datetime import datetime, timezone, timedelta

TZ = timezone(timedelta(hours=8))
DATE_FOLDER_FORMAT = "%Y_%m_%d"
EPOCH_BY_DATE = {
    "2022-03-20": 1647705600,
    "2022-03-21": 1647792000,
    "2022-03-22": 1647878400,
}


def epoch_to_datetime(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=TZ).strftime("%Y-%m-%d %H:%M:%S")


def datetime_to_epoch(dt_str: str) -> int:
    naive = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")
    aware = naive.replace(tzinfo=TZ)
    return int(aware.timestamp())


def time_str_to_epoch(date: str, time_str: str) -> int:
    dt_str = f"{date} {time_str}:00"
    naive = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")
    aware = naive.replace(tzinfo=TZ)
    return int(aware.timestamp())


def epoch_to_date_str(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=TZ).strftime("%Y-%m-%d")


def get_date_folder(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, tz=TZ).strftime(DATE_FOLDER_FORMAT)


def get_date_folder_boundary(date_str: str) -> tuple[int, int]:
    start = EPOCH_BY_DATE.get(date_str)
    if start is None:
        dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=TZ)
        start = int(dt.timestamp())
    end = start + 86400
    return start, end


def is_trace_available(date_str: str, ts_end: int) -> bool:
    if date_str == "2022-03-20":
        return True
    trace_coverage_end = datetime_to_epoch("2022-03-21 08:00:00")
    return ts_end <= trace_coverage_end


def parse_window_from_instruction(instruction: str) -> tuple[str, int, int]:
    pattern = r"March (20|21), 2022, from (\d{2}:\d{2}) to (\d{2}:\d{2})"
    match = re.search(pattern, instruction)
    if not match:
        raise ValueError(f"Cannot parse time window from instruction:\n{instruction[:200]}")
    day = match.group(1)
    t_start_str = match.group(2)
    t_end_str = match.group(3)
    date_str = f"2022-03-{day}"
    window_start = time_str_to_epoch(date_str, t_start_str)
    window_end = time_str_to_epoch(date_str, t_end_str)
    return date_str, window_start, window_end


def expand_window(t_start: int, t_end: int, pre_minutes: int) -> tuple[int, int]:
    return t_start - pre_minutes * 60, t_end
