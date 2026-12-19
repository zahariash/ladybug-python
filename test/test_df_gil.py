from __future__ import annotations

import threading
import time

import pytest
from conftest import (
    EXPORT_QUERY,
    EXPORT_SIDE,
    _using_capi_backend,
    start_conversion_and_wait_until_in_use,
)
from type_aliases import ConnDB

# The scalar types read without the GIL (not SERIAL or JSON, which need a table or an
# extension), with a NULL row.
ALL_TYPES = """UNWIND [1, NULL, 3] AS x
WITH x, CASE WHEN x IS NULL THEN NULL ELSE cast(x, 'STRING') END AS s
WITH x, s, CASE WHEN s IS NULL THEN NULL ELSE '2020-01-0' + s END AS d,
  CASE WHEN s IS NULL THEN NULL ELSE '2020-01-0' + s + ' 10:00:00' END AS t,
  CASE WHEN s IS NULL THEN NULL ELSE '2020-01-0' + s + ' 10:00:00+02:00' END AS tz,
  CASE WHEN s IS NULL THEN NULL ELSE s + ' days' END AS i,
  CASE WHEN s IS NULL THEN NULL ELSE 'v' + s + 'ü' END AS str
RETURN x > 1 AS b, cast(x, 'INT8') AS i8, cast(x, 'INT16') AS i16, cast(x, 'INT32') AS i32,
  x AS i64, cast(x, 'UINT8') AS u8, cast(x, 'UINT16') AS u16, cast(x, 'UINT32') AS u32,
  cast(x, 'UINT64') AS u64, cast(x, 'INT128') AS i128, cast(x, 'FLOAT') AS f32,
  cast(x, 'DOUBLE') AS f64, cast(d, 'DATE') AS date, cast(t, 'TIMESTAMP') AS ts,
  cast(t, 'TIMESTAMP_NS') AS ts_ns, cast(t, 'TIMESTAMP_MS') AS ts_ms,
  cast(t, 'TIMESTAMP_SEC') AS ts_sec, cast(tz, 'TIMESTAMP_TZ') AS ts_tz,
  cast(i, 'INTERVAL') AS iv, str"""

# About 83 MB of strings as the converter counts them: six batches, with NULLs and
# empty strings, and a column with no characters at all.
LONG_STRINGS = """UNWIND range(1, 300000) AS x
RETURN x, CASE WHEN x % 7 = 0 THEN NULL ELSE lpad(cast(x, 'STRING'), 100, 'é') END AS s,
  CASE WHEN x % 5 = 0 THEN NULL WHEN x % 3 = 0 THEN '' ELSE cast(x, 'STRING') END AS t,
  CASE WHEN x % 2 = 0 THEN NULL ELSE '' END AS u"""


STRINGS = "UNWIND range(1, 2000000) AS x RETURN cast(x, 'STRING') AS s"


# Numbers hand the GIL back once; strings take it at each batch and while the DataFrame
# is built, so their bound is looser.
@pytest.mark.parametrize(
    ("query", "rows", "share"),
    [(EXPORT_QUERY, EXPORT_SIDE * EXPORT_SIDE, 10), (STRINGS, 2_000_000, 3)],
    ids=["numbers", "strings"],
)
def test_df_export_lets_other_threads_run(
    conn_db_in_mem: ConnDB, query: str, rows: int, share: int
) -> None:
    # For numbers, a guard on the C-API backend, whose ctypes calls already release the GIL.
    if query == STRINGS and _using_capi_backend():
        pytest.skip("the C-API backend maps string columns in Python, holding the GIL")
    conn, _ = conn_db_in_mem
    # The first conversion imports pandas, which would count as time other threads ran.
    conn.execute("RETURN 1").get_as_df()
    result = conn.execute(query)
    frames = []
    worker = threading.Thread(target=lambda: frames.append(result.get_as_df()))
    longest_stall = 0.0
    started = previous = time.monotonic()
    worker.start()
    while worker.is_alive():
        time.sleep(0.001)
        now = time.monotonic()
        longest_stall = max(longest_stall, now - previous)
        previous = now
    worker.join()
    elapsed = time.monotonic() - started
    assert len(frames[0]) == rows
    assert longest_stall < elapsed / share, (longest_stall, elapsed)


EMPTY = "UNWIND range(1, 0) AS x RETURN x, cast(x, 'STRING') AS s"


@pytest.mark.parametrize(
    "query",
    [ALL_TYPES, LONG_STRINGS, EMPTY],
    ids=["all_types", "long_strings", "empty"],
)
def test_df_export_matches_the_nested_value_path(
    conn_db_in_mem: ConnDB, query: str
) -> None:
    # A guard: on main both queries take the same path.
    if _using_capi_backend():
        pytest.skip("compares the two conversion paths of the pybind result")
    conn, _ = conn_db_in_mem
    frame = conn.execute(query).get_as_df()
    # A list column sends the whole result through the path that holds the GIL.
    with_list = conn.execute(query + ", [1] AS l").get_as_df()
    assert frame.equals(with_list.drop(columns=["l"]))


def test_df_export_refuses_other_threads_and_survives_close(
    conn_db_in_mem: ConnDB,
) -> None:
    if _using_capi_backend():
        pytest.skip("the in-use check is in the pybind result")
    conn, _ = conn_db_in_mem
    conn.execute("RETURN 1").get_as_df()
    result = conn.execute(EXPORT_QUERY)
    worker, out = start_conversion_and_wait_until_in_use(result, "get_as_df")
    result.close()
    conn.close()
    assert worker.is_alive(), "the conversion ended before the result was closed"
    worker.join()
    assert len(out[0]) == EXPORT_SIDE * EXPORT_SIDE
