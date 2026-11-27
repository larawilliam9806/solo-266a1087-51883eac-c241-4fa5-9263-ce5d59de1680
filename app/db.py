"""SQLite 存储层（支持多进程共用同一个数据库文件）。

并发模型（WAL 模式）：
- 每个进程持有一个**写连接**（进程内加线程锁串行化），所有写事务一律
  ``BEGIN IMMEDIATE`` 先拿写锁；轮次比较、清单差异计算等判定全部在写事务
  内完成，因此两个进程并发上报时，后拿到锁的一方看到的是对方已提交的
  最新轮次/清单，低轮次上报会被原子地拒绝，不可能覆盖新表。
- 读操作走**每线程独立的只读连接**，与写连接分离：写事务尚未提交时，
  本进程的 ``/locate`` 也只能读到上一个已提交状态，且读不会被写阻塞。
- 一次定位涉及的全部 SELECT 在同一个读事务内执行，WAL 的快照隔离保证
  它们取自同一个已提交状态，期间别的进程提交换表/换清单不影响本次判定。
- 任何写失败都在同一事务内回滚，不会留下部分变更。
"""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Iterable, Iterator, NamedTuple

SCHEMA = """
CREATE TABLE IF NOT EXISTS switch_tables (
    switch_id    TEXT PRIMARY KEY,
    round        INTEGER NOT NULL,
    collected_at REAL    NOT NULL,   -- 轮询器采集时刻（epoch 秒）
    received_at  REAL    NOT NULL    -- 服务收到时刻（epoch 秒）
);

CREATE TABLE IF NOT EXISTS mac_entries (
    switch_id TEXT    NOT NULL,
    vlan      INTEGER NOT NULL,
    mac       TEXT    NOT NULL,      -- 归一化为 aa:bb:cc:dd:ee:ff
    port      TEXT    NOT NULL,
    PRIMARY KEY (switch_id, vlan, mac, port)
);
CREATE INDEX IF NOT EXISTS idx_mac_entries_lookup ON mac_entries (vlan, mac);

-- 当前互联口清单的元信息（单行表）
CREATE TABLE IF NOT EXISTS interconnect_state (
    id           INTEGER PRIMARY KEY CHECK (id = 1),
    version      INTEGER NOT NULL,
    effective_at REAL    NOT NULL    -- 当前清单生效时刻（epoch 秒）
);

-- 当前生效的互联口清单
CREATE TABLE IF NOT EXISTS interconnect_ports (
    switch_id TEXT NOT NULL,
    port      TEXT NOT NULL,
    PRIMARY KEY (switch_id, port)
);

-- 曾被移出清单、且至今不在清单内的口：只有清单生效后采集的表才能让它们入选
CREATE TABLE IF NOT EXISTS removed_interconnect_ports (
    switch_id  TEXT NOT NULL,
    port       TEXT NOT NULL,
    removed_at REAL NOT NULL,        -- 最近一次把它移出清单的清单生效时刻
    PRIMARY KEY (switch_id, port)
);
"""


class MacRecord(NamedTuple):
    vlan: int
    mac: str
    port: str


class Database:
    def __init__(self, path: str) -> None:
        self._path = path
        # 写连接：autocommit 模式，事务边界全部显式管理
        self._writer = self._connect(path)
        self._writer.executescript(SCHEMA)
        self._writer.execute(
            "INSERT OR IGNORE INTO interconnect_state (id, version, effective_at)"
            " VALUES (1, 0, 0.0)"
        )
        self._write_lock = threading.Lock()

        # 读连接：每线程一个，永不写库；与写连接分离从而只读已提交数据
        self._local = threading.local()
        self._readers: set[sqlite3.Connection] = set()
        self._readers_lock = threading.Lock()

    # ------------------------------------------------------------------
    # 连接管理
    # ------------------------------------------------------------------
    @staticmethod
    def _connect(path: str) -> sqlite3.Connection:
        # isolation_level=None：关掉隐式事务，BEGIN/COMMIT 全部显式控制
        conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _reader(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._connect(self._path)
            conn.execute("PRAGMA query_only=ON")
            self._local.conn = conn
            with self._readers_lock:
                self._readers.add(conn)
        return conn

    @contextmanager
    def _read_txn(self) -> Iterator[sqlite3.Connection]:
        """一个读事务 = 一个已提交快照；事务内多条 SELECT 看到同一状态。"""
        conn = self._reader()
        conn.execute("BEGIN")
        try:
            yield conn
        except Exception:
            conn.execute("ROLLBACK")
            raise
        else:
            conn.execute("COMMIT")

    def close(self) -> None:
        with self._write_lock:
            self._writer.close()
        with self._readers_lock:
            readers = list(self._readers)
            self._readers.clear()
        for conn in readers:
            conn.close()

    # ------------------------------------------------------------------
    # 换表：只接受更高轮次；轮次判定与整体替换在同一个写事务内
    # ------------------------------------------------------------------
    def replace_table(
        self,
        switch_id: str,
        round_no: int,
        collected_at: float,
        entries: Iterable[MacRecord],
    ) -> tuple[bool, int | None]:
        """返回 (是否换表, 该交换机当前生效轮次)。

        先 ``BEGIN IMMEDIATE`` 再读当前轮次：并发的另一个进程若已提交
        更高轮次，本事务一定读到新值并拒绝（返回实际当前轮次），
        不会用低轮次表覆盖新表。
        """
        rows = [(switch_id, e.vlan, e.mac, e.port) for e in entries]
        with self._write_lock:
            self._writer.execute("BEGIN IMMEDIATE")
            try:
                row = self._writer.execute(
                    "SELECT round FROM switch_tables WHERE switch_id = ?",
                    (switch_id,),
                ).fetchone()
                current = row["round"] if row else None
                if current is not None and round_no <= current:
                    # 轮次不够新：回滚释放写锁，旧表原样保留
                    self._writer.execute("ROLLBACK")
                    return False, current

                self._writer.execute(
                    "DELETE FROM mac_entries WHERE switch_id = ?", (switch_id,)
                )
                self._writer.executemany(
                    "INSERT OR IGNORE INTO mac_entries (switch_id, vlan, mac, port)"
                    " VALUES (?, ?, ?, ?)",
                    rows,
                )
                self._writer.execute(
                    "INSERT INTO switch_tables (switch_id, round, collected_at, received_at)"
                    " VALUES (?, ?, ?, ?)"
                    " ON CONFLICT(switch_id) DO UPDATE SET"
                    "   round = excluded.round,"
                    "   collected_at = excluded.collected_at,"
                    "   received_at = excluded.received_at",
                    (switch_id, round_no, collected_at, time.time()),
                )
                self._writer.execute("COMMIT")
            except Exception:
                self._writer.execute("ROLLBACK")
                raise
        return True, round_no

    # ------------------------------------------------------------------
    # 互联口清单整批替换；失败回滚保留旧清单
    # ------------------------------------------------------------------
    def replace_interconnect(
        self, ports: Iterable[tuple[str, str]]
    ) -> tuple[int, float]:
        """返回 (新版本号, 生效时刻)。

        旧清单在拿到写锁后的事务内读取，即"实际被换下的清单"——
        并发期间别的进程先提交的清单变更对本事务可见，本次移出的口
        按真实差异识别。
        """
        now = time.time()
        new = set(ports)
        with self._write_lock:
            self._writer.execute("BEGIN IMMEDIATE")
            try:
                old = {
                    (r["switch_id"], r["port"])
                    for r in self._writer.execute(
                        "SELECT switch_id, port FROM interconnect_ports"
                    )
                }
                removed = old - new

                self._writer.execute("DELETE FROM interconnect_ports")
                self._writer.executemany(
                    "INSERT INTO interconnect_ports (switch_id, port)"
                    " VALUES (?, ?)",
                    sorted(new),
                )
                # 重新入清单的口不再是"被移出"状态
                self._writer.executemany(
                    "DELETE FROM removed_interconnect_ports"
                    " WHERE switch_id = ? AND port = ?",
                    sorted(new),
                )
                # 本次被移出的口：记录本次清单生效时刻；
                # 之前已移出且仍不在清单内的口保留原 removed_at
                self._writer.executemany(
                    "INSERT INTO removed_interconnect_ports"
                    " (switch_id, port, removed_at)"
                    " VALUES (?, ?, ?)"
                    " ON CONFLICT(switch_id, port)"
                    " DO UPDATE SET removed_at = excluded.removed_at",
                    [(sw, p, now) for sw, p in sorted(removed)],
                )
                self._writer.execute(
                    "UPDATE interconnect_state"
                    " SET version = version + 1, effective_at = ? WHERE id = 1",
                    (now,),
                )
                version = self._writer.execute(
                    "SELECT version FROM interconnect_state WHERE id = 1"
                ).fetchone()["version"]
                self._writer.execute("COMMIT")
            except Exception:
                self._writer.execute("ROLLBACK")
                raise
        return version, now

    # ------------------------------------------------------------------
    # 定位：同一已提交快照，只看目标 VLAN+MAC 的学习记录
    # ------------------------------------------------------------------
    def locate(
        self, vlan: int, mac: str, ttl: float
    ) -> tuple[float, list[tuple[str, str]]]:
        """返回 (判定时刻, 候选接入口列表[(switch_id, port), ...])。"""
        now = time.time()
        cutoff = now - ttl
        # 三条 SELECT 同处一个读事务：MAC 表与互联口状态必然取自同一已提交状态
        with self._read_txn() as conn:
            rows = conn.execute(
                "SELECT e.switch_id AS sw, e.port AS port, t.collected_at AS ca"
                " FROM mac_entries e"
                " JOIN switch_tables t ON t.switch_id = e.switch_id"
                " WHERE e.vlan = ? AND e.mac = ? AND t.collected_at >= ?",
                (vlan, mac, cutoff),
            ).fetchall()
            interconnect = {
                (r["switch_id"], r["port"])
                for r in conn.execute(
                    "SELECT switch_id, port FROM interconnect_ports"
                )
            }
            removed = {
                (r["switch_id"], r["port"]): r["removed_at"]
                for r in conn.execute(
                    "SELECT switch_id, port, removed_at"
                    " FROM removed_interconnect_ports"
                )
            }
        candidates: set[tuple[str, str]] = set()
        for r in rows:
            key = (r["sw"], r["port"])
            if key in interconnect:
                continue  # 互联口不算接入口
            removed_at = removed.get(key)
            if removed_at is not None and r["ca"] < removed_at:
                continue  # 被移出清单的口：清单生效前采集的记录不算
            candidates.add(key)
        return now, sorted(candidates)

    # ------------------------------------------------------------------
    # 状态查询（运维辅助）
    # ------------------------------------------------------------------
    def list_tables(self, ttl: float) -> list[dict]:
        now = time.time()
        with self._read_txn() as conn:
            rows = conn.execute(
                "SELECT t.switch_id, t.round, t.collected_at, t.received_at,"
                "       COUNT(e.rowid) AS entries"
                " FROM switch_tables t"
                " LEFT JOIN mac_entries e ON e.switch_id = t.switch_id"
                " GROUP BY t.switch_id ORDER BY t.switch_id"
            ).fetchall()
        return [
            {
                "switch_id": r["switch_id"],
                "round": r["round"],
                "collected_at": r["collected_at"],
                "received_at": r["received_at"],
                "age_seconds": round(now - r["collected_at"], 3),
                "valid": now - r["collected_at"] <= ttl,
                "entries": r["entries"],
            }
            for r in rows
        ]

    def get_interconnect(self) -> dict:
        with self._read_txn() as conn:
            state = conn.execute(
                "SELECT version, effective_at FROM interconnect_state WHERE id = 1"
            ).fetchone()
            ports = conn.execute(
                "SELECT switch_id, port FROM interconnect_ports"
                " ORDER BY switch_id, port"
            ).fetchall()
            removed = conn.execute(
                "SELECT switch_id, port, removed_at FROM removed_interconnect_ports"
                " ORDER BY switch_id, port"
            ).fetchall()
        return {
            "version": state["version"],
            "effective_at": state["effective_at"],
            "ports": [
                {"switch_id": r["switch_id"], "port": r["port"]} for r in ports
            ],
            "removed_ports": [
                {
                    "switch_id": r["switch_id"],
                    "port": r["port"],
                    "removed_at": r["removed_at"],
                }
                for r in removed
            ],
        }
