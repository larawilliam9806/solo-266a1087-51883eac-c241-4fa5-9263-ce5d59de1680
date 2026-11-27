"""并发正确性测试。

用两种方式模拟"同机两个服务进程共用一个 SQLite 文件"：
- 第二个 sqlite3 连接 / 第二个 Database 实例（等价于另一个进程的连接）；
- multiprocessing 真实子进程并发写入。
"""

from __future__ import annotations

import sqlite3
import multiprocessing
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.db import Database, MacRecord
from app.main import create_app

TTL = 300.0
MAC = "aa:bb:cc:dd:ee:ff"


class ConnProxy:
    """sqlite3.Connection 的委托包装：C 连接的方法是只读属性，
    测试要拦截 execute/executemany 时通过这个 Python 包装器实现。"""

    def __init__(self, conn):
        object.__setattr__(self, "_conn", conn)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_conn"), name)

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)


def wrap_writer(db: Database) -> ConnProxy:
    proxy = ConnProxy(db._writer)
    db._writer = proxy
    return proxy


@pytest.fixture()
def db_path(tmp_path):
    return str(tmp_path / "test.db")


@pytest.fixture()
def app(db_path):
    return create_app(db_path=db_path, ttl=TTL)


@pytest.fixture()
def client(app):
    with TestClient(app) as c:
        yield c


def upload(client, switch, round_no, entries, collected_at=None):
    ca = collected_at if collected_at is not None else time.time()
    return client.put(
        f"/switches/{switch}/mac-table",
        json={"round": round_no, "collected_at": ca, "entries": entries},
    )


def locate(client, vlan=10, mac=MAC):
    return client.get("/locate", params={"vlan": vlan, "mac": mac})


def raw_conn(path):
    conn = sqlite3.connect(
        path, isolation_level=None, check_same_thread=False
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


# ---------------------------------------------------------- 跨进程轮次竞争

def test_stale_round_loses_cross_process_lock_race(client, db_path):
    """另一连接（=另一进程）持写锁期间先提交更高轮次；本进程拿到锁后
    在事务内重新判定，必须拒绝低轮次并返回实际当前轮次，新表不被覆盖。"""
    upload(client, "sw1", 5, [{"vlan": 10, "mac": MAC, "port": "Gi1/0/5"}])

    other = raw_conn(db_path)
    proceed = threading.Event()
    lock_held = threading.Event()

    def other_process_commits_round_seven():
        other.execute("BEGIN IMMEDIATE")
        lock_held.set()  # 写锁到手
        proceed.wait(5)  # 持写锁停顿，确保主请求已在排队等锁
        other.execute("DELETE FROM mac_entries WHERE switch_id = 'sw1'")
        other.execute(
            "INSERT INTO mac_entries (switch_id, vlan, mac, port)"
            " VALUES ('sw1', 10, ?, 'Gi1/0/7')",
            (MAC,),
        )
        other.execute(
            "INSERT INTO switch_tables (switch_id, round, collected_at, received_at)"
            " VALUES ('sw1', 7, ?, ?)"
            " ON CONFLICT(switch_id) DO UPDATE SET round = 7,"
            " collected_at = excluded.collected_at, received_at = excluded.received_at",
            (time.time(), time.time()),
        )
        other.execute("COMMIT")
        other.close()

    t = threading.Thread(target=other_process_commits_round_seven)
    t.start()
    assert lock_held.wait(5), "对端未在超时内拿到写锁"
    proceed.set()

    # 本进程的 round 6 上报会等锁；对端提交 round 7 后本进程在事务内
    # 读到新轮次，必须拒绝
    r = upload(client, "sw1", 6, [{"vlan": 10, "mac": MAC, "port": "Gi1/0/6"}])
    t.join()
    assert r.status_code == 200
    assert r.json()["replaced"] is False
    assert r.json()["round"] == 7
    assert r.json()["reason"] == "stale_round"

    body = locate(client).json()
    assert body["status"] == "located"
    assert body["access_port"]["port"] == "Gi1/0/7"
    assert client.get("/switches").json()["switches"][0]["round"] == 7


def test_two_apps_sharing_one_file_enforce_round_together(db_path):
    """两个独立应用（独立连接池，等价两个进程）共用同一库文件时，
    轮次判定对双方同时生效。"""
    app1 = create_app(db_path=db_path, ttl=TTL)
    app2 = create_app(db_path=db_path, ttl=TTL)
    with TestClient(app1) as c1, TestClient(app2) as c2:
        assert upload(c1, "sw1", 5, [
            {"vlan": 10, "mac": MAC, "port": "Gi1/0/5"}
        ]).json()["replaced"] is True

        r = upload(c2, "sw1", 5, [{"vlan": 10, "mac": MAC, "port": "Gi1/0/x"}])
        assert r.json()["replaced"] is False and r.json()["round"] == 5
        r = upload(c2, "sw1", 4, [{"vlan": 10, "mac": MAC, "port": "Gi1/0/x"}])
        assert r.json()["replaced"] is False and r.json()["round"] == 5

        r = upload(c2, "sw1", 6, [{"vlan": 10, "mac": MAC, "port": "Gi1/0/6"}])
        assert r.json()["replaced"] is True and r.json()["round"] == 6

        # app1 本地不缓存"当前轮次"，判定完全以库中已提交状态为准
        r = upload(c1, "sw1", 6, [{"vlan": 10, "mac": MAC, "port": "Gi1/0/x"}])
        assert r.json()["replaced"] is False and r.json()["round"] == 6

        for c in (c1, c2):
            body = locate(c).json()
            assert body["status"] == "located"
            assert body["access_port"]["port"] == "Gi1/0/6"


# ---------------------------------------------------------- 未提交不可见

def test_locate_returns_last_committed_state_during_uncommitted_write(app, client):
    """写事务提交前，连处理写入的本进程的 /locate 也只能看到已提交状态。"""
    upload(client, "sw1", 1, [{"vlan": 10, "mac": MAC, "port": "Gi1/0/1"}])

    writer = wrap_writer(app.state.db)
    orig_execute = writer._conn.execute
    reached_commit = threading.Event()
    release_commit = threading.Event()

    def stall_on_commit(sql, params=()):
        if sql == "COMMIT":
            reached_commit.set()
            release_commit.wait(5)
        return orig_execute(sql, params) if params else orig_execute(sql)

    writer.execute = stall_on_commit
    t = threading.Thread(
        target=lambda: upload(
            client, "sw1", 2, [{"vlan": 10, "mac": MAC, "port": "Gi1/0/9"}]
        )
    )
    t.start()
    try:
        assert reached_commit.wait(5), "写事务未进入提交阶段"

        # 事务尚未提交：另一个请求必须看到旧的已提交状态
        with TestClient(app) as parallel:
            body = parallel.get(
                "/locate", params={"vlan": 10, "mac": MAC}
            ).json()
            assert body["status"] == "located"
            assert body["access_port"]["port"] == "Gi1/0/1"
            assert parallel.get("/switches").json()["switches"][0]["round"] == 1
    finally:
        release_commit.set()
        t.join(5)
        writer.execute = orig_execute

    # 提交后新状态才可见
    body = locate(client).json()
    assert body["access_port"]["port"] == "Gi1/0/9"
    assert client.get("/switches").json()["switches"][0]["round"] == 2


def test_uncommitted_interconnect_replace_invisible(app, client):
    """互联口清单换清单未提交时，/locate 与 GET 都按旧清单返回。"""
    upload(client, "sw1", 1, [{"vlan": 10, "mac": MAC, "port": "Gi1/0/1"}])
    client.put("/interconnect-ports", json={"ports": []})

    writer = wrap_writer(app.state.db)
    orig_execute = writer._conn.execute
    reached_commit = threading.Event()
    release_commit = threading.Event()

    def stall_on_commit(sql, params=()):
        if sql == "COMMIT":
            reached_commit.set()
            release_commit.wait(5)
        return orig_execute(sql, params) if params else orig_execute(sql)

    writer.execute = stall_on_commit
    t = threading.Thread(
        target=lambda: client.put(
            "/interconnect-ports",
            json={"ports": [{"switch_id": "sw1", "port": "Gi1/0/1"}]},
        )
    )
    t.start()
    try:
        assert reached_commit.wait(5)

        with TestClient(app) as parallel:
            # 新清单未提交：Gi1/0/1 还不是互联口，仍可定位
            assert locate(parallel).json()["status"] == "located"
            assert parallel.get("/interconnect-ports").json()["version"] == 1
    finally:
        release_commit.set()
        t.join(5)
        writer.execute = orig_execute

    assert locate(client).json()["status"] == "not_found"
    assert client.get("/interconnect-ports").json()["version"] == 2


# ---------------------------------------------------------- 定位单快照

def test_locate_reads_mac_table_and_interconnect_from_one_snapshot(db_path):
    """定位事务进行中，另一进程提交换表/换清单，本次定位仍使用
    事务开始时的同一个已提交快照；后续新查询才看到新状态。"""
    db_a = Database(db_path)
    db_b = Database(db_path)  # 模拟第二个进程
    try:
        db_a.replace_table(
            "sw1", 1, time.time(), [MacRecord(10, MAC, "Gi1/0/1")]
        )

        holder = {}
        first_select_seen = threading.Event()
        gate = threading.Event()

        def patched_reader():
            conn = Database._reader(db_a)  # 真实的线程局部读连接
            if "proxy" not in holder:
                proxy = ConnProxy(conn)
                orig = conn.execute

                def slow_execute(sql, params=()):
                    out = orig(sql, params) if params else orig(sql)
                    if sql.lstrip().startswith("SELECT e.switch_id"):
                        first_select_seen.set()
                        gate.wait(5)
                    return out

                proxy.execute = slow_execute
                holder["proxy"] = proxy
            return holder["proxy"]

        db_a._reader = patched_reader

        def worker():
            holder["result"] = db_a.locate(10, MAC, TTL)

        t = threading.Thread(target=worker)
        t.start()
        assert first_select_seen.wait(5)

        # 定位读事务挂起期间，"另一进程"提交：Gi1/0/1 变成互联口，且换了新表
        db_b.replace_interconnect({("sw1", "Gi1/0/1")})
        db_b.replace_table(
            "sw1", 2, time.time(), [MacRecord(10, MAC, "Gi1/0/2")]
        )

        gate.set()
        t.join(5)
        assert not t.is_alive()

        # 挂起的定位用的是旧快照：旧清单（空）+ 旧表（Gi1/0/1）
        _, candidates = holder["result"]
        assert candidates == [("sw1", "Gi1/0/1")]

        # 新查询取新快照：Gi1/0/1 已是互联口，新表记录在 Gi1/0/2
        _, candidates = db_a.locate(10, MAC, TTL)
        assert candidates == [("sw1", "Gi1/0/2")]
    finally:
        db_a.close()
        db_b.close()


# ---------------------------------------------------------- 换清单差异

def test_interconnect_diff_against_actually_committed_list(db_path):
    """并发下另一进程先提交了清单变更：本次移出的口必须从事务内读到的
    实际旧清单识别，而不是请求开始时的过期视图。"""
    db_a = Database(db_path)
    db_b = Database(db_path)
    try:
        # 已提交清单：P1、P2
        db_a.replace_interconnect({("sw1", "P1"), ("sw1", "P2")})

        writer = wrap_writer(db_a)
        orig = writer._conn.execute
        barrier = threading.Event()

        def b_commits_first(sql, params=()):
            if sql == "BEGIN IMMEDIATE" and not barrier.is_set():
                # A 拿到写锁、尚未读旧清单前，B 抢先提交：清单只剩 P2
                db_b.replace_interconnect({("sw1", "P2")})
                barrier.set()
            return orig(sql, params) if params else orig(sql)

        writer.execute = b_commits_first
        try:
            # A 的新清单：P2、P3。相对"实际被换下的清单"（P2）没有移出任何口
            version, _ = db_a.replace_interconnect(
                {("sw1", "P2"), ("sw1", "P3")}
            )
        finally:
            writer.execute = orig

        assert version == 3  # 初始 0 + B 一次 + A 一次
        info = db_a.get_interconnect()
        assert {(p["switch_id"], p["port"]) for p in info["ports"]} == {
            ("sw1", "P2"),
            ("sw1", "P3"),
        }
        # P1 的移出时刻来自 B 的那次提交，不能被 A 用新时间戳覆盖
        removed = {
            (p["switch_id"], p["port"]): p["removed_at"]
            for p in info["removed_ports"]
        }
        assert ("sw1", "P1") in removed
        assert ("sw1", "P3") not in removed  # 新加入的口不是被移出的口
        b_removed = {
            (p["switch_id"], p["port"]): p["removed_at"]
            for p in db_b.get_interconnect()["removed_ports"]
        }
        assert removed[("sw1", "P1")] == b_removed[("sw1", "P1")]
    finally:
        db_a.close()
        db_b.close()


def test_removed_port_barrier_survives_concurrent_list_changes(client, db_path):
    """移出规则在并发换清单下仍成立：生效前采集的旧记录不能让口入选。"""
    t_old = time.time() - 60
    client.put(
        "/interconnect-ports",
        json={"ports": [{"switch_id": "sw1", "port": "Gi0/1"}]},
    )
    upload(
        client, "sw1", 1,
        [{"vlan": 10, "mac": MAC, "port": "Gi0/1"}],
        collected_at=t_old,
    )

    other = Database(db_path)
    try:
        # 另一进程与本进程并发整批替换，最终清单为空，Gi0/1 被移出
        other.replace_interconnect(set())
        client.put("/interconnect-ports", json={"ports": []})

        # 旧表采集于移出生效前 → 仍不能入选
        assert locate(client).json()["status"] == "not_found"

        # 清单生效后采集的新表才可入选
        upload(client, "sw1", 2, [{"vlan": 10, "mac": MAC, "port": "Gi0/1"}])
        assert locate(client).json()["status"] == "located"
    finally:
        other.close()


# ---------------------------------------------------------- 失败不留部分变更

def test_failed_table_write_rolls_back_and_keeps_lock_usable(app, client):
    upload(client, "sw1", 1, [{"vlan": 10, "mac": MAC, "port": "Gi1/0/1"}])
    db: Database = app.state.db
    writer = wrap_writer(db)
    orig = writer._conn.executemany

    def boom(*args, **kwargs):
        raise RuntimeError("disk full simulation")

    writer.executemany = boom
    try:
        with pytest.raises(RuntimeError):
            db.replace_table(
                "sw1", 2, time.time(), [MacRecord(10, MAC, "Gi1/0/9")]
            )
    finally:
        writer.executemany = orig

    # 旧表原样保留，轮次未前进
    assert locate(client).json()["access_port"]["port"] == "Gi1/0/1"
    assert client.get("/switches").json()["switches"][0]["round"] == 1
    # 回滚释放了写锁，后续写入正常
    upload(client, "sw1", 2, [{"vlan": 10, "mac": MAC, "port": "Gi1/0/2"}])
    assert locate(client).json()["access_port"]["port"] == "Gi1/0/2"


def test_failed_interconnect_write_rolls_back(app, client):
    client.put(
        "/interconnect-ports",
        json={"ports": [{"switch_id": "sw1", "port": "Gi0/1"}]},
    )
    before = client.get("/interconnect-ports").json()
    db: Database = app.state.db
    writer = wrap_writer(db)
    orig = writer._conn.executemany

    def boom(*args, **kwargs):
        raise RuntimeError("disk full simulation")

    writer.executemany = boom
    try:
        with pytest.raises(RuntimeError):
            db.replace_interconnect({("sw1", "Gi0/2")})
    finally:
        writer.executemany = orig

    assert client.get("/interconnect-ports").json() == before
    # 写锁已释放，清单服务可继续使用
    r = client.put("/interconnect-ports", json={"ports": []})
    assert r.status_code == 200 and r.json()["version"] == before["version"] + 1


# ---------------------------------------------------------- 真实多进程

def _worker_upload(path: str, rounds: range, marker_port: str) -> None:
    db = Database(path)
    try:
        for r in rounds:
            db.replace_table(
                "sw1", r, time.time(), [MacRecord(10, MAC, marker_port)]
            )
    finally:
        db.close()


def _worker_interconnect(path: str, tag: str, count: int) -> None:
    db = Database(path)
    try:
        for i in range(count):
            db.replace_interconnect({(f"sw-{tag}", f"P{i}")})
    finally:
        db.close()


def test_real_subprocesses_concurrent_writes_leave_coherent_state(db_path):
    """三个真实进程并发换表 + 两个进程并发换清单：最终状态必须 coherent——
    表轮次为全局最高且条目与该轮上报一致，清单版本等于提交次数。"""
    # spawn：子进程全新解释器，不继承父进程已打开的 sqlite 连接
    ctx = multiprocessing.get_context("spawn")
    p1 = ctx.Process(target=_worker_upload, args=(db_path, range(1, 41), "Pa"))
    p2 = ctx.Process(target=_worker_upload, args=(db_path, range(100, 141), "Pb"))
    p3 = ctx.Process(target=_worker_upload, args=(db_path, range(200, 241), "Pc"))
    ic1 = ctx.Process(target=_worker_interconnect, args=(db_path, "a", 10))
    ic2 = ctx.Process(target=_worker_interconnect, args=(db_path, "b", 10))
    for p in (p1, p2, p3, ic1, ic2):
        p.start()
    for p in (p1, p2, p3, ic1, ic2):
        p.join(30)
        assert p.exitcode == 0

    db = Database(db_path)
    try:
        tables = db.list_tables(TTL)
        assert len(tables) == 1 and tables[0]["round"] == 240
        # 最高轮次的整表内容完整，没有被低轮次进程部分覆盖
        _, candidates = db.locate(10, MAC, TTL)
        assert candidates == [("sw1", "Pc")]

        info = db.get_interconnect()
        assert info["version"] == 20  # 两个进程各 10 次整批替换，全部成功提交
        assert len(info["ports"]) == 1  # 每次都是整批替换，最终只剩最后一份
    finally:
        db.close()
