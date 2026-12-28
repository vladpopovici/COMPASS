# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""Slides on S3. The server tests need moto (not a dev dependency):
``uv run --with 'moto[server]' pytest src/compass/tests/test_core_storage.py``."""

import asyncio
from pathlib import Path

import numpy as np
import pytest

from compass.connector import s3_cli
from compass.core import ZarrRaster, write_pyramid
from compass.core import storage
from compass.core.storage import S3Location, as_location, s3_settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for k in ("COMPASS_S3_PROFILE", "COMPASS_S3_ENDPOINT", "AWS_PROFILE", "AWS_ENDPOINT_URL",
              "AWS_ENDPOINT_URL_S3", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
              "AWS_REGION", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "aws-credentials"))


def test_as_location():
    loc = as_location("s3://b/x/s.zarr/")
    assert loc == S3Location("b", "x/s.zarr") and loc.name == "s.zarr" and str(loc) == "s3://b/x/s.zarr"
    assert as_location(Path("s3://b/x/s.zarr")) == loc      # argparse type=Path drops a slash
    assert as_location(loc) is loc
    assert as_location("s3://b") / "x" == S3Location("b", "x")
    assert as_location("dir/s.zarr") == Path("dir/s.zarr")


def test_settings_from_profile_and_environment(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="no S3 keys"):
        s3_settings()
    (tmp_path / "aws-config").write_text("[profile p]\nregion = r\nendpoint_url = https://e\n")
    (tmp_path / "aws-credentials").write_text("[p]\naws_access_key_id = id\naws_secret_access_key = s%cret\n")
    monkeypatch.setenv("COMPASS_S3_PROFILE", "p")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "other")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "other")
    assert s3_settings() == {"endpoint": "https://e", "region": "r",
                             "access_key_id": "id", "secret_access_key": "s%cret"}
    monkeypatch.setenv("COMPASS_S3_ENDPOINT", "host.org")
    assert s3_settings()["endpoint"] == "https://host.org"
    monkeypatch.setenv("COMPASS_S3_PROFILE", "nope")
    with pytest.raises(ValueError, match="nope"):
        s3_settings()
    monkeypatch.delenv("COMPASS_S3_PROFILE")
    assert s3_settings()["access_key_id"] == "other"
    monkeypatch.delenv("COMPASS_S3_ENDPOINT")
    with pytest.raises(ValueError, match="endpoint"):
        s3_settings()


@pytest.fixture
def slide(tmp_path):
    base = np.random.default_rng(1).integers(0, 255, (900, 1300, 3), dtype=np.uint8)
    path = tmp_path / "slide.zarr"
    write_pyramid(path, [base, base[::2, ::2]], base_mpp=0.5, base_objective_power=20.0,
                  chunk_size=128, shard_factor=4)
    return path


class Counting(storage.WrapperStore):
    """Counts the reads that reach the wrapped store."""
    def __init__(self, store):
        super().__init__(store)
        self.keys = []

    async def get(self, key, prototype, byte_range=None):
        self.keys.append((key, byte_range))
        return await self._store.get(key, prototype, byte_range)


def test_shard_index_is_read_once(slide):
    import zarr
    counting = Counting(zarr.storage.LocalStore(slide, read_only=True))
    arr = zarr.open_group(storage._IndexCachingStore(counting), mode="r")["0"]
    arr[:128, :128], arr[128:256, :128], arr[:128, 128:256]
    suffix = [k for k, r in counting.keys if isinstance(r, storage.SuffixByteRequest)]
    assert len(suffix) == 1


def test_prefetched_indexes_are_not_read_again(slide):
    import threading

    import zarr
    counting = Counting(zarr.storage.LocalStore(slide, read_only=True))
    root = zarr.open_group(storage._IndexCachingStore(counting), mode="r")
    levels = [root["0"], root["1"]]
    stop = threading.Event()
    stop.set()
    assert storage.prefetch_shard_indexes(levels, stop=stop) == 0
    # shards of 512 px: 2 x 3 at level 0 (900 x 1300), 1 x 2 at level 1
    assert storage.prefetch_shard_indexes(levels) == 8
    n = sum(isinstance(r, storage.SuffixByteRequest) for _, r in counting.keys)
    np.testing.assert_array_equal(levels[0][:], ZarrRaster(slide).get_plane(0))
    levels[1][:]
    assert n == 8 == sum(isinstance(r, storage.SuffixByteRequest) for _, r in counting.keys)
    assert ZarrRaster(slide).prefetch_indexes() == 0        # local slides need none


@pytest.fixture
def bucket(monkeypatch, tmp_path):
    server = pytest.importorskip("moto.server").ThreadedMotoServer(port=0)
    server.start()
    _, port = server.get_host_and_port()
    monkeypatch.setenv("COMPASS_S3_ENDPOINT", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    import urllib.request
    name = tmp_path.name.replace("_", "-")[:60]     # moto keeps its buckets between servers
    urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        urllib.request.Request(f"http://127.0.0.1:{port}/{name}", method="PUT")).read()
    yield f"s3://{name}/cohort"
    server.stop()


def test_push_and_read_back(bucket, slide, capsys):
    assert s3_cli.main(["push", str(slide), bucket]) == 0
    a, b = ZarrRaster(slide), ZarrRaster(f"{bucket}/slide.zarr")
    assert isinstance(b.path, S3Location) and b.info == a.info and b.nlevels == a.nlevels
    for lv in range(a.nlevels):
        np.testing.assert_array_equal(a.get_plane(lv), b.get_plane(lv))
    np.testing.assert_array_equal(a.get_region_px(100, 200, 700, 300), b.get_region_px(100, 200, 700, 300))
    np.testing.assert_array_equal(a.get_plane_dask(1).compute(), b.get_plane_dask(1).compute())
    capsys.readouterr()
    assert s3_cli.main(["push", str(slide), bucket]) == 0 and "already there" in capsys.readouterr().out
    assert s3_cli.main(["bench", f"{bucket}/slide.zarr", "--tiles", "5"]) == 0
    assert s3_cli.main(["bench", f"{bucket}/slide.zarr", "--tiles", "5", "--prefetch"]) == 0
    assert ZarrRaster(f"{bucket}/slide.zarr").prefetch_indexes() == 8


def test_interrupted_push_cannot_be_opened_and_resumes(bucket, slide, monkeypatch, capsys):
    import obstore
    real, n = obstore.put, []

    def flaky(store, key, src):
        n.append(key)
        if len(n) == 3:
            raise OSError("connection lost")
        return real(store, key, src)

    monkeypatch.setattr(obstore, "put", flaky)
    assert s3_cli.main(["push", "--workers", "1", str(slide), bucket]) == 1
    with pytest.raises(ValueError, match="no such Zarr store"):
        ZarrRaster(f"{bucket}/slide.zarr")
    capsys.readouterr()
    assert s3_cli.main(["ls", bucket]) == 0 and "INCOMPLETE" in capsys.readouterr().out
    n[:] = [None] * 5
    assert s3_cli.main(["push", str(slide), bucket]) == 0
    np.testing.assert_array_equal(ZarrRaster(slide).get_plane(0), ZarrRaster(f"{bucket}/slide.zarr").get_plane(0))
    capsys.readouterr()
    assert s3_cli.main(["ls", bucket]) == 0 and capsys.readouterr().out == "slide.zarr\n"


def test_server_error_does_not_read_as_white(bucket, slide, monkeypatch):
    assert s3_cli.main(["push", str(slide), bucket]) == 0
    r = ZarrRaster(f"{bucket}/slide.zarr")
    monkeypatch.setattr(storage.WrapperStore, "get_ranges", _refuse, raising=True)
    monkeypatch.setattr(r.storage.store._store, "get", _refuse_async)
    with pytest.raises(PermissionError):
        r.get_region_px(0, 0, 64, 64)


async def _refuse(self, *a, **k):
    raise PermissionError("refused")
    yield


async def _refuse_async(*a, **k):
    await asyncio.sleep(0)
    raise PermissionError("refused")
