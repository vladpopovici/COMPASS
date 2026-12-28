# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""Where a Zarr store lives: a local folder or an S3 bucket.

:func:`open_zarr_group` opens both, read-only, so code that takes a slide
path also takes ``s3://bucket/key``. Tiles are read straight from the bucket;
nothing is written to the local disk. The S3 side needs the extra ``s3``
(obstore), imported only when a remote location is used.

Settings, first match wins:

- keys: the profile named by ``COMPASS_S3_PROFILE``; ``AWS_ACCESS_KEY_ID``
  and ``AWS_SECRET_ACCESS_KEY``; the profile named by ``AWS_PROFILE``, else
  ``default`` (profiles are those of the AWS command line, in ``~/.aws``);
- endpoint: ``COMPASS_S3_ENDPOINT``, ``AWS_ENDPOINT_URL_S3``,
  ``AWS_ENDPOINT_URL``, the profile's ``endpoint_url``.
"""

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

import configparser
import os
import re
from collections import OrderedDict
from dataclasses import dataclass
from datetime import timedelta
from os import PathLike
from pathlib import Path

import zarr
from zarr.abc.store import SuffixByteRequest
from zarr.storage import WrapperStore

# one slash is accepted as well: Path("s3://bucket/key") drops the other
_S3_URL = re.compile(r"s3:/{1,2}([^/]+)/*(.*)", re.DOTALL)


@dataclass(frozen=True)
class S3Location:
    """An object or folder in a bucket; ``str()`` gives ``s3://bucket/key``."""
    bucket: str
    key: str = ""

    @property
    def name(self) -> str:
        return self.key.rsplit("/", 1)[-1] or self.bucket

    def __truediv__(self, other: str) -> "S3Location":
        return S3Location(self.bucket, "/".join(p for p in (self.key, str(other).strip("/")) if p))

    def __str__(self) -> str:
        return f"s3://{self.bucket}/{self.key}"


Location = Path | S3Location


def as_location(where: str | PathLike | S3Location) -> Location:
    """``s3://bucket/key`` -> :class:`S3Location`, anything else -> ``Path``."""
    if isinstance(where, S3Location):
        return where
    m = _S3_URL.fullmatch(os.fspath(where))
    return S3Location(m[1], m[2].strip("/")) if m else Path(where)


def _profile(name: str) -> dict[str, str]:
    """Settings of an AWS command-line profile (credentials file over config)."""
    out: dict[str, str] = {}
    for var, default, section in (
            ("AWS_CONFIG_FILE", "~/.aws/config", name if name == "default" else f"profile {name}"),
            ("AWS_SHARED_CREDENTIALS_FILE", "~/.aws/credentials", name)):
        cfg = configparser.RawConfigParser()
        cfg.read(Path(os.environ.get(var) or default).expanduser())
        if cfg.has_section(section):
            out.update(cfg.items(section))
    return out


def s3_settings() -> dict[str, str]:
    """Endpoint, region and keys, from the environment and ``~/.aws``."""
    env = os.environ
    chosen = env.get("COMPASS_S3_PROFILE")
    name = chosen or env.get("AWS_PROFILE") or "default"
    prof = _profile(name)
    if chosen and not prof:
        raise ValueError(f"COMPASS_S3_PROFILE: no profile {chosen!r} in ~/.aws")
    keys = {k: env.get(k.upper()) for k in ("aws_access_key_id", "aws_secret_access_key", "aws_session_token")}
    if chosen or not (keys["aws_access_key_id"] and keys["aws_secret_access_key"]):
        keys = {k: prof.get(k) for k in keys}
    if not (keys["aws_access_key_id"] and keys["aws_secret_access_key"]):
        raise ValueError(f"no S3 keys: set COMPASS_S3_PROFILE to a profile of ~/.aws (looked at {name!r}), "
                         "or AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY")
    endpoint = next((v for k in ("COMPASS_S3_ENDPOINT", "AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL")
                     if (v := env.get(k))), None) or prof.get("endpoint_url")
    if not endpoint:
        raise ValueError("no S3 endpoint: set COMPASS_S3_ENDPOINT, e.g. https://s3.example.org")
    out = {"endpoint": endpoint if "://" in endpoint else f"https://{endpoint}",
           "region": env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION") or prof.get("region") or "us-east-1",
           "access_key_id": keys["aws_access_key_id"],
           "secret_access_key": keys["aws_secret_access_key"]}
    if keys["aws_session_token"]:
        out["session_token"] = keys["aws_session_token"]
    return out


def s3_store(where: S3Location):
    """The obstore store of a location (its key is the prefix)."""
    try:
        from obstore.store import S3Store
    except ImportError as e:
        raise ImportError("reading from S3 needs the package obstore: install compass with the "
                          "extra 's3' (uv sync --extra s3)") from e
    settings = s3_settings()
    return S3Store(where.bucket, prefix=where.key or None,
                   virtual_hosted_style_request=False,     # Ceph and MinIO: bucket in the path
                   client_options={"allow_http": settings["endpoint"].startswith("http://"),
                                   "connect_timeout": timedelta(seconds=15)},
                   retry_config={"max_retries": 5, "retry_timeout": timedelta(seconds=60)},
                   **settings)


class _IndexCachingStore(WrapperStore):
    """Keeps metadata and shard indexes in memory.

    Zarr asks for the index of a shard before every read from it. That is
    free on a local disk but doubles the round trips to a bucket. Only for
    stores that do not change while they are open.
    """

    MAX_ITEMS = 20_000      # an index of 8 x 8 chunks takes about 1 kB

    def __init__(self, store):
        super().__init__(store)
        self._kept: OrderedDict = OrderedDict()

    async def get(self, key, prototype, byte_range=None):
        if isinstance(byte_range, SuffixByteRequest):
            k = (key, byte_range.suffix)
        elif byte_range is None and key.rsplit("/", 1)[-1] == "zarr.json":
            k = (key, None)
        else:
            return await self._store.get(key, prototype, byte_range)
        if k in self._kept:
            self._kept.move_to_end(k)
            return self._kept[k]
        value = await self._store.get(key, prototype, byte_range)
        self._kept[k] = value
        while len(self._kept) > self.MAX_ITEMS:
            self._kept.popitem(last=False)
        return value


def open_zarr_group(where: str | PathLike | S3Location) -> zarr.Group:
    """Open a Zarr group for reading, from a folder or from S3.

    Raises:
        ValueError: there is no such store, or the S3 settings are missing.
        OSError: the S3 server cannot be reached or refuses access.
    """
    loc = as_location(where)
    if isinstance(loc, Path):
        if not loc.exists():
            raise ValueError(f"no such Zarr store: {where}")
        return zarr.open_group(str(loc), mode="r")
    remote = s3_store(loc)
    from obstore.exceptions import BaseError
    from zarr.storage import ObjectStore
    try:
        return zarr.open_group(_IndexCachingStore(ObjectStore(remote, read_only=True)), mode="r")
    except FileNotFoundError as e:
        raise ValueError(f"no such Zarr store: {loc}") from e
    except BaseError as e:
        raise OSError(f"cannot read {loc}: {type(e).__name__}: {str(e).strip().splitlines()[0]}") from e
