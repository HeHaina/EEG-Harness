# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Dedicated, opt-in Worklist API. Keep the desktop control API on loopback."""

import os, secrets
from pathlib import Path
from typing import Protocol
from fastapi import FastAPI, HTTPException, Header, Query, Depends
from pydantic import BaseModel
from ..i18n import tr
from ..application.worklist import Worklist
from ..io.registry import open_source
from ..io.tile import get_waveform_tile


class HospitalMetadataAdapter(Protocol):
    """Local integration supplies identity reconciliation, consent and transport."""

    def import_order(self, message: dict) -> dict: ...
    def transmit_signed_report(
        self, order_id: str, version: str, metadata: dict
    ) -> str: ...


def credentials(authorization: str = Header(default="")):
    import json

    # The hospital maps each token to a named reviewer and role. Disabled by default.
    users = json.loads(os.environ.get("EEH_READING_USERS", "{}"))
    for token, identity in users.items():
        if token and secrets.compare_digest(
            authorization.encode(), ("Bearer " + token).encode()
        ):
            return identity
    raise HTTPException(403, tr("未授权"))


class SignRequest(BaseModel):
    version: int
    digest: str


def create_reading_app(root):
    api = FastAPI(title="EEH Worklist / Tile")

    def db():
        return Worklist(root)

    @api.get("/worklist")
    def rows(
        offset: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=500),
        who=Depends(credentials),
    ):
        return [Worklist.public(r) for r in db().rows()[offset : offset + limit]]

    @api.get("/worklist/{rid}/tile")
    def tile(
        rid: str,
        channels: list[str] = Query(..., min_length=1, max_length=32),
        t0: float = Query(ge=0),
        t1: float = Query(gt=0),
        target_fs: int = Query(256, ge=1, le=1024),
        who=Depends(credentials),
    ):
        if not 0 < t1 - t0 <= 30:
            raise HTTPException(422, tr("时间窗须在 30 秒以内"))
        try:
            r = db().get(rid)
        except KeyError:
            raise HTTPException(404, tr("记录不存在"))
        source = None
        try:
            source = open_source(r["path"], preload=False)
            part = get_waveform_tile(source, channels, t0, t1, target_fs, padding_s=0)
            return {**part.to_dict(), "unit": "V", "data": part.data.tolist()}
        except (OSError, ValueError, IndexError, KeyError, RuntimeError):
            raise HTTPException(422, tr("无法读取所选波形或窗口"))
        finally:
            if hasattr(source, "close"):
                source.close()

    @api.post("/worklist/{rid}/sign")
    def sign(rid: str, req: SignRequest, who=Depends(credentials)):
        try:
            return Worklist.public(
                db().sign(rid, req.version, who["actor"], who["role"], req.digest)
            )
        except KeyError:
            raise HTTPException(404, tr("记录不存在"))
        except (ValueError, OSError):
            raise HTTPException(409, tr("报告版本或审签条件不满足"))

    return api


app = create_reading_app(Path(os.environ.get("EEG_HARNESS_HOME", Path.cwd() / "runs")))
