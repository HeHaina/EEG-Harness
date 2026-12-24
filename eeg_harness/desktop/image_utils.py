# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Shared image decoding for cards, inline previews and the full image viewer."""
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImage, QImageReader
from ..i18n import tr


def read_image(path: str | Path, limit: QSize | None = None) -> QImage:
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    size = reader.size()
    if limit is not None and size.isValid() and (size.width() > limit.width() or size.height() > limit.height()):
        reader.setScaledSize(size.scaled(limit, Qt.KeepAspectRatio))
    image = reader.read()
    if not image.isNull():
        return image
    # Some Qt distributions omit TIFF/image plugins. Pillow is already used by
    # matplotlib; use it as a fallback, preserving EXIF rotation and Unicode paths.
    try:
        from PIL import Image, ImageOps

        with Image.open(path) as source:
            source = ImageOps.exif_transpose(source)
            if limit is not None:
                source.thumbnail((limit.width(), limit.height()))
            rgba = source.convert("RGBA")
            image = QImage(rgba.tobytes(), rgba.width, rgba.height,
                           rgba.width * 4, QImage.Format_RGBA8888).copy()
        return image
    except Exception as exc:
        raise ValueError(tr("图片无法解码：{reason}；{error}", reason=reader.errorString(), error=exc)) from exc
