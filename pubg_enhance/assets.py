"""素材下载: 断点重试 + sha256/size 校验。

只走 HTTPS GET（urllib 会自动使用 http_proxy/https_proxy 环境变量），
不依赖 git/lfs 客户端。raw.githubusercontent.com 会间歇性 429，所以带指数退避。
"""
from __future__ import annotations

import hashlib
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

USER_AGENT = "pubg-enhance/0.1"


class AssetError(RuntimeError):
    """素材下载或校验失败。"""


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _ok(path: Path, sha256: str | None, size: int | None) -> bool:
    if not path.is_file():
        return False
    if size is not None and path.stat().st_size != size:
        return False
    if sha256 is not None and sha256_file(path) != sha256:
        return False
    return True


def download(
    url: str,
    dest: str | Path,
    *,
    sha256: str | None = None,
    size: int | None = None,
    retries: int = 5,
    timeout: float = 120.0,
    log: Callable[[str], None] = print,
) -> Path:
    """把 url 下载到 dest；已存在且校验通过则直接返回。"""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if _ok(dest, sha256, size):
        log(f"已存在: {dest}")
        return dest

    tmp = dest.with_name(dest.name + ".part")
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f, length=1 << 20)
            if not _ok(tmp, sha256, size):
                got = f"size={tmp.stat().st_size} sha256={sha256_file(tmp)}"
                raise AssetError(f"校验失败: {got}")
            tmp.replace(dest)
            log(f"已下载: {dest} ({dest.stat().st_size} bytes)")
            return dest
        except (urllib.error.URLError, OSError, AssetError) as e:  # 429/5xx/断流都走重试
            last = e
            tmp.unlink(missing_ok=True)
            if attempt + 1 < retries:
                wait = min(60.0, 5.0 * 2**attempt)
                log(f"下载失败 [{attempt + 1}/{retries}] {e}; {wait:.0f}s 后重试")
                time.sleep(wait)
    raise AssetError(f"下载失败: {url}: {last}")
