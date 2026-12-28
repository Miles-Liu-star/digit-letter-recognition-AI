"""One locked transaction per training step. ZIP snapshots hold exact text bytes."""
from contextlib import contextmanager
from io import BytesIO
import os
from pathlib import Path
import tempfile
import warnings
from zipfile import BadZipFile, ZipFile

import numpy as np

MODEL = Path(__file__).resolve().parent / "model"
SHAPES = {"w1.txt": (16, 784), "b1.txt": (16, 1),
          "w2.txt": (16, 16), "b2.txt": (16, 1),
          "w3.txt": (10, 16), "b3.txt": (10, 1)}


@contextmanager
def training_lock():
    with (MODEL / ".training.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise OSError("无法锁定模型，请检查是否已有训练进程") from exc
        yield  # Closing the handle also releases the lock on process exit.


def validate(name, matrix):
    if matrix.shape != SHAPES[name]:
        raise ValueError(f"{name}: 形状 {matrix.shape}，应为 {SHAPES[name]}")
    bad = np.argwhere(~np.isfinite(matrix))
    if bad.size:
        row, col = bad[0] + 1
        raise ValueError(f"{name}: 第 {row} 行第 {col} 列出现 NaN 或 Infinity")
    return matrix


def decode(name, data):
    if b"\r" in data.replace(b"\r\n", b""):
        raise ValueError(f"{name}: 损坏的换行符，可能存在行首字符重复")
    try:
        matrix = np.loadtxt(BytesIO(data), ndmin=2, comments=None)
    except ValueError as exc:
        raise ValueError(f"{name}: 非法矩阵数据 {exc}") from exc
    return validate(name, matrix)


def encode(name, matrix):
    validate(name, matrix)
    buf = BytesIO()
    np.savetxt(buf, matrix, fmt="%.18e")
    data = buf.getvalue()
    if decode(name, data).tobytes() != matrix.tobytes():
        raise ValueError(f"{name}: float64 序列化校验失败")
    return data


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=MODEL, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        if temp.read_bytes() != data:
            raise OSError(f"{path}: 写入校验失败")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def snapshot(files):
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buf.getvalue()


def publish(files):
    for name, data in files.items():
        atomic_write(MODEL / name, data)


def load_model():
    """Caller holds training_lock through save_model. Repair interrupted exports."""
    current = MODEL / ".current.zip"
    previous = MODEL / ".previous.zip"
    if not current.exists() and not previous.exists():
        files = {name: (MODEL / name).read_bytes() for name in SHAPES}
        weights = tuple(decode(k, v) for k, v in files.items())
        atomic_write(current, snapshot(files))
        return weights

    for path in (current, previous):
        try:
            raw = path.read_bytes()
            with ZipFile(BytesIO(raw)) as archive:
                files = {name: archive.read(name) for name in SHAPES}
            weights = tuple(decode(k, v) for k, v in files.items())
        except (FileNotFoundError, BadZipFile, KeyError, ValueError, EOFError) as exc:
            warnings.warn(f"{path.name} 检查点不可用: {exc}")
            continue
        if path == previous:
            warnings.warn("正在恢复上一轮有效检查点")
            atomic_write(current, raw)
        for name, data in files.items():
            target = MODEL / name
            if not target.exists() or target.read_bytes() != data:
                warnings.warn(f"{name} 与检查点不一致，正在恢复")
                atomic_write(target, data)
        return weights
    raise ValueError("无有效检查点，已停止以保护现有模型")


def save_model(weights):
    files = {k: encode(k, v) for k, v in zip(SHAPES, weights, strict=True)}
    current = MODEL / ".current.zip"
    atomic_write(MODEL / ".previous.zip", current.read_bytes())
    atomic_write(current, snapshot(files))  # Commit all six before exporting.
    publish(files)
