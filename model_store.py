"""One locked transaction per training step. ZIP snapshots hold exact text bytes."""
from contextlib import contextmanager
from io import BytesIO
import os
from pathlib import Path
import tempfile
import time
import warnings
from zipfile import BadZipFile, ZipFile

import numpy as np

MODEL = Path(__file__).resolve().parent / "model" / "mnist"
SHAPES = {"w1.txt": (16, 784), "b1.txt": (16, 1),
          "w2.txt": (16, 16), "b2.txt": (16, 1),
          "w3.txt": (10, 16), "b3.txt": (10, 1)}


@contextmanager
def training_lock():
    MODEL.mkdir(parents=True, exist_ok=True)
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


def _busy(exc):
    return getattr(exc, "winerror", None) in (5, 32, 33)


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
        # Retry only the rename, never the gradient update or the transaction.
        delays = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.5]
        if path.suffix == ".zip":
            delays.extend([1.0] * 10)
        delays = iter(delays)
        while True:
            try:
                os.replace(temp, path)
                break
            except OSError as exc:
                delay = next(delays, None)
                if not _busy(exc) or delay is None:
                    raise
                time.sleep(delay)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError as exc:
            warnings.warn(f"临时文件清理失败: {exc}")


def snapshot(files):
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buf.getvalue()


def publish(files, *, repair=False):
    # Only called after a complete, validated checkpoint is available.
    for name, data in files.items():
        target = MODEL / name
        try:
            if repair:
                if target.exists() and target.read_bytes() == data:
                    continue
                warnings.warn(f"{name} 与检查点不一致，正在恢复")
            atomic_write(target, data)
        except OSError as exc:
            if not _busy(exc):
                raise
            warnings.warn(f"{name} 访问受限，TXT 导出未完成，训练继续使用完整检查点，"
                          f"下轮重试。请检查占用或权限: {exc}")
            return


def load_model(*, read_only=False):
    """Caller holds training_lock through save_model. Repair interrupted exports."""
    current = MODEL / ".current.zip"
    previous = MODEL / ".previous.zip"
    if not current.exists() and not previous.exists():
        if not any((MODEL / name).exists() for name in SHAPES):
            if read_only:
                raise ValueError("请先运行 backward_propagation.py 训练 MNIST 模型")
            rng = np.random.RandomState(0)
            weights = tuple(rng.randn(*shape) * 0.1 if name.startswith("w")
                            else np.zeros(shape) for name, shape in SHAPES.items())
            files = {k: encode(k, v) for k, v in zip(SHAPES, weights)}
            atomic_write(current, snapshot(files))
            publish(files)
            return weights
        files = {name: (MODEL / name).read_bytes() for name in SHAPES}
        weights = tuple(decode(k, v) for k, v in files.items())
        if not read_only:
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
        if read_only:
            if path == previous:
                warnings.warn("使用上一轮有效检查点进行预测")
            return weights
        if path == previous:
            warnings.warn("正在恢复上一轮有效检查点")
            atomic_write(current, raw)
        publish(files, repair=True)
        return weights
    raise ValueError("无有效检查点，已停止以保护现有模型")


def save_model(weights):
    files = {k: encode(k, v) for k, v in zip(SHAPES, weights, strict=True)}
    current = MODEL / ".current.zip"
    atomic_write(MODEL / ".previous.zip", current.read_bytes())
    atomic_write(current, snapshot(files))  # Commit all six before exporting.
    publish(files)
