"""每类随机抽取一张训练图片，用同一组已保存的权重进行预测。"""
from datetime import datetime
import random

from main import ROOT, predict, read_weights


INTERVAL = 100


def evaluate(*, completed=None, weights=None):
    if weights is None:
        weights = read_weights()
    sampler = random.Random()
    label = suffix = ""
    if completed is not None:
        group = completed // INTERVAL
        label = f"本次运行第 {group} 个 {INTERVAL} 次训练（累计 {completed} 次）| "
        suffix = f"group{group:03d}_step{completed}_"
    lines = []
    predictions = set()
    correct = 0
    for digit in range(10):
        folder = ROOT / "images" / str(digit)
        candidates = sorted(p for p in folder.glob("*.jpg") if p.is_file())
        if not candidates:
            raise FileNotFoundError(f"{folder} 中没有可测试的 JPG 图片")
        path = sampler.choice(candidates)
        prediction = predict(path, weights)
        predictions.add(prediction)
        match = prediction == digit
        correct += int(match)
        lines.append(f"{path.relative_to(ROOT).as_posix()} | 目标数字 {digit} | "
                     f"预测数字 {prediction} | {'正确' if match else '错误'}")

    warning = ""
    if len(predictions) == 1:
        warning = f" | 警告：10 张图片全部预测为 {prediction}，请检查模型是否偏向单一类别"
    lines.append(f"{label}训练集抽样正确率 {correct / 10:.0%}（{correct}/10）{warning}")
    folder = ROOT / "accuracy_reports"
    folder.mkdir(exist_ok=True)
    report = folder / f"accuracy_{suffix}{datetime.now():%Y%m%d_%H%M%S_%f}.txt"
    with report.open("x", encoding="utf-8") as output:
        output.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"报告已保存到 {report}")
    return report


if __name__ == "__main__":
    evaluate()
