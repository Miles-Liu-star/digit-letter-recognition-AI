"""遍历全部 199 张自写测试图片，用同一组已保存的权重进行预测。"""
from datetime import datetime


from main import ROOT, predict, read_weights


INTERVAL = 100


def evaluate(*, completed=None, weights=None):
    if weights is None:
        weights = read_weights()
    label = suffix = ""
    if completed is not None:
        group = completed // INTERVAL
        label = f"本次运行第 {group} 个 {INTERVAL} 次训练（累计 {completed} 次）| "
        suffix = f"group{group:03d}_step{completed}_"
    lines = []
    predictions = set()
    correct = 0
    cases = [(digit, path) for digit in range(10)
             for path in sorted((ROOT / "images" / str(digit)).glob("*.jpg"),
                                key=lambda p: int(p.stem)) if path.is_file()]
    total = len(cases)
    if total != 199 or len({digit for digit, _ in cases}) != 10:
        raise ValueError(f"测试集应包含 0～9 共 199 张图片，实际找到 {total} 张")
    for digit, path in cases:
        prediction = predict(path, weights)
        predictions.add(prediction)
        match = prediction == digit
        correct += int(match)
        lines.append(f"{path.relative_to(ROOT).as_posix()} | 目标数字 {digit} | "
                     f"预测数字 {prediction} | {'正确' if match else '错误'}")

    warning = ""
    if len(predictions) == 1:
        warning = f" | 警告：{total} 张图片全部预测为 {prediction}，请检查模型是否偏向单一类别"
    lines.append(f"{label}手写测试集正确率 {correct / total:.2%}（{correct}/{total}）{warning}")
    folder = ROOT / "accuracy_reports"
    folder.mkdir(exist_ok=True)
    report = folder / f"accuracy_{suffix}{datetime.now():%Y%m%d_%H%M%S_%f}.txt"
    with report.open("x", encoding="utf-8") as output:
        output.write("\n".join(lines) + "\n")
    print(lines[-1])
    print(f"报告已保存到 {report}")
    return report


if __name__ == "__main__":
    evaluate()
