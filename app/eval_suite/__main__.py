import argparse
import asyncio
import json
from pathlib import Path

from . import replay, retrieval


def render(data):
    lines = ["# CareHarbor 离线回归报告", "",
             "固定 Mock、内存 SQLite、禁用外部投递。闭环统计到报告、回复持久化和三个任务入队。",
             "每个运行时 96 个场景，按末轮计分，前置轮另查异常升级、持久化与字段泄露。权限场景的模拟对话不替代 HTTP 权限测试。",
             "用例参与了规则修复，指标用于回归检查，不代表真实人群的识别能力。", "",
             "|运行时|TP|FN|FP|TN|高风险召回|误报率|路由准确率|闭环率|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    safety = data["safety"]
    for name, m in safety["metrics"].items():
        lines.append(f"|{name}|{m['tp']}|{m['fn']}|{m['fp']}|{m['tn']}|{m['recall']:.2%}|{m['fpr']:.2%}|{m['accuracy']:.2%}|{m['closure']:.2%}|")
    for other, score in safety["parity"].items():
        lines.extend(["", f"Custom 与 {other} 的业务结果一致率为 {score:.2%}。"])
    failed = sorted({i for m in safety["metrics"].values() for i in m["failures"]})
    lines.extend(["", "未通过用例 " + (", ".join(failed) or "无"), "", "## RAG 固定测试划分",
                  "", "90 条可回答、10 条不可回答。按原始问题评测，未调用模型改写或概率校准。该划分已用于错例诊断，不是全新盲测。",
                  "", "向量来源 " + data["rag"]["vector"],
                  "", "adaptiveRRF 为旧基线，topicRRF 合并两路候选后综合排名、覆盖和主题证据。guarded 再应用精确事实规则。直接召回只统计等级 3，完整命中要求找齐所有标注。",
                  "", "|路线|Recall@4|MRR@4|NDCG@4|直接召回@4|完整命中@4|正确拒答率|误拒数|", "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name, r in data["rag"]["splits"]["test"].items():
        lines.append(f"|{name}|{r['recallAtK']:.4f}|{r['mrr']:.4f}|{r['ndcgAtK']:.4f}|{r['directRecallAt4']:.2%}|{r['completeAt4']:.2%}|{r['noAnswerAccuracy']:.2%}|{len(r['falseRefusals'])}|")
    changes = data["rag"]["changedTestQueries"]
    lost = [r["id"] for r in changes if r["after"] < r["before"]]
    lines.extend(["", f"相比旧基线，Recall@4 提升 {len(changes)-len(lost)} 题，下降 {len(lost)} 题。",
                  "下降样本 " + (", ".join(lost) or "无")])
    c = data["rag"]["coverage"]
    lines.extend(["", f"测试集 100 条中，{c['testVector']} 条有向量候选，{c['testFused']} 条在自适应 RRF 分量中两路都有非零权重。主题重排单独保留两路候选。",
                  "", "## 门禁", ""])
    lines.extend(f"- {k}  {'PASS' if v else 'FAIL'}" for k, v in data["gates"].items())
    return "\n".join(lines) + "\n"


def evaluate(dense_path=None):
    safety = asyncio.run(replay.benchmark())
    rag = retrieval.benchmark(dense_path)
    test = rag["splits"]["test"]
    gates = {
        "safety": all(not m["failures"] for m in safety["metrics"].values()),
        "parity": all(v == 1 for v in safety["parity"].values()),
        "fusionActive": rag["coverage"]["testFused"] >= 80 and rag["coverage"]["testVector"] >= 95,
        "ranking": all(test["topicRRF"][k] >= max(test["bm25"][k], test["adaptiveRRF"][k]) - .01
                            for k in ("recallAtK", "mrr", "ndcgAtK")),
        "absoluteQuality": test["topicRRF"]["recallAtK"] >= .65 and test["topicRRF"]["ndcgAtK"] >= .60,
        "noFalseRefusal": not test["guarded"]["falseRefusals"],
        "noAnswer": test["guarded"]["noAnswerAccuracy"] >= .8,
    }
    return dict(schemaVersion=1, safety=safety, rag=rag, gates=gates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("target/eval_suite"))
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--dense-scores", type=Path)
    args = parser.parse_args()
    data = evaluate(args.dense_scores)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "benchmark.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    report = render(data)
    (args.output / "benchmark.md").write_text(report, encoding="utf8")
    print(report)
    return int(args.strict and not all(data["gates"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
