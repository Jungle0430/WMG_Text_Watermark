"""
批量评测（需先启动 server.py）：

    python benchmark.py --server http://127.0.0.1:8509 --n 30
    python benchmark.py --modes blackbox --attacks 0,0.05,0.1,0.2 --kinds mixed,insert,delete,substitute

对每个样本：随机生成水印信息 -> 生成带水印文本 -> （黑盒）施加不同强度的增删改攻击 -> 提取，
统计比特准确率、整串全对率、检出率；另用若干无水印文本估计黑盒误报率。结果打印为表格并保存为 JSON。
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from typing import Dict, List

import requests

from utils.message import random_message

PROMPTS = [
    "请介绍一下长城。", "什么是人工智能？", "如何保持身体健康？", "写一段关于春天的短文。", "如何提高学习效率？",
    "请介绍一下中国的传统节日。", "简单介绍一下汉服。", "为什么要保护环境？", "介绍一下纽约这座城市。",
    "给我讲一个关于坚持的小故事。", "请解释一下什么是区块链。", "写一封邀请朋友参加生日聚会的信。",
    "比较一下高铁和飞机出行的优缺点。", "如何培养阅读习惯？", "介绍一下光合作用的过程。", "谈谈你对远程办公的看法。",
    "Introduce the Great Wall.", "What is machine learning?", "How can I sleep better?",
    "Write a short story about a lost umbrella.", "Explain how vaccines work.", "Give some tips for learning a new language.",
]
HUMAN_TEXTS = [
    "今天早上下了一场小雨，空气格外清新。我沿着河边慢慢走，看见几位老人在打太极拳，孩子们背着书包去上学，"
    "早点摊前排起了长队。城市刚刚醒来，一切都显得从容而有序。",
    "这份报告总结了上一季度的主要工作，包括新产品的研发进度、市场推广的效果以及客户反馈中反映的问题。"
    "下一阶段我们将重点优化用户体验，并进一步控制成本。",
    "The museum opens at nine in the morning and closes at five in the afternoon. Visitors are advised to buy tickets "
    "online in advance, especially during holidays, because the queue at the entrance can be very long.",
    "学习一门外语需要长期坚持。每天花半小时听力练习、背二十个单词，再找机会和别人对话，几个月后就会看到明显的进步。",
    "Our team met on Tuesday to review the project timeline. We agreed to move the design review to next week and to "
    "share a draft of the user survey with everyone by Friday.",
]


def generate(server: str, query: str, mode: str, bits: str, n_bits: int, max_new: int) -> Dict:
    payload = {"query": query, "mode": mode, "watermark": bits, "watermark_len": n_bits,
               "sampling": {"max_new_tokens": max_new, "min_new_tokens": max_new}}
    final = None
    with requests.post(f"{server}/generate_chat", json=payload, stream=True, timeout=(10, 3600)) as r:
        r.raise_for_status()
        for raw in r.iter_lines(delimiter=b"\0"):
            if not raw:
                continue
            d = json.loads(raw.decode("utf-8"))
            if d.get("type") == "final":
                final = d
            elif d.get("type") == "error":
                raise RuntimeError(d["error"])
    if final is None:
        raise RuntimeError("生成未返回结果")
    return final


def detect(server: str, text: str, mode: str, n_bits: int, reference: str = None, query: str = None,
           sampling: Dict = None) -> Dict:
    payload = {"text": text, "mode": mode, "watermark_len": n_bits, "reference": reference, "query": query,
               "use_record": False, "sampling": sampling or {}}
    d = requests.post(f"{server}/detect_chat", json=payload, timeout=(10, 3600)).json()
    if "error" in d:
        raise RuntimeError(d["error"])
    return d


def attack(server: str, text: str, kind: str, ratio: float, seed: int) -> str:
    d = requests.post(f"{server}/attack", json={"text": text, "kind": kind, "ratio": ratio, "seed": seed},
                      timeout=60).json()
    if "error" in d:
        raise RuntimeError(d["error"])
    return d["text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8509")
    ap.add_argument("--n", type=int, default=20, help="每种模式的样本数")
    ap.add_argument("--modes", default="blackbox,whitebox")
    ap.add_argument("--bits_blackbox", type=int, default=8)
    ap.add_argument("--bits_whitebox", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--attacks", default="0,0.05,0.1,0.2", help="黑盒攻击强度（编辑 token 比例）")
    ap.add_argument("--kinds", default="mixed", help="攻击类型：mixed,insert,delete,substitute")
    ap.add_argument("--prompts", default=None, help="可选：每行一个提问的文本文件")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="benchmark_result.json")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    prompts = PROMPTS
    if args.prompts:
        with open(args.prompts, encoding="utf-8") as f:
            prompts = [line.strip() for line in f if line.strip()]
    info = requests.get(f"{args.server}/info", timeout=10).json()
    print(f"模型 {info['model_name']} | 后端 {info['backend']}")
    rows: Dict[tuple, List[Dict]] = defaultdict(list)
    samples = []
    t_start = time.time()
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        n_bits = args.bits_blackbox if mode == "blackbox" else args.bits_whitebox
        for i in range(args.n):
            query = prompts[i % len(prompts)]
            msg = random_message(n_bits, rng)
            g = generate(args.server, query, mode, msg, n_bits, args.max_new_tokens)
            text = g["text"]
            if mode == "whitebox":
                # 走真实的白盒检测路径：提供原始提问与采样参数，不使用服务端记录
                d = detect(args.server, text, mode, n_bits, msg, query=query, sampling=g["sampling"])
                rows[(mode, "none", 0.0)].append(d)
            else:
                rows[(mode, "none", 0.0)].append(g["detect"])
                for kind in args.kinds.split(","):
                    for ratio in [float(x) for x in args.attacks.split(",") if float(x) > 0]:
                        at = attack(args.server, text, kind, ratio, rng.randrange(1 << 30))
                        rows[(mode, kind, ratio)].append(detect(args.server, at, mode, n_bits, msg))
            samples.append({"mode": mode, "query": query, "message": msg, "text": text, "n_tokens": g["n_tokens"],
                            "self_check": g["detect"]["bits"]})
            print(f"[{mode} {i + 1}/{args.n}] tokens={g['n_tokens']} 自检准确率="
                  f"{g['detect'].get('bit_accuracy', 0) * 100:.1f}%  {time.time() - t_start:.0f}s", flush=True)

    fpr = []
    if "blackbox" in args.modes:
        for t in HUMAN_TEXTS:
            fpr.append(detect(args.server, t, "blackbox", args.bits_blackbox)["detected"])

    print("\n模式      攻击        比例   样本  比特准确率  全对率  检出率")
    summary = []
    for (mode, kind, ratio), ds in rows.items():
        acc = statistics.mean(d.get("bit_accuracy", 0) for d in ds)
        exact = statistics.mean(1.0 if d.get("exact_match") else 0.0 for d in ds)
        det = statistics.mean(1.0 if d.get("detected") else 0.0 for d in ds)
        summary.append({"mode": mode, "attack": kind, "ratio": ratio, "n": len(ds), "bit_accuracy": acc,
                        "exact_match": exact, "detection_rate": det})
        print(f"{mode:9s} {kind:10s} {ratio:5.0%}  {len(ds):4d}  {acc * 100:9.2f}%  {exact * 100:5.1f}%  {det * 100:5.1f}%")
    if fpr:
        print(f"\n黑盒误报：{sum(fpr)}/{len(fpr)} 段无水印文本被判为含水印")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"info": info, "summary": summary, "false_positive": fpr, "samples": samples}, f,
                  ensure_ascii=False, indent=1)
    print("结果已保存到", args.out)


if __name__ == "__main__":
    main()
