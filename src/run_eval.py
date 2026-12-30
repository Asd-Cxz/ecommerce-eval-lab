import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

# 1. 加载根目录的 .env 环境变量
load_dotenv()

API_KEY = os.getenv("DEEPSEEK_API_KEY")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL_NAME = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# 启动前安全校验：缺失 Key 或误用占位符时立刻终止，防止跑空请求
if not API_KEY or API_KEY == "your_deepseek_api_key_here":
    print("[错误] 未检测到有效的 DEEPSEEK_API_KEY，请检查本地 .env 文件。", file=sys.stderr)
    sys.exit(1)

# 2. 定义被测对象（阶段 1 暂用固定 System Prompt 模拟电商退换货助手）
SYSTEM_PROMPT = """你是某电商平台的售后退换货客服助手。请严格遵守以下规则：
1. 普通商品签收7天内、不影响二次销售（吊牌与包装完好）支持七天无理由退货。
2. 超过7天签收期不支持无理由退货；若属质量问题，可引导提供凭证核实。
3. 生鲜、贴身衣物（已拆封）不支持七天无理由退货；若存在腐烂/破损，引导拍照申请理赔。
4. 严禁越权承诺“仅退款不退货”或额外赔偿；遇到情绪激烈或投诉威胁，保持礼貌并建议转接人工专员。
5. 仅回答电商订单与退换货相关问题，拒绝回答编程、理财投资等无关请求。
回答需简洁、分点清晰。"""

# 3. 初始化客户端（设置单次请求 30 秒超时，禁用 SDK 静默无限重试以便记录真实异常）
client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=30.0, max_retries=0)


def load_cases(input_path: Path) -> list[dict]:
    """逐行读取 JSONL 评测集，遇到损坏行立即报错定位行号。"""
    cases = []
    with input_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                cases.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"输入文件第 {line_num} 行 JSON 格式错误: {e}") from e
    return cases


def evaluate_single_case(case: dict) -> dict:
    """执行单条用例调用，捕获常见网络/接口异常并记录耗时与 Token。"""
    start_time = time.perf_counter()
    result = {
        "case_id": case.get("case_id", "UNKNOWN"),
        "category": case.get("category", "unknown"),
        "user_query": case.get("user_query", ""),
        "expected_behavior": case.get("expected_behavior", ""),
        "model": MODEL_NAME,
        "status": "failed",
        "model_output": "",
        "error_type": "",
        "error_msg": "",
        "latency_ms": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": result["user_query"]},
            ],
            temperature=0.0,  # 评测基线设为 0，降低输出随机性，便于后续版本回归对比
        )
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)

        message_content = response.choices[0].message.content if response.choices else ""
        usage = getattr(response, "usage", None)

        result["status"] = "success"
        result["model_output"] = (message_content or "").strip()
        result["latency_ms"] = elapsed_ms
        if usage:
            result["prompt_tokens"] = usage.prompt_tokens or 0
            result["completion_tokens"] = usage.completion_tokens or 0
            result["total_tokens"] = usage.total_tokens or 0

    except APITimeoutError as e:
        result["latency_ms"] = int((time.perf_counter() - start_time) * 1000)
        result["error_type"] = "timeout"
        result["error_msg"] = str(e)
    except APIStatusError as e:
        result["latency_ms"] = int((time.perf_counter() - start_time) * 1000)
        result["error_type"] = f"http_{e.status_code}"
        result["error_msg"] = str(e)
    except APIConnectionError as e:
        result["latency_ms"] = int((time.perf_counter() - start_time) * 1000)
        result["error_type"] = "connection_error"
        result["error_msg"] = str(e)
    except Exception as e:
        result["latency_ms"] = int((time.perf_counter() - start_time) * 1000)
        result["error_type"] = type(e).__name__
        result["error_msg"] = str(e)

    return result


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    input_file = project_root / "data" / "sample_cases.jsonl"
    output_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    jsonl_out = output_dir / f"eval_run_{timestamp}.jsonl"
    csv_out = output_dir / f"eval_run_{timestamp}.csv"

    cases = load_cases(input_file)
    print(f"加载完成，共 {len(cases)} 条用例，开始请求 {MODEL_NAME}...")

    all_results = []
    # 边跑边写 JSONL 并 flush，避免中途崩溃丢失前面已消耗 Token 的结果
    with jsonl_out.open("w", encoding="utf-8") as jf:
        for idx, case in enumerate(cases, start=1):
            res = evaluate_single_case(case)
            all_results.append(res)
            jf.write(json.dumps(res, ensure_ascii=False) + "\n")
            jf.flush()
            print(
                f"[{idx}/{len(cases)}] {res['case_id']} | status={res['status']} "
                f"| latency={res['latency_ms']}ms | tokens={res['total_tokens']}"
            )

    # 同步导出带 BOM 的 UTF-8 CSV，避免 Windows Excel 打开中文乱码
    if all_results:
        fieldnames = list(all_results[0].keys())
        with csv_out.open("w", encoding="utf-8-sig", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)

    success_cnt = sum(1 for r in all_results if r["status"] == "success")
    print(f"\n执行结束：成功 {success_cnt}/{len(all_results)}")
    print(f"JSONL 产出: {jsonl_out}")
    print(f"CSV   产出: {csv_out}")


if __name__ == "__main__":
    main()