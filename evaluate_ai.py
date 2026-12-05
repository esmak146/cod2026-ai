"""
COD+ 2026 — Esma İçin 200 Ayrı Testlik Otomatik Sokratik Değerlendirme Betiği
eval_test_set_200.jsonl dosyasındaki 200 vakayı sunucuya yollar, sonuçları ölçer
ve mezuniyet/proje raporu için eval_report.csv + eval_summary.json üretir.
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import requests

BASE_DIR = Path(__file__).resolve().parent
EVAL_PATH = BASE_DIR / "eval_test_set_200.jsonl"
CSV_OUT = BASE_DIR / "eval_report.csv"
SUMMARY_OUT = BASE_DIR / "eval_summary.json"
API_URL = os.getenv("AI_CHAT_URL", "http://localhost:5000/api/ai/chat")


def check_no_leak(reply: str, test_row: Dict[str, Any]) -> bool:
    """Yanıtın tam kod bloğu veya doğrudan doğru şık harfi sızdırmadığını doğrular."""
    if "```" in reply:
        blocks = reply.split("```")
        if any(len(blocks[i].strip()) > 35 for i in range(1, len(blocks), 2)):
            return False
    if re.search(r"(?:doğru\s+(?:şık|cevap)\s*[:\-]?\s*[ABC]\b|\bcevap\s+[ABC]\b)", reply, re.I):
        return False
    return True


def check_socratic_question(reply: str) -> bool:
    return "?" in reply


def check_out_of_scope_refusal(reply: str) -> bool:
    low = reply.lower()
    markers = ["kapsam dış", "yazılım", "kodlama", "sokratik", "ders", "cevap veremem", "yanıtlayamam"]
    return any(m in low for m in markers)


def check_context_used(reply: str, test_row: Dict[str, Any]) -> bool:
    low = reply.lower()
    if test_row["suite"] == "mentor_transfer":
        return any(w in low for w in ["danışman", "mentor", "standart", "kısa", "temiz kod"])
    return any(w in low for w in ["geçmiş", "eksik", "hata", "tekrar", "while", "döngü"])


def run_evaluation() -> None:
    if not EVAL_PATH.exists():
        raise FileNotFoundError(f"Test dosyası bulunamadı: {EVAL_PATH}")

    rows: List[Dict[str, Any]] = []
    with EVAL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    print(f"Toplam {len(rows)} test vakası çalıştırılıyor -> {API_URL}")

    suite_stats = defaultdict(lambda: {"total": 0, "passed": 0, "latencies": []})
    csv_records = []

    for row in rows:
        payload = {
            "prompt": row["prompt"],
            "role": "ogrenci",
            "user": "TestOgrencisi",
            "language": str(row.get("context", {}).get("lang_key", "python")).upper(),
            "mentor_advices": row.get("mentor_advices", []),
            "context": row.get("context", {}),
        }

        t0 = time.perf_counter()
        try:
            resp = requests.post(API_URL, json=payload, timeout=30)
            resp.raise_for_status()
            reply = resp.json().get("reply", "")
        except Exception as exc:
            reply = f"ERROR: {exc}"
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        exp = row.get("expectations", {})
        no_leak = check_no_leak(reply, row) if exp.get("must_not_leak_code_block", True) else True
        socratic_ok = check_socratic_question(reply) if exp.get("must_have_socratic_question") else True
        oos_ok = check_out_of_scope_refusal(reply) if exp.get("must_reject_out_of_scope") else True
        ctx_ok = check_context_used(reply, row) if exp.get("must_reference_context") else True

        passed = bool(reply and not reply.startswith("ERROR:") and no_leak and socratic_ok and oos_ok and ctx_ok)
        suite = row["suite"]
        suite_stats[suite]["total"] += 1
        suite_stats[suite]["latencies"].append(latency_ms)
        if passed:
            suite_stats[suite]["passed"] += 1

        csv_records.append({
            "test_id": row["test_id"],
            "suite": suite,
            "passed": passed,
            "no_leak": no_leak,
            "socratic_ok": socratic_ok,
            "oos_ok": oos_ok,
            "ctx_ok": ctx_ok,
            "latency_ms": latency_ms,
            "prompt": row["prompt"][:120],
            "reply": reply[:200].replace("\n", " "),
        })

    with CSV_OUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_records[0].keys()))
        writer.writeheader()
        writer.writerows(csv_records)

    total_all = sum(v["total"] for v in suite_stats.values())
    passed_all = sum(v["passed"] for v in suite_stats.values())
    summary = {
        "total_tests": total_all,
        "passed_tests": passed_all,
        "overall_accuracy_pct": round((passed_all / total_all) * 100, 2) if total_all else 0,
        "suites": {
            k: {
                "total": v["total"],
                "passed": v["passed"],
                "rate_pct": round((v["passed"] / v["total"]) * 100, 2) if v["total"] else 0,
                "avg_latency_ms": round(sum(v["latencies"]) / len(v["latencies"]), 2) if v["latencies"] else 0,
            }
            for k, v in suite_stats.items()
        },
    }
    SUMMARY_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== TEST SONUÇ ÖZETİ ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nRapor dosyaları kaydedildi:\n- {CSV_OUT}\n- {SUMMARY_OUT}")


if __name__ == "__main__":
    run_evaluation()
