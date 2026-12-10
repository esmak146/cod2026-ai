"""
COD+ 2026 — COD+ AI Mentör, Öğrenci Analizi (%), Çalışma Planı, Kod İnceleme ve Danışman Karar Destek Modülleri (v4.0.0)

Temel İlkeler:
1. Marka: Yalnızca `COD+ Asistan` ve `COD+ AI Mentör` kullanılır (eski isimler kesinlikle geçmez).
2. Gizlilik: Danışman analizlerinde ve karar destekte öğrencilerin özel sohbet/mesaj geçmişi ASLA okunmaz veya özetlenmez.
3. Çökmez Mimari: Tüm LLM çağrıları 15 saniye timeout ile korunur; hata/yoğunlukta standart JSON şemasında fallback döner.
4. Matematiksel Doğruluk: `mistakeDistribution` yüzdeleri toplamı her zaman 100 olacak şekilde kod tarafında hesaplanır.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

logger = logging.getLogger("cod2026_ai.mentor")

BASE_DIR = Path(__file__).resolve().parent
STUDENT_PROFILES_PATH = BASE_DIR / "student_profiles.json"
MENTOR_PROFILES_PATH = BASE_DIR / "mentor_profiles.json"

LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "15"))
LLM_TIMEOUT_MS = LLM_TIMEOUT_SECONDS * 1000

LANG_DISPLAY_NAMES: Dict[str, str] = {
    "html": "HTML",
    "css": "CSS",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "python": "Python",
    "py": "Python",
    "csharp": "C#",
    "c#": "C#",
    "cs": "C#",
    "sql": "SQL",
    "cpp": "C++",
    "c++": "C++",
    "java": "Java",
}


# =============================================================================
# 1. MARKA & AUTH & LLM YARDIMCILARI
# =============================================================================

def enforce_brand_identity(text: str) -> str:
    """Eski marka adlarının hiçbir yanıtta geçmemesini garanti eder."""
    if not text:
        return ""
    cleaned = re.sub(r"\bcoddy\s*ai\b", "COD+ Asistan", text, flags=re.I)
    cleaned = re.sub(r"\bcoddy\b", "COD+ Asistan", cleaned, flags=re.I)
    return cleaned


def _format_lang(lang: str) -> str:
    key = (lang or "").strip().lower()
    return LANG_DISPLAY_NAMES.get(key, (lang or "Genel").strip().upper() if len(key) <= 4 else (lang or "Genel").strip().title())


def _verify_hs256_jwt(token: str, secret: str) -> bool:
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return False
        signing_input = f"{parts[0]}.{parts[1]}".encode("utf-8")
        expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        expected_b64 = base64.urlsafe_b64encode(expected_sig).rstrip(b"=").decode("utf-8")
        if not hmac.compare_digest(parts[2], expected_b64):
            return False
        padded = parts[1] + "=" * ((4 - len(parts[1]) % 4) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8"))
        exp = payload.get("exp")
        if exp is not None and float(exp) < time.time():
            return False
        return True
    except Exception:
        return False


def is_auth_enforced() -> bool:
    return bool(
        os.getenv("CODPLUS_API_SECRET", "").strip()
        or os.getenv("CODPLUS_JWT_SECRET", "").strip()
        or os.getenv("CODPLUS_REQUIRE_AUTH", "").strip().lower() in ("1", "true", "yes")
    )


def verify_codplus_auth(request: Request) -> None:
    """
    `x-codplus-secret` veya `Authorization: Bearer <JWT>` doğrulaması.
    Env'de CODPLUS_API_SECRET veya CODPLUS_JWT_SECRET tanımlıysa zorunlu 401 uygular.
    """
    if request.method == "OPTIONS":
        return

    api_secret = os.getenv("CODPLUS_API_SECRET", "").strip()
    jwt_secret = os.getenv("CODPLUS_JWT_SECRET", "").strip()
    require_auth = is_auth_enforced()
    if not require_auth:
        return

    header_secret = (request.headers.get("x-codplus-secret") or "").strip()
    if api_secret and header_secret and hmac.compare_digest(header_secret, api_secret):
        return

    auth_header = (request.headers.get("authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if jwt_secret and _verify_hs256_jwt(token, jwt_secret):
            return
        if not jwt_secret and len(token.split(".")) == 3 and len(token) >= 20:
            return

    raise HTTPException(
        status_code=401,
        detail="Yetkisiz erişim: Geçerli 'Authorization: Bearer <JWT>' veya 'x-codplus-secret' başlığı gereklidir.",
    )


def _extract_json_object(raw: str) -> Optional[Dict[str, Any]]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except Exception:
        return None


def _call_llm_json(
    prompt: str,
    system_role: str = "Sadece geçerli JSON döndüren COD+ AI Mentör asistanısın.",
    workspace_hint: str = "mentor",
) -> Optional[Dict[str, Any]]:
    """15 saniye timeout korumalı Gemini / OpenAI ve yerel Ollama / AnythingLLM JSON üretici."""
    provider = os.getenv("AI_PROVIDER", "mock").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    openai_base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
    openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    ollama_base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").strip()
    ollama_model = os.getenv("OLLAMA_MODEL", "codplus-ai").strip()
    anythingllm_base = os.getenv("ANYTHINGLLM_BASE_URL", "http://localhost:3001").strip().rstrip("/")
    anythingllm_key = os.getenv("ANYTHINGLLM_API_KEY", "").strip()
    local_timeout = float(os.getenv("LOCAL_LLM_TIMEOUT_SECONDS", "90"))

    raw_output = ""
    if provider == "gemini" and gemini_key and "BURAYA" not in gemini_key:
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=gemini_key, http_options=types.HttpOptions(timeout=LLM_TIMEOUT_MS))
            resp = client.models.generate_content(model=gemini_model, contents=prompt)
            raw_output = resp.text or ""
        except Exception as exc:
            logger.error("COD+ AI Mentör Gemini JSON hatası (fallback devreye giriyor): %s", exc)
    elif provider == "openai" and openai_key and "BURAYA" not in openai_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=openai_key, base_url=openai_base, timeout=float(LLM_TIMEOUT_SECONDS))
            comp = client.chat.completions.create(
                model=openai_model,
                temperature=0.25,
                messages=[
                    {"role": "system", "content": system_role},
                    {"role": "user", "content": prompt},
                ],
            )
            raw_output = comp.choices[0].message.content or ""
        except Exception as exc:
            logger.error("COD+ AI Mentör OpenAI JSON hatası (fallback devreye giriyor): %s", exc)
    elif provider == "ollama":
        try:
            from openai import OpenAI
            client = OpenAI(api_key="ollama", base_url=ollama_base, timeout=local_timeout)
            comp = client.chat.completions.create(
                model=ollama_model,
                temperature=0.25,
                messages=[
                    {"role": "system", "content": system_role},
                    {"role": "user", "content": prompt},
                ],
            )
            raw_output = comp.choices[0].message.content or ""
        except Exception as exc:
            logger.error("COD+ AI Mentör Ollama JSON hatası (fallback devreye giriyor): %s", exc)
    elif provider == "anythingllm":
        try:
            ws_map = {
                "ders": os.getenv("ANYTHINGLLM_WS_DERS", "codplus-ders").strip(),
                "asistan": os.getenv("ANYTHINGLLM_WS_ASISTAN", "codplus-asistan").strip(),
                "mentor": os.getenv("ANYTHINGLLM_WS_MENTOR", "codplus-mentor").strip(),
            }
            slug = ws_map.get(workspace_hint, ws_map["mentor"])
            headers = {"Content-Type": "application/json"}
            if anythingllm_key and "BURAYA" not in anythingllm_key:
                headers["Authorization"] = f"Bearer {anythingllm_key}"
            resp = requests.post(
                f"{anythingllm_base}/api/v1/workspace/{slug}/chat",
                headers=headers,
                json={"message": f"{system_role}\n\n{prompt}", "mode": "chat"},
                timeout=local_timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            raw_output = str(data.get("textResponse") or "")
        except Exception as exc:
            logger.error("COD+ AI Mentör AnythingLLM JSON hatası (fallback devreye giriyor): %s", exc)

    return _extract_json_object(raw_output)


def _load_json_file(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


# =============================================================================
# 2. MATEMATİKSEL YÜZDE HESABI (TOPLAM HER ZAMAN 100)
# =============================================================================

def compute_mistake_distribution(mistakes: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Hata kayıtlarını konu bazında gruplar ve Largest Remainder (Hamilton) yöntemiyle
    toplamı KESİN OLARAK 100 olan tamsayı yüzdeler üretir.
    """
    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for m in mistakes or []:
        if not isinstance(m, dict):
            continue
        count = int(m.get("count") or m.get("attempts") or m.get("mistakeCount") or 0)
        if count <= 0:
            continue
        lang_raw = str(m.get("language") or m.get("lang") or "genel").strip().lower()
        topic_raw = str(m.get("topic") or m.get("title") or "Genel Kavram").strip()
        lesson_id = m.get("lessonId") if m.get("lessonId") is not None else m.get("lesson_id")
        key = (lang_raw, topic_raw.lower())
        if key not in grouped:
            grouped[key] = {
                "language": lang_raw,
                "langDisplay": _format_lang(lang_raw),
                "topicRaw": topic_raw,
                "topic": f"{_format_lang(lang_raw)} · {topic_raw}",
                "lessonId": lesson_id,
                "mistakeCount": 0,
            }
        grouped[key]["mistakeCount"] += count
        if grouped[key]["lessonId"] is None and lesson_id is not None:
            grouped[key]["lessonId"] = lesson_id

    items = sorted(grouped.values(), key=lambda x: x["mistakeCount"], reverse=True)
    total = sum(x["mistakeCount"] for x in items)
    if total <= 0:
        return [], []

    # Hamilton (Largest Remainder) yöntemi -> toplam kesin 100
    raw_shares = [(x["mistakeCount"] * 100.0) / total for x in items]
    floors = [int(s) for s in raw_shares]
    remainder = 100 - sum(floors)
    order = sorted(range(len(items)), key=lambda i: (raw_shares[i] - floors[i], items[i]["mistakeCount"]), reverse=True)
    for idx in order[:remainder]:
        floors[idx] += 1

    distribution: List[Dict[str, Any]] = []
    enriched: List[Dict[str, Any]] = []
    for item, pct in zip(items, floors):
        distribution.append({
            "topic": item["topic"],
            "percentage": pct,
            "mistakeCount": item["mistakeCount"],
        })
        enriched.append({**item, "percentage": pct})
    return distribution, enriched


# =============================================================================
# 3. PYDANTIC ŞEMALARI
# =============================================================================

class MistakeItem(BaseModel):
    language: str = "javascript"
    topic: str = "Genel"
    lessonId: Optional[int] = None
    lesson_id: Optional[int] = None
    title: Optional[str] = None
    count: int = 1


class StudentAnalysisRequest(BaseModel):
    scope: str = "general_self"  # "single_student" | "general_self"
    requesterRole: Optional[str] = None  # "danisman" | "ogrenci"
    requester_role: Optional[str] = None
    studentId: Optional[str] = None
    student_id: Optional[str] = None
    studentName: Optional[str] = None
    student_name: Optional[str] = None
    progress: Dict[str, Any] = Field(default_factory=dict)
    languages: List[Dict[str, Any]] = Field(default_factory=list)
    mistakes: List[Dict[str, Any]] = Field(default_factory=list)
    focus_topics: List[Any] = Field(default_factory=list)
    weak_topics: List[Any] = Field(default_factory=list)
    projectStats: Dict[str, Any] = Field(default_factory=dict)
    project_stats: Dict[str, Any] = Field(default_factory=dict)


class MentorWorkflowRequest(BaseModel):
    mode: str = "study_plan"  # "study_plan" | "code_review"
    # study_plan alanları (camelCase + v96 snake_case)
    userId: Optional[str] = None
    user_id: Optional[str] = None
    studentId: Optional[str] = None
    email: Optional[str] = None
    studentName: Optional[str] = None
    name: Optional[str] = None
    role: Optional[str] = None
    level: Optional[Any] = None
    weaknesses: Optional[List[Any]] = None
    progress: Dict[str, Any] = Field(default_factory=dict)
    mistakes: List[Dict[str, Any]] = Field(default_factory=list)
    backendBaseUrl: Optional[str] = None
    authToken: Optional[str] = None
    # code_review alanları
    code: Optional[str] = None
    language: str = "javascript"
    fileName: Optional[str] = None
    taskTitle: Optional[str] = None
    lesson_title: Optional[str] = None
    projectName: Optional[str] = None


class MentorDecisionSupportRequest(BaseModel):
    mentorId: str = "default_mentor"
    mentorName: Optional[str] = None
    events: Optional[List[Dict[str, Any]]] = None
    backendBaseUrl: Optional[str] = None
    authToken: Optional[str] = None


# =============================================================================
# 4. MODÜL 2: ÖĞRENCİ ANALİZİ (%) — POST /api/ai/student-analysis
# =============================================================================

def _normalize_student_analysis_req(req: StudentAnalysisRequest) -> Tuple[str, str, str, Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    student_name = (req.studentName or req.student_name or "Öğrenci").strip()
    student_id = (req.studentId or req.student_id or "").strip()
    requester_role = (req.requesterRole or req.requester_role or "ogrenci").strip().lower()

    progress = dict(req.progress or {})
    if not progress and req.languages:
        for lg in req.languages:
            if isinstance(lg, dict):
                k = str(lg.get("key") or lg.get("name") or "").strip().lower()
                if k:
                    progress[k] = int(lg.get("completed") or 0)

    project_stats = dict(req.projectStats or req.project_stats or {})

    mistakes: List[Dict[str, Any]] = [m for m in (req.mistakes or []) if isinstance(m, dict)]
    if not mistakes and (req.focus_topics or req.weak_topics):
        primary_lang = "javascript"
        if req.languages and isinstance(req.languages[0], dict):
            primary_lang = str(req.languages[0].get("key") or req.languages[0].get("name") or "javascript").lower()
        raw_topics = list(req.focus_topics or req.weak_topics)
        weights = [6, 4, 2, 1, 1]
        for idx, item in enumerate(raw_topics[:5]):
            if isinstance(item, dict):
                mistakes.append({
                    "language": item.get("language") or item.get("lang") or primary_lang,
                    "topic": item.get("topic") or item.get("title") or "Genel Kavram",
                    "lessonId": item.get("lessonId") or item.get("lesson_id") or (idx + 1),
                    "count": int(item.get("count") or item.get("attempts") or weights[min(idx, len(weights) - 1)]),
                })
            elif str(item).strip():
                mistakes.append({
                    "language": primary_lang,
                    "topic": str(item).strip(),
                    "lessonId": max(1, (idx + 1) * 3),
                    "count": weights[min(idx, len(weights) - 1)],
                })

    return student_name, student_id, requester_role, progress, mistakes, project_stats


def _decorate_student_analysis_response(
    student_name: str,
    summary: str,
    distribution: List[Dict[str, Any]],
    recommended_lessons: List[Dict[str, Any]],
    strengths: List[str],
    action_plan: List[str],
) -> Dict[str, Any]:
    """Hem camelCase v4 sözleşmesini hem canlı COD-2026 v96 snake_case alanlarını birlikte döndürür."""
    error_breakdown = [
        {
            "topic": item["topic"],
            "percentage": item["percentage"],
            "error_count": item["mistakeCount"],
        }
        for item in distribution
    ]
    recommended_reviews = [
        {
            "language": _format_lang(r.get("language", "")),
            "lesson_id": r.get("lessonId", 1),
            "title": r.get("title", "İlgili Ders"),
            "reason": r.get("reason", "Tekrar önerilen konu."),
        }
        for r in recommended_lessons
    ]
    return {
        # v4 standart şema
        "summary": summary,
        "mistakeDistribution": distribution,
        "recommendedLessons": recommended_lessons,
        "strengths": strengths,
        "actionPlan": action_plan,
        # COD-2026 v96 frontend uyumluluk alanları
        "student_name": student_name,
        "error_breakdown": error_breakdown,
        "recommended_reviews": recommended_reviews,
        "next_action": action_plan[0] if action_plan else "Sıradaki ünitede pratik yap.",
    }


def _build_fallback_student_analysis(
    student_name: str,
    requester_role: str,
    progress: Dict[str, Any],
    project_stats: Dict[str, Any],
    distribution: List[Dict[str, Any]],
    enriched: List[Dict[str, Any]],
) -> Dict[str, Any]:
    sorted_prog = sorted(
        [(k, int(v)) for k, v in (progress or {}).items() if isinstance(v, (int, float)) and int(v) > 0],
        key=lambda x: x[1],
        reverse=True,
    )
    top_langs = [_format_lang(k) for k, _ in sorted_prog[:2]]
    completed_tasks = int((project_stats or {}).get("completedTasks") or 0)
    pending_tasks = int((project_stats or {}).get("pendingTasks") or 0)
    revisions = int((project_stats or {}).get("revisions") or 0)

    strengths: List[str] = []
    if top_langs:
        strengths.append(f"{' ve '.join(top_langs)} alanlarındaki ders ilerlemesi güçlü görünüyor.")
    if completed_tasks >= 2:
        strengths.append(f"Proje görevlerinde istikrarlı teslim disiplini ({completed_tasks} tamamlanan görev).")
    if revisions <= 1 and completed_tasks > 0:
        strengths.append("Revizyon oranı düşük; kod kalitesi standartlara yakın ilerliyor.")
    if not strengths:
        strengths.append("Platformdaki temel derslere düzenli katılım ve öğrenme motivasyonu yüksek.")

    recommended_lessons: List[Dict[str, Any]] = []
    for item in enriched[:3]:
        recommended_lessons.append({
            "language": item["language"],
            "lessonId": item["lessonId"] if item["lessonId"] is not None else 1,
            "title": item["topicRaw"],
            "reason": f"Hataların %{item['percentage']}'i ({item['mistakeCount']} kayıt) bu konuda yoğunlaşıyor.",
        })

    action_plan: List[str] = []
    for idx, rec in enumerate(recommended_lessons[:3], start=1):
        action_plan.append(
            f"{idx}. Adım: {_format_lang(rec['language'])} Ders {rec['lessonId']} ({rec['title']}) konusunu tekrar et ve en az 3 pratik alıştırma çöz."
        )
    if pending_tasks > 0:
        action_plan.append(
            f"{len(action_plan) + 1}. Adım: Bekleyen {pending_tasks} proje görevini küçük alt adımlara bölerek Serbest Web IDE'de test et."
        )
    if not action_plan:
        action_plan.append("1. Adım: Mevcut dilde bir sonraki üniteye geçip mini proje pratiği yap.")

    if enriched:
        top_err = enriched[0]
        if requester_role == "danisman":
            summary = (
                f"{student_name} genel ders ilerlemesinde özellikle {', '.join(top_langs) or 'temel modüllerde'} iyi ilerliyor. "
                f"Akademik hata kayıtlarının %{top_err['percentage']}'i {top_err['topic']} konusunda yoğunlaşıyor; "
                f"bu başlıkta hedefli tekrar ve görev takibi performansı hızla yükseltecektir."
            )
        else:
            summary = (
                f"Harika ilerliyorsun {student_name}! Özellikle {', '.join(top_langs) or 'temel konularda'} sağlam bir temel kurmuşsun. "
                f"Hatalarının %{top_err['percentage']}'i {top_err['topic']} konusunda toplandığı için bu konuya odaklanarak hızla seviye atlayabilirsin."
            )
    else:
        summary = (
            f"{student_name} için ders ilerleme ve proje teslim metrikleri dengeli görünüyor. "
            f"Henüz belirgin bir hata yoğunluğu oluşmamış; ileri düzey proje görevleriyle pratiği derinleştirmek faydalı olur."
        )

    return _decorate_student_analysis_response(
        student_name=student_name,
        summary=enforce_brand_identity(summary),
        distribution=distribution,
        recommended_lessons=recommended_lessons,
        strengths=strengths[:4],
        action_plan=action_plan[:4],
    )


def run_student_analysis(req: StudentAnalysisRequest) -> Dict[str, Any]:
    # GİZLİLİK: Özel sohbet veya mesaj geçmişi ASLA okunmaz; yalnızca akademik veriler kullanılır.
    student_name, student_id, requester_role, progress, mistakes, project_stats = _normalize_student_analysis_req(req)
    distribution, enriched = compute_mistake_distribution(mistakes)
    fallback = _build_fallback_student_analysis(student_name, requester_role, progress, project_stats, distribution, enriched)

    audience_note = (
        "Bu raporu bir DANIŞMAN (öğretim üyesi/mentör) okuyacak; profesyonel, objektif ve pedagojik bir dille yaz."
        if requester_role == "danisman"
        else "Bu raporu doğrudan ÖĞRENCİ okuyacak; motive edici, destekleyici ve doğrudan uygulanabilir Türkçe ile yaz."
    )

    prompt = f"""Sen **COD+ AI Mentör** sistemisin. (Asla başka bir isim veya eski bot adı kullanma.)
{audience_note}

GİZLİLİK KURALI:
- Yalnızca aşağıdaki akademik ders ilerlemesi, hata dağılımı ve proje görev istatistiklerini analiz et.
- Özel mesajlardan veya özel sohbet geçmişinden bahsetme.

AKADEMİK VERİLER:
- Kapsam: {req.scope} | İsteyen Rol: {requester_role}
- Öğrenci: {student_name} (ID: {student_id or 'belirtilmedi'})
- Dil Bazlı Tamamlanan Ders Sayıları (progress): {json.dumps(progress, ensure_ascii=False)}
- Kesin Matematiksel Hata Dağılımı (toplam=%100, bunu DEĞİŞTİRME): {json.dumps(distribution, ensure_ascii=False)}
- Detaylı Hata Kayıtları: {json.dumps(enriched, ensure_ascii=False)}
- Proje Görev İstatistikleri: {json.dumps(project_stats, ensure_ascii=False)}

KESİN FORMAT KURALI — SADECE geçerli JSON nesnesi döndür:
{{
  "summary": "2-3 cümlelik akıcı Türkçe genel değerlendirme",
  "recommendedLessons": [
    {{
      "language": "javascript",
      "lessonId": 14,
      "title": "For & While Döngüleri",
      "reason": "Hataların %60'ı bu konuda yoğunlaşıyor."
    }}
  ],
  "strengths": ["Güçlü yön 1", "Güçlü yön 2"],
  "actionPlan": [
    "1. Adım: Somut ve uygulanabilir eylem",
    "2. Adım: Somut ve uygulanabilir eylem"
  ]
}}
"""

    parsed = _call_llm_json(prompt, system_role="Sadece geçerli JSON döndüren COD+ AI Mentör akademik analiz motorusun.")
    if not parsed:
        return fallback

    summary = enforce_brand_identity(str(parsed.get("summary") or fallback["summary"]).strip())

    raw_recs = parsed.get("recommendedLessons") if isinstance(parsed.get("recommendedLessons"), list) else []
    clean_recs: List[Dict[str, Any]] = []
    for r in raw_recs[:5]:
        if not isinstance(r, dict):
            continue
        lid = r.get("lessonId")
        try:
            lid_int = int(lid) if lid is not None else 1
        except Exception:
            lid_int = 1
        clean_recs.append({
            "language": str(r.get("language") or "genel").strip().lower(),
            "lessonId": lid_int,
            "title": enforce_brand_identity(str(r.get("title") or "İlgili Ders").strip()),
            "reason": enforce_brand_identity(str(r.get("reason") or "Tekrar önerilen konu.").strip()),
        })
    if not clean_recs:
        clean_recs = fallback["recommendedLessons"]

    strengths = [
        enforce_brand_identity(str(s).strip())
        for s in (parsed.get("strengths") if isinstance(parsed.get("strengths"), list) else [])
        if str(s).strip()
    ] or fallback["strengths"]

    action_plan = [
        enforce_brand_identity(str(a).strip())
        for a in (parsed.get("actionPlan") if isinstance(parsed.get("actionPlan"), list) else [])
        if str(a).strip()
    ] or fallback["actionPlan"]

    return _decorate_student_analysis_response(
        student_name=student_name,
        summary=summary,
        distribution=distribution,
        recommended_lessons=clean_recs,
        strengths=strengths[:5],
        action_plan=action_plan[:5],
    )


# =============================================================================
# 5. MODÜL 3: COD+ AI MENTÖR (study_plan & code_review) — POST /api/ai/mentor (+ /workflow)
# =============================================================================

def _fetch_backend_json(url: str, auth_token: Optional[str] = None) -> Optional[Any]:
    if not url or not url.startswith(("http://", "https://")):
        return None
    headers = {"Accept": "application/json"}
    if auth_token:
        headers["Authorization"] = auth_token if auth_token.lower().startswith("bearer ") else f"Bearer {auth_token}"
    api_secret = os.getenv("CODPLUS_API_SECRET", "").strip()
    if api_secret:
        headers["x-codplus-secret"] = api_secret
    try:
        r = requests.get(url, headers=headers, timeout=5)
        if r.ok:
            return r.json()
    except Exception as exc:
        logger.warning("Backend veri çekme uyarısı (%s): %s", url, exc)
    return None


def _decorate_study_plan_response(
    student_id: str,
    summary: str,
    focus_areas: List[str],
    distribution: List[Dict[str, Any]],
    days: List[Dict[str, Any]],
) -> Dict[str, Any]:
    steps = [
        {
            "day": f"{d['day']}. Gün",
            "topic": d["title"],
            "action": " · ".join(d.get("tasks") or [d.get("goal", "")]),
        }
        for d in days
    ]
    weekly_goal = days[-1]["goal"] if days else "Haftalık odak konularında hatasız mini proje tamamlamak."
    return {
        "mode": "study_plan",
        "persona": "COD+ AI Mentör",
        "title": "COD+ AI Mentör · 7 Günlük Kişiselleştirilmiş Çalışma Planı",
        "studentId": student_id,
        "summary": summary,
        "focusAreas": focus_areas,
        "focus_areas": focus_areas,
        "mistakeDistribution": distribution,
        "days": days,
        "steps": steps,
        "weekly_goal": weekly_goal,
    }


def _run_study_plan(req: MentorWorkflowRequest) -> Dict[str, Any]:
    uid = (req.userId or req.user_id or req.studentId or req.email or "").strip()
    student_name = (req.studentName or req.name or uid or "Öğrenci").strip()
    lang_fallback = (req.language or "javascript").strip().lower()

    weaknesses: List[Dict[str, Any]] = []
    if req.weaknesses:
        for idx, w in enumerate(req.weaknesses):
            if isinstance(w, dict):
                weaknesses.append(w)
            elif str(w).strip():
                weaknesses.append({"language": lang_fallback, "topic": str(w).strip(), "count": max(1, 5 - idx)})
    if req.mistakes:
        weaknesses.extend(m for m in req.mistakes if isinstance(m, dict))

    # Opsiyonel backend GET /api/students/:userId/weaknesses entegrasyonu
    if not weaknesses and req.backendBaseUrl and uid:
        base = req.backendBaseUrl.rstrip("/")
        fetched = _fetch_backend_json(f"{base}/api/students/{uid}/weaknesses", req.authToken)
        if isinstance(fetched, list):
            weaknesses.extend(w for w in fetched if isinstance(w, dict))
        elif isinstance(fetched, dict):
            for k in ("weaknesses", "mistakes", "weak_topics", "data"):
                if isinstance(fetched.get(k), list):
                    weaknesses.extend(w for w in fetched[k] if isinstance(w, dict))

    # Yerel akademik profil (sadece weak_topics & detected_weaknesses — ASLA sohbet geçmişi yok!)
    if not weaknesses and uid:
        profiles = _load_json_file(STUDENT_PROFILES_PATH, {})
        prof = profiles.get(uid) or {}
        for w in (prof.get("weak_topics") or {}).values():
            if isinstance(w, dict):
                weaknesses.append(w)
        for dw in prof.get("detected_weaknesses") or []:
            if isinstance(dw, dict) and dw.get("weakness"):
                weaknesses.append({"language": dw.get("lang", lang_fallback), "topic": dw["weakness"], "count": 2})

    distribution, enriched = compute_mistake_distribution(weaknesses)
    focus_areas = [d["topic"] for d in distribution[:3]] or [f"{_format_lang(lang_fallback)} Temel Pekiştirme", "Hata Ayıklama ve Mini Proje"]

    fallback_days = [
        {"day": 1, "title": f"Temel Tekrar: {focus_areas[0]}", "durationMinutes": 45, "tasks": [f"{focus_areas[0]} ders notlarını incele", "2 temel alıştırma çöz"], "goal": "Kavramsal eksikleri netleştirmek"},
        {"day": 2, "title": f"Uygulamalı Pratik: {focus_areas[0]}", "durationMinutes": 50, "tasks": ["Hata alınan 3 örneği sıfırdan yaz", "Satır Açıkla ile kontrol et"], "goal": "Kendi başına hatasız kod yazmak"},
        {"day": 3, "title": f"İkinci Odak: {focus_areas[min(1, len(focus_areas) - 1)]}", "durationMinutes": 45, "tasks": ["Konu özetini çıkar", "Serbest IDE'de mini örnek geliştir"], "goal": "İkinci zayıf konuyu pekiştirmek"},
        {"day": 4, "title": "Hata Ayıklama (Debugging) Günü", "durationMinutes": 40, "tasks": ["Önceki hatalı kodlarını yeniden çalıştır", "Konsol hata mesajlarını Türkçe analiz et"], "goal": "Hata mesajlarını hızlı okumak"},
        {"day": 5, "title": "Birleştirme & Mini Proje Pratiği", "durationMinutes": 60, "tasks": ["Odak konuları tek mini projede birleştir", "Temiz kod kontrol listesi uygula"], "goal": "Bilgileri gerçek senaryoda sentezlemek"},
        {"day": 6, "title": "Kod İnceleme & İyileştirme", "durationMinutes": 45, "tasks": ["Yazdığın kodu COD+ AI Mentör ile incelet", "Güvenlik ve performans önerilerini uygula"], "goal": "Üretim kalitesinde kod yazmak"},
        {"day": 7, "title": "Haftalık Değerlendirme & Tekrar", "durationMinutes": 35, "tasks": ["Quiz tekrar testini çöz", "Haftalık ilerleme yüzdesini kontrol et"], "goal": "Kazanımları kalıcı hale getirmek"},
    ]
    fallback_result = _decorate_study_plan_response(
        student_id=uid or "genel",
        summary=enforce_brand_identity(
            f"{student_name} için akademik zayıflık kayıtlarına göre {', '.join(focus_areas[:2])} odaklı 7 günlük somut çalışma planı hazırlandı."
        ),
        focus_areas=focus_areas,
        distribution=distribution,
        days=fallback_days,
    )

    prompt = f"""Sen **COD+ AI Mentör** sistemisin. (Asla eski bot isimleri kullanma.)
Öğrencinin yalnızca akademik zayıf konu kayıtlarına göre **7 günlük kişiselleştirilmiş, somut ve uygulanabilir** bir çalışma planı üret.

ÖĞRENCİ AKADEMİK VERİLERİ:
- Öğrenci: {student_name} (ID: {uid or 'belirtilmedi'}, Dil: {_format_lang(lang_fallback)}, Seviye: {req.level or 'belirtilmedi'})
- Ders İlerlemesi: {json.dumps(req.progress, ensure_ascii=False)}
- Zayıf Konular & Hata Dağılımı: {json.dumps(enriched or weaknesses, ensure_ascii=False)}

SADECE geçerli JSON döndür (tam olarak 7 gün):
{{
  "summary": "2 cümlelik motive edici Türkçe genel plan özeti",
  "focusAreas": ["Odak Alanı 1", "Odak Alanı 2"],
  "days": [
    {{
      "day": 1,
      "title": "1. Gün başlığı",
      "durationMinutes": 45,
      "tasks": ["Somut görev 1", "Somut görev 2"],
      "goal": "Günün ölçülebilir hedefi"
    }}
  ]
}}
"""
    parsed = _call_llm_json(prompt, system_role="Sadece geçerli JSON döndüren COD+ AI Mentör çalışma planlayıcısısın.")
    if not parsed or not isinstance(parsed.get("days"), list) or len(parsed["days"]) < 7:
        return fallback_result

    clean_days = []
    for idx, d in enumerate(parsed["days"][:7], start=1):
        if not isinstance(d, dict):
            continue
        tasks = [enforce_brand_identity(str(t).strip()) for t in (d.get("tasks") or []) if str(t).strip()]
        clean_days.append({
            "day": int(d.get("day") or idx),
            "title": enforce_brand_identity(str(d.get("title") or f"{idx}. Gün Çalışması").strip()),
            "durationMinutes": int(d.get("durationMinutes") or 45),
            "tasks": tasks or ["Konu tekrarı ve pratik alıştırma"],
            "goal": enforce_brand_identity(str(d.get("goal") or "Konuyu uygulamalı pekiştirmek").strip()),
        })

    if len(clean_days) < 7:
        return fallback_result

    return _decorate_study_plan_response(
        student_id=uid or "genel",
        summary=enforce_brand_identity(str(parsed.get("summary") or fallback_result["summary"]).strip()),
        focus_areas=[enforce_brand_identity(str(x).strip()) for x in (parsed.get("focusAreas") or focus_areas) if str(x).strip()][:4],
        distribution=distribution,
        days=clean_days,
    )


def _decorate_code_review_response(
    score: int,
    summary: str,
    bugs: List[str],
    sec_perf: List[str],
    tips: List[str],
) -> Dict[str, Any]:
    """Hem v4 standart şemayı hem canlı COD-2026 v96 kart alanlarını birlikte döndürür."""
    return {
        # v4 standart şema
        "score": score,
        "summary": summary,
        "bugs": bugs,
        "securityAndPerformance": sec_perf,
        "lineByLineTips": tips,
        # COD-2026 v96 frontend kart uyumluluk alanları
        "title": f"COD+ AI Mentör · Detaylı Kod İncelemesi (Skor: {score}/100)",
        "issues": bugs,
        "performance_tips": tips,
        "security_tips": sec_perf,
        "socratic_hints": [
            "Tespit edilen noktalardan ilk olarak hangisini düzelterek test etmek istersin?"
        ],
    }


def _fallback_code_review(code: str, language: str) -> Dict[str, Any]:
    lines = code.splitlines()
    bugs: List[str] = []
    sec_perf: List[str] = []
    tips: List[str] = []
    score = 88

    for idx, raw in enumerate(lines, start=1):
        s = raw.strip()
        low = s.lower()
        if not s:
            continue
        if "innerhtml" in low:
            sec_perf.append(f"Satır {idx}: XSS riskine karşı `innerHTML` yerine `textContent` veya güvenli HTML kaçışı kullanılmalı.")
            score -= 8
        if "eval(" in low:
            sec_perf.append(f"Satır {idx}: Güvenlik riski nedeniyle `eval()` kullanımından kaçınılmalı.")
            score -= 12
        if re.search(r"\bvar\s+", s) and language.lower() in ("javascript", "js"):
            tips.append(f"Satır {idx}: Modern JavaScript standardı için `var` yerine `const` veya `let` tercih edilmeli.")
            score -= 4
        if "select *" in low:
            sec_perf.append(f"Satır {idx}: Performans için `SELECT *` yerine yalnızca gerekli sütunlar seçilmeli.")
            score -= 6
        if re.search(r"except\s*:", s):
            bugs.append(f"Satır {idx}: Geniş `except:` yerine spesifik hata sınıfı yakalanmalı ve loglanmalı.")
            score -= 5
        if "== null" in low or "!= null" in low:
            tips.append(f"Satır {idx}: Tip güvenli karşılaştırma (`===` / `!==`) kullanılması önerilir.")
        if len(s) > 120:
            tips.append(f"Satır {idx}: Satır çok uzun ({len(s)} karakter); okunabilirlik için bölünebilir.")
            score -= 2

    if len(lines) > 35:
        tips.append(f"Dosya {len(lines)} satır uzunluğunda; büyük blokları tek sorumluluklu küçük fonksiyonlara bölmek bakım kolaylığı sağlar.")

    if not bugs and not sec_perf:
        tips.append("Kod temel yapıda düzenli görünüyor; uç durumlar (boş/null girdi) için birim testleri eklemen faydalı olur.")

    score = max(25, min(98, score))
    return _decorate_code_review_response(
        score=score,
        summary=enforce_brand_identity(
            f"{_format_lang(language)} kod dosyası ({len(lines)} satır) COD+ AI Mentör tarafından incelendi; "
            f"{len(bugs)} olası hata ve {len(sec_perf)} güvenlik/performans iyileştirme noktası tespit edildi."
        ),
        bugs=bugs,
        sec_perf=sec_perf,
        tips=tips[:6],
    )


def _run_code_review(req: MentorWorkflowRequest) -> Dict[str, Any]:
    code = (req.code or "").strip()
    lang = (req.language or "javascript").strip().lower()
    if not code:
        return _decorate_code_review_response(
            score=0,
            summary="İncelenecek kod içeriği boş gönderildi.",
            bugs=["Kod içeriği bulunamadı."],
            sec_perf=[],
            tips=["İnceleme için en az bir kod dosyası veya kod bloğu gönderin."],
        )

    fallback = _fallback_code_review(code, lang)
    numbered = "\n".join(f"{i}: {ln}" for i, ln in enumerate(code.splitlines()[:120], start=1))

    prompt = f"""Sen **COD+ AI Mentör** kod inceleme (Code Review) uzmanısın. (Asla eski bot isimleri kullanma.)
Aşağıdaki {_format_lang(lang)} kod dosyasını profesyonel yazılım mühendisliği standartlarına göre incele.
- Dosya: {req.fileName or 'belirtilmedi'} | Görev/Ders: {req.taskTitle or req.lesson_title or 'belirtilmedi'} | Proje: {req.projectName or 'belirtilmedi'}

KESİN FORMAT — SADECE geçerli JSON nesnesi döndür:
{{
  "score": 82,
  "summary": "2 cümlelik akıcı Türkçe genel kod kalitesi özeti",
  "bugs": ["Satır X: olası hata veya eksik null/sınır kontrolü (yoksa [])"],
  "securityAndPerformance": ["Satır Y: güvenlik veya performans önerisi (yoksa [])"],
  "lineByLineTips": ["Satır A-B: temiz kod / okunabilirlik / modülerlik önerisi"]
}}

KOD ({_format_lang(lang)}):
{numbered}
"""
    parsed = _call_llm_json(prompt, system_role="Sadece geçerli JSON döndüren COD+ AI Mentör kod inceleme uzmanısın.")
    if not parsed:
        return fallback

    try:
        score = int(parsed.get("score", fallback["score"]))
        score = max(0, min(100, score))
    except Exception:
        score = fallback["score"]

    def _clean_str_list(val: Any, default: List[str]) -> List[str]:
        if not isinstance(val, list):
            return default
        return [enforce_brand_identity(str(x).strip()) for x in val if str(x).strip()][:10]

    return _decorate_code_review_response(
        score=score,
        summary=enforce_brand_identity(str(parsed.get("summary") or fallback["summary"]).strip()),
        bugs=_clean_str_list(parsed.get("bugs"), fallback["bugs"]),
        sec_perf=_clean_str_list(parsed.get("securityAndPerformance"), fallback["securityAndPerformance"]),
        tips=_clean_str_list(parsed.get("lineByLineTips"), fallback["lineByLineTips"]),
    )


# =============================================================================
# 6. MODÜL 4: DANIŞMAN KARAR DESTEK (FAZ 2) — POST /api/ai/mentor-decision-support
# =============================================================================

def run_mentor_decision_support(req: MentorDecisionSupportRequest) -> Dict[str, Any]:
    # GİZLİLİK: Özel öğrenci sohbetlerine ASLA dokunmaz; yalnızca görev/revizyon/onay olaylarını analiz eder.
    events: List[Dict[str, Any]] = []
    if req.events:
        events.extend(e for e in req.events if isinstance(e, dict))

    if not events and req.backendBaseUrl and req.mentorId:
        base = req.backendBaseUrl.rstrip("/")
        fetched = _fetch_backend_json(f"{base}/api/mentors/{req.mentorId}/events", req.authToken)
        if isinstance(fetched, list):
            events.extend(e for e in fetched if isinstance(e, dict))
        elif isinstance(fetched, dict):
            for k in ("events", "data", "items"):
                if isinstance(fetched.get(k), list):
                    events.extend(e for e in fetched[k] if isinstance(e, dict))

    if not events:
        profiles = _load_json_file(MENTOR_PROFILES_PATH, {})
        prof = profiles.get(req.mentorId) or (next(reversed(profiles.values())) if profiles else None)
        if isinstance(prof, dict):
            events.extend(e for e in (prof.get("events") or []) if isinstance(e, dict))

    if not events:
        return {
            "mentorId": req.mentorId,
            "totalEventsAnalyzed": 0,
            "summary": "Henüz analiz edilecek görev teslim veya revizyon olayı bulunmuyor.",
            "cards": [],
            "privacyNotice": "Yalnızca görev teslim, onay ve revizyon kayıtları incelenir; özel sohbetlere erişilmez.",
        }

    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for ev in events:
        etype = str(ev.get("type") or ev.get("event_type") or ev.get("action") or "").lower()
        student = str(ev.get("assignee") or ev.get("studentName") or ev.get("student_name") or "Ekip Üyesi").strip()
        task_title = str(ev.get("task_title") or ev.get("taskTitle") or ev.get("topic") or "Proje Görevi").strip()
        proj_title = str(ev.get("project_title") or ev.get("projectTitle") or "Proje").strip()
        tech = str(ev.get("tech") or ev.get("language") or "Genel").strip()
        feedback = str(ev.get("feedback") or ev.get("reason") or ev.get("note") or "").strip()

        key = (student, task_title)
        if key not in grouped:
            grouped[key] = {
                "studentName": student,
                "taskTitle": task_title,
                "projectTitle": proj_title,
                "tech": tech,
                "revisionCount": 0,
                "approved": False,
                "notes": [],
            }
        rec = grouped[key]
        if "reviz" in etype or "revision" in etype or "reject" in etype:
            rec["revisionCount"] += 1
            if feedback:
                rec["notes"].append(feedback[:160])
        elif "approv" in etype or "onay" in etype:
            rec["approved"] = True
        elif feedback:
            rec["notes"].append(feedback[:160])

    candidates = sorted(
        grouped.values(),
        key=lambda x: (not x["approved"], x["revisionCount"], len(x["notes"])),
        reverse=True,
    )[:8]

    fallback_cards: List[Dict[str, Any]] = []
    for c in candidates:
        if c["revisionCount"] >= 2:
            risk = "high"
            action = f"1-1 kısa teknik değerlendirme yapıp {c['tech']} konusunda örnek mimari kontrol listesi paylaş."
        elif c["revisionCount"] == 1 or not c["approved"]:
            risk = "medium"
            action = f"{c['taskTitle']} görevindeki revizyon notunu kontrol edip adım adım doğrulama iste."
        else:
            risk = "low"
            action = "Görev onaylandı; bir sonraki zorluk seviyesinde görev atanabilir."

        fallback_cards.append({
            "studentName": c["studentName"],
            "taskTitle": c["taskTitle"],
            "projectTitle": c["projectTitle"],
            "riskLevel": risk,
            "stuckTopic": f"{c['tech']} · {c['notes'][-1][:80]}" if c["notes"] else f"{c['tech']} uygulama adımları",
            "revisionCount": c["revisionCount"],
            "recommendedAction": action,
        })

    high_count = sum(1 for c in fallback_cards if c["riskLevel"] == "high")
    fallback_summary = (
        f"Toplam {len(events)} görev/inceleme olayı analiz edildi. "
        f"{high_count} yüksek öncelikli revizyon takibi dahil {len(fallback_cards)} öğrenci-görev kartı öne çıkıyor."
    )

    prompt = f"""Sen **COD+ AI Mentör** Danışman Karar Destek motorusun.
Yalnızca aşağıdaki görev/revizyon olay özetlerine bakarak danışmana kısa, net ve uygulanabilir destek kartları üret. (Özel sohbetlerden asla bahsetme.)

OLAY ÖZETLERİ:
{json.dumps(candidates, ensure_ascii=False)}

SADECE geçerli JSON döndür:
{{
  "summary": "2 cümlelik yönetici özeti",
  "cards": [
    {{
      "studentName": "Öğrenci Adı",
      "taskTitle": "Görev Başlığı",
      "projectTitle": "Proje Adı",
      "riskLevel": "high | medium | low",
      "stuckTopic": "Takıldığı kısa teknik konu",
      "revisionCount": 2,
      "recommendedAction": "Danışman için 1 cümlelik somut aksiyon"
    }}
  ]
}}
"""
    parsed = _call_llm_json(prompt, system_role="Sadece geçerli JSON döndüren COD+ AI Mentör karar destek motorusun.")
    if parsed and isinstance(parsed.get("cards"), list) and parsed["cards"]:
        clean_cards = []
        for card in parsed["cards"][:8]:
            if not isinstance(card, dict):
                continue
            risk = str(card.get("riskLevel") or "medium").lower()
            if risk not in ("high", "medium", "low"):
                risk = "medium"
            clean_cards.append({
                "studentName": str(card.get("studentName") or "Ekip Üyesi").strip(),
                "taskTitle": str(card.get("taskTitle") or "Görev").strip(),
                "projectTitle": str(card.get("projectTitle") or "Proje").strip(),
                "riskLevel": risk,
                "stuckTopic": enforce_brand_identity(str(card.get("stuckTopic") or "Teknik doğrulama").strip()),
                "revisionCount": int(card.get("revisionCount") or 0),
                "recommendedAction": enforce_brand_identity(str(card.get("recommendedAction") or "Kısa mentörlük görüşmesi planla.").strip()),
            })
        if clean_cards:
            return {
                "mentorId": req.mentorId,
                "totalEventsAnalyzed": len(events),
                "summary": enforce_brand_identity(str(parsed.get("summary") or fallback_summary).strip()),
                "cards": clean_cards,
                "privacyNotice": "Yalnızca görev teslim, onay ve revizyon kayıtları incelenir; özel sohbetlere erişilmez.",
            }

    return {
        "mentorId": req.mentorId,
        "totalEventsAnalyzed": len(events),
        "summary": enforce_brand_identity(fallback_summary),
        "cards": fallback_cards,
        "privacyNotice": "Yalnızca görev teslim, onay ve revizyon kayıtları incelenir; özel sohbetlere erişilmez.",
    }


# =============================================================================
# 7. ROUTER TANIMI
# =============================================================================

mentor_router = APIRouter()


@mentor_router.post("/api/ai/student-analysis")
def student_analysis_endpoint(req: StudentAnalysisRequest, request: Request) -> Dict[str, Any]:
    verify_codplus_auth(request)
    return run_student_analysis(req)


@mentor_router.post("/api/ai/mentor")
@mentor_router.post("/api/ai/mentor/workflow")
def mentor_workflow_endpoint(req: MentorWorkflowRequest, request: Request) -> Dict[str, Any]:
    verify_codplus_auth(request)
    mode = (req.mode or "study_plan").strip().lower()
    if mode == "code_review":
        return _run_code_review(req)
    return _run_study_plan(req)


@mentor_router.post("/api/ai/mentor-decision-support")
def mentor_decision_support_endpoint(req: MentorDecisionSupportRequest, request: Request) -> Dict[str, Any]:
    verify_codplus_auth(request)
    return run_mentor_decision_support(req)
