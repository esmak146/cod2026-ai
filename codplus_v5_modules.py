"""
COD+ 2026 — v5.0.0 Yeni Yetenek Modülleri:
1. POST /api/ai/analyze-motivation       (5'li Likert Motivasyon, Öz-Yeterlilik & Bilişsel Yük Analizi)
2. POST /api/ai/generate-review-variant  (Akıllı Tekrar Modu — Dinamik Senaryo & Quiz Varyant Üretici, 0 Spoiler)
3. POST /api/ai/analyze-practice         (Oyun & Alıştırma Arenası + 1v1 Düello Analizi)
4. POST /api/ai/review-project-code      (Proje & GitHub Commit 3 Maddelik Sokratik Kod İncelemesi, 0 Spoiler)

Canlı Backend Varsayılanı: https://codplus-2026-api.onrender.com
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from codplus_mentor_modules import (
    _call_llm_json,
    _format_lang,
    enforce_brand_identity,
    verify_codplus_auth,
)

logger = logging.getLogger("cod2026_ai.v5")

DEFAULT_BACKEND_URL = os.getenv("CODPLUS_BACKEND_URL", "https://codplus-2026-api.onrender.com").strip().rstrip("/")
VALID_ARENA_MODES = ("quiz", "match", "tools", "duel")


# =============================================================================
# PYDANTIC ŞEMALARI
# =============================================================================

class AnalyzeMotivationRequest(BaseModel):
    userId: Optional[str] = None
    user_id: Optional[str] = None
    language: str = "html"
    preTest: Optional[Dict[str, Any]] = None
    postTest: Optional[Dict[str, Any]] = None
    recentMistakes: List[Any] = Field(default_factory=list)
    completedLessons: List[Any] = Field(default_factory=list)


class ReviewVariantRequest(BaseModel):
    language: str = "html"
    lessonId: int = 1
    lessonTitle: str = "Temel Kavramlar"
    topicSummary: str = ""
    difficulty: str = "orta"  # kolay | orta | zor
    previousQuestion: Optional[str] = None


class AnalyzePracticeRequest(BaseModel):
    language: str = "html"
    mode: str = "quiz"  # quiz | match | tools | duel
    score: int = 0
    target: int = 10
    wrongTopics: List[str] = Field(default_factory=list)
    isTimed: bool = False


class ReviewProjectCodeRequest(BaseModel):
    language: str = "javascript"
    projectTitle: str = "COD+ Proje"
    taskTitle: str = "Proje Görevi"
    codeSnippet: str = ""
    commitUrl: Optional[str] = None


# =============================================================================
# YARDIMCI FONKSİYONLAR
# =============================================================================

def _strip_spoiler_code(text: str) -> str:
    """0-spoiler kuralı: Fenced kod bloklarını metinden temizler."""
    cleaned = (text or "").strip()
    if "```" in cleaned:
        cleaned = re.sub(r"```.*?```", "", cleaned, flags=re.S).strip()
    return enforce_brand_identity(cleaned)


def _safe_float(d: Optional[Dict[str, Any]], *keys: str) -> Optional[float]:
    if not isinstance(d, dict):
        return None
    for k in keys:
        if d.get(k) is not None:
            try:
                return round(float(d[k]), 2)
            except Exception:
                pass
    return None


def _extract_lesson_ids(items: List[Any], default_ids: List[int]) -> List[int]:
    ids: List[int] = []
    for item in items or []:
        if isinstance(item, int) and item > 0:
            ids.append(item)
        elif isinstance(item, str) and item.isdigit():
            ids.append(int(item))
        elif isinstance(item, dict):
            for k in ("lessonId", "lesson_id", "id"):
                val = item.get(k)
                if isinstance(val, int) and val > 0:
                    ids.append(val)
                    break
                if isinstance(val, str) and val.isdigit():
                    ids.append(int(val))
                    break
    unique: List[int] = []
    for x in ids:
        if x not in unique:
            unique.append(x)
    return unique[:4] if unique else default_ids


def _pick_arena_mode(m_score: Optional[float], se_score: Optional[float], c_score: Optional[float], completed_count: int) -> str:
    if c_score is not None and c_score < 3.0:
        return "match"  # Kavram-kod eşleştirme bilişsel yükü düşürür
    if se_score is not None and se_score < 3.0:
        return "tools"  # Dil & editör kültürüyle özgüven inşası
    if m_score is not None and m_score < 3.0:
        return "duel" if completed_count >= 5 else "quiz"  # Oyunlaştırma & heyecan
    return "duel" if completed_count >= 10 else "quiz"


# =============================================================================
# 1B. MOTİVASYON & ÖZ-YETERLİLİK ANALİZİ — POST /api/ai/analyze-motivation
# =============================================================================

def run_analyze_motivation(req: AnalyzeMotivationRequest) -> Dict[str, Any]:
    lang = _format_lang(req.language)
    pre = req.preTest or {}
    post = req.postTest or {}
    active = post if post else pre

    m_pre = _safe_float(pre, "motivation_score", "motivationScore")
    se_pre = _safe_float(pre, "self_efficacy_score", "selfEfficacyScore")
    c_pre = _safe_float(pre, "comprehension_score", "comprehensionScore")
    ov_pre = _safe_float(pre, "overall_score", "overallScore")

    m_post = _safe_float(post, "motivation_score", "motivationScore")
    se_post = _safe_float(post, "self_efficacy_score", "selfEfficacyScore")
    c_post = _safe_float(post, "comprehension_score", "comprehensionScore")
    ov_post = _safe_float(post, "overall_score", "overallScore")

    m_cur = m_post if m_post is not None else m_pre
    se_cur = se_post if se_post is not None else se_pre
    c_cur = c_post if c_post is not None else c_pre

    completed_ids = _extract_lesson_ids(req.completedLessons, [])
    mistake_ids = _extract_lesson_ids(req.recentMistakes, [1, 2])
    rec_lessons = mistake_ids[:3] if mistake_ids else (completed_ids[:2] if completed_ids else [1, 2])
    rec_arena = _pick_arena_mode(m_cur, se_cur, c_cur, len(completed_ids))

    # Ön-test → Son-test matematiksel değişim
    deltas: List[str] = []
    if pre and post:
        if m_pre is not None and m_post is not None:
            deltas.append(f"İçsel Motivasyon {m_pre:.2f} → {m_post:.2f} ({m_post - m_pre:+.2f})")
        if se_pre is not None and se_post is not None:
            deltas.append(f"Öz-Yeterlilik {se_pre:.2f} → {se_post:.2f} ({se_post - se_pre:+.2f})")
        if c_pre is not None and c_post is not None:
            deltas.append(f"Dersi Anlama {c_pre:.2f} → {c_post:.2f} ({c_post - c_pre:+.2f})")
        pre_post_default = "Ön-testten son-teste ölçüm değişimi: " + "; ".join(deltas) + "." if deltas else "Ön-test ve son-test kayıtları birlikte değerlendirildi."
    elif pre:
        pre_post_default = "Yalnızca ön-test (pre_test) kaydı mevcut; ünite/modül sonunda son-test tamamlandığında gelişim farkı hesaplanacaktır."
    else:
        pre_post_default = "Ölçek verisi tek aşamalı olarak değerlendirildi; ön-test/son-test çifti tamamlandığında kıyaslama açılır."

    low_flags: List[str] = []
    if se_cur is not None and se_cur < 3.0:
        low_flags.append("öz-yeterlilik (<3.0) küçük adımlar ve yüksek cesaretlendirme gerektiriyor")
    if m_cur is not None and m_cur < 3.0:
        low_flags.append("motivasyon (<3.0) XP/Elmas/Arena oyunlaştırma desteği gerektiriyor")
    if c_cur is not None and c_cur < 3.0:
        low_flags.append("anlama/bilişsel yük (<3.0) sade ve tek kavramlı anlatım gerektiriyor")

    fallback_summary = (
        f"{lang} öğrenim sürecinde öğrencinin 5'li Likert ölçek skorları incelendi "
        f"(Motivasyon: {m_cur if m_cur is not None else '-'}, Öz-Yeterlilik: {se_cur if se_cur is not None else '-'}, "
        f"Anlama: {c_cur if c_cur is not None else '-'}). "
        + (f"Öncelikli pedagojik odak: {', '.join(low_flags)}. " if low_flags else "Genel algılanan yeterlilik ve motivasyon dengeli görünüyor. ")
        + f"Akıllı Tekrar Modu'nda {', '.join(str(x) for x in rec_lessons)}. dersleri pekiştirip Alıştırma Arenası'nda '{rec_arena}' moduyla pratik yapması önerilir."
    )
    fallback_advisor = (
        f"Öğrencinin {lang} ölçek profilinde "
        + (f"{', '.join(low_flags)} dikkat çekiyor; " if low_flags else "motivasyon ve öz-yeterlilik düzeyi olumlu seyrediyor; ")
        + f"tekrar dersleri ({', '.join(str(x) for x in rec_lessons)}) ve '{rec_arena}' arenası önerildi."
    )

    prompt = f"""Sen **COD+ AI Mentör** eğitim psikolojisi ve yazılım pedagojisi uzmanısın. (Eski bot isimleri kullanma, 0 spoiler kuralına uy.)
Öğrencinin 5'li Likert Motivasyon & Öz-Yeterlilik ölçeği (1.00-5.00) sonuçlarını analiz et.

VERİLER:
- Dil: {lang} | Kullanıcı: {req.userId or req.user_id or 'Öğrenci'}
- Ön-Test (pre_test): {json.dumps(pre, ensure_ascii=False)}
- Son-Test (post_test): {json.dumps(post, ensure_ascii=False)}
- Hesaplanan Değişim: {pre_post_default}
- Son Hatalar: {json.dumps(req.recentMistakes[:8], ensure_ascii=False)}
- Tamamlanan Dersler: {json.dumps(req.completedLessons[:15], ensure_ascii=False)}
- Önerilen Ders ID Adayları: {rec_lessons} | Önerilen Arena Modu Adayı: {rec_arena}

PEDAGOJİK EŞİKLER:
- self_efficacy_score < 3.0 → küçük adımlar, yüksek cesaretlendirme
- motivation_score < 3.0 → XP, Elmas, Alıştırma Arenası ve proje başarısı vurgusu
- comprehension_score < 3.0 → bilişsel yükü düşürme (Sweller, 2011), sade tek kavram odak

SADECE geçerli JSON döndür:
{{
  "summary": "Öğrencinin motivasyon, öz-yeterlilik ve anlama gelişimi hakkında 3-4 cümlelik akıcı Türkçe pedagojik analiz",
  "prePostInsight": "Ön-testten son-teste sayısal ve pedagojik değişim yorumu",
  "recommendedReviewLessons": [1, 2],
  "recommendedArenaMode": "quiz",
  "advisorNote": "Danışman hocanın panelde göreceği 1-2 cümlelik profesyonel akademik özet"
}}
"""
    parsed = _call_llm_json(prompt, system_role="Sadece geçerli JSON döndüren COD+ AI Mentör pedagojik analiz motorusun.")
    if not parsed:
        return {
            "summary": enforce_brand_identity(fallback_summary),
            "prePostInsight": enforce_brand_identity(pre_post_default),
            "recommendedReviewLessons": rec_lessons,
            "recommendedArenaMode": rec_arena,
            "advisorNote": enforce_brand_identity(fallback_advisor),
        }

    arena = str(parsed.get("recommendedArenaMode") or rec_arena).strip().lower()
    if arena not in VALID_ARENA_MODES:
        arena = rec_arena

    llm_lessons = _extract_lesson_ids(
        parsed.get("recommendedReviewLessons") if isinstance(parsed.get("recommendedReviewLessons"), list) else [],
        rec_lessons,
    )

    return {
        "summary": _strip_spoiler_code(str(parsed.get("summary") or fallback_summary)),
        "prePostInsight": _strip_spoiler_code(str(parsed.get("prePostInsight") or pre_post_default)),
        "recommendedReviewLessons": llm_lessons,
        "recommendedArenaMode": arena,
        "advisorNote": _strip_spoiler_code(str(parsed.get("advisorNote") or fallback_advisor)),
    }


# =============================================================================
# 2. AKILLI TEKRAR MODU (DİNAMİK VARYANT ÜRETİCİ) — POST /api/ai/generate-review-variant
# =============================================================================

def run_generate_review_variant(req: ReviewVariantRequest) -> Dict[str, Any]:
    lang = _format_lang(req.language)
    diff = (req.difficulty or "orta").strip().lower()
    if diff not in ("kolay", "orta", "zor"):
        diff = "orta"

    fallback = {
        "scenarioTitle": f"{lang} Uygulamalı Tekrar: {req.lessonTitle}",
        "scenarioPrompt": (
            f"Bir kampüs proje panosu modülü geliştirdiğini düşün; '{req.lessonTitle}' konusunda öğrendiğin temel kuralı "
            f"kullanarak kendi {lang} kodunu hatasız biçimde oluştur."
        ),
        "quiz": {
            "question": f"{lang} dilinde '{req.lessonTitle}' konusunu uygularken en sık hataya yol açan temel ihmal aşağıdakilerden hangisidir?",
            "options": [
                "İlgili yapının sözdizimi veya açılış/kapanış kuralını eksik bırakmak",
                "Açıklayıcı ve anlamlı isimlendirme kullanmak",
                "Kodu küçük ve okunabilir bloklara ayırmak",
                "Çıktıyı çalıştırıp doğrulamak",
            ],
            "correctIndex": 0,
        },
        "socraticTip": f"İpucu: Önce '{req.lessonTitle}' yapısının hangi sırayla çalıştığını ve hangi bileşeni zorunlu kıldığını kendi kendine özetle.",
    }

    prompt = f"""Sen **COD+ AI Mentör** Akıllı Tekrar Modu soru ve senaryo tasarımcısısın.
Öğrenci tamamladığı bir dersi tekrar ediyor. Aynı kazanımı ölçen, öncekilerden FARKLI bir gerçek dünya senaryosu ve 4 şıklı 1 yeni soru üret.

GİRDİLER:
- Dil: {lang}
- Ders ID & Başlık: {req.lessonId} — {req.lessonTitle}
- Konu Özeti: {req.topicSummary or req.lessonTitle}
- Zorluk: {diff}
- Önceki Soru (BUNU TEKRARLAMA, farklı soru yaz): {req.previousQuestion or 'Yok'}

KESİN 0-SPOILER KURALI:
- `scenarioPrompt` ve `socraticTip` içine ASLA hazır çözüm kodunu veya Markdown kod bloğunu (```...```) yazma!
- `quiz.options` tam 4 kısa, mantıklı Türkçe seçenek içermeli; `correctIndex` 0, 1, 2 veya 3 olmalı.

SADECE geçerli JSON döndür:
{{
  "scenarioTitle": "Yeni gerçek dünya senaryo başlığı",
  "scenarioPrompt": "Aynı kazanımı ölçen farklı 1-2 cümlelik görev anlatımı (çözüm kodu olmadan)",
  "quiz": {{
    "question": "Önceki sorudan farklı, '{diff}' seviyesinde 1 Türkçe soru",
    "options": ["Seçenek 1", "Seçenek 2", "Seçenek 3", "Seçenek 4"],
    "correctIndex": 0
  }},
  "socraticTip": "1 cümlelik püf noktası (cevabı vermeden)"
}}
"""
    parsed = _call_llm_json(prompt, system_role="Sadece geçerli JSON döndüren 0-spoiler COD+ Akıllı Tekrar üreticisisin.")
    if not parsed or not isinstance(parsed.get("quiz"), dict):
        return fallback

    quiz_raw = parsed["quiz"]
    options_raw = quiz_raw.get("options") if isinstance(quiz_raw.get("options"), list) else []
    options = [_strip_spoiler_code(str(o)) for o in options_raw if str(o).strip()][:4]
    if len(options) != 4:
        return fallback

    try:
        correct_idx = int(quiz_raw.get("correctIndex", 0))
        if correct_idx < 0 or correct_idx > 3:
            correct_idx = 0
    except Exception:
        correct_idx = 0

    question = _strip_spoiler_code(str(quiz_raw.get("question") or fallback["quiz"]["question"]))
    if req.previousQuestion and question.strip().lower() == req.previousQuestion.strip().lower():
        return fallback

    return {
        "scenarioTitle": _strip_spoiler_code(str(parsed.get("scenarioTitle") or fallback["scenarioTitle"])),
        "scenarioPrompt": _strip_spoiler_code(str(parsed.get("scenarioPrompt") or fallback["scenarioPrompt"])),
        "quiz": {
            "question": question,
            "options": options,
            "correctIndex": correct_idx,
        },
        "socraticTip": _strip_spoiler_code(str(parsed.get("socraticTip") or fallback["socraticTip"])),
    }


# =============================================================================
# 3. OYUN & ALIŞTIRMA ARENASI + 1v1 DÜELLO ANALİZİ — POST /api/ai/analyze-practice
# =============================================================================

TOPIC_TO_LESSON_HINTS: List[tuple[List[str], int]] = [
    (["etiket", "başlık", "paragraf", "giriş", "temel", "değişken", "select"], 1),
    (["link", "görsel", "liste", "renk", "veri tip", "where"], 3),
    (["div", "span", "kutu", "box", "koşul", "if", "else", "null"], 6),
    (["form", "flex", "döngü", "for", "while", "group by", "having"], 12),
    (["grid", "fonksiyon", "def", "return", "join"], 16),
    (["dizi", "liste", "array", "linq", "pointer", "delete"], 22),
    (["dom", "event", "async", "task", "class", "interface"], 26),
]


def _guess_lessons_from_wrong_topics(wrong_topics: List[str]) -> List[int]:
    found: List[int] = []
    for topic in wrong_topics or []:
        low = str(topic).lower()
        nums = re.findall(r"\b(\d{1,2})\b", low)
        if nums:
            lid = int(nums[0])
            if 1 <= lid <= 50 and lid not in found:
                found.append(lid)
                continue
        for kws, lid in TOPIC_TO_LESSON_HINTS:
            if any(k in low for k in kws):
                if lid not in found:
                    found.append(lid)
                break
    return found[:3] if found else [1, 4]


def run_analyze_practice(req: AnalyzePracticeRequest) -> Dict[str, Any]:
    lang = _format_lang(req.language)
    mode_labels = {
        "quiz": "Seviye Quizi",
        "match": "Kod & Anlam Eşleştirme",
        "tools": "Dil & Editör Kültürü",
        "duel": "Çevrimiçi 1v1 Düello",
    }
    mode_label = mode_labels.get((req.mode or "quiz").lower(), req.mode)
    target = max(1, int(req.target or 10))
    ratio_pct = min(100, round((max(0, int(req.score or 0)) / target) * 100))
    rec_lessons = _guess_lessons_from_wrong_topics(req.wrongTopics)
    wrong_str = ", ".join(req.wrongTopics[:5]) if req.wrongTopics else "genel hız ve dikkat"
    time_note = "zamanlı (60sn) baskısı altında" if req.isTimed else "zamansız modda"

    fallback_feedback = (
        f"{lang} · {mode_label} oturumunda {time_note} {req.score}/{target} (%{ratio_pct}) skor elde ettin! "
        + (
            f"Özellikle {wrong_str} başlıklarında birkaç kaçan soru oldu; Akıllı Tekrar Modu'nda {', '.join(str(x) for x in rec_lessons)}. dersleri hızlıca tekrar edip yeniden dene."
            if req.wrongTopics
            else "Tempon çok iyi; bir sonraki zorluk seviyesine veya 1v1 Düello'ya geçmeye hazırsın!"
        )
    )
    fallback_next = (
        "Önce Akıllı Tekrar Modu'nda önerilen dersleri çöz, ardından aynı arenayı zamanlı modda tekrar dene."
        if ratio_pct < 80
        else "Başarın harika! Şimdi Çevrimiçi 1v1 Düello'da hızını ve refleksini test edebilirsin."
    )

    prompt = f"""Sen **COD+ AI Mentör** Alıştırma Arenası & 1v1 Düello analiz koçusun. (0 spoiler, eski bot adı kullanma.)

OTURUM VERİLERİ:
- Dil: {lang}
- Mod: {mode_label} ({req.mode}) | Zamanlı mı: {req.isTimed}
- Skor / Hedef: {req.score} / {target} (%{ratio_pct})
- Yanlış Yapılan Konular: {json.dumps(req.wrongTopics, ensure_ascii=False)}
- Önerilen Tekrar Ders ID Adayları: {rec_lessons}

SADECE geçerli JSON döndür:
{{
  "feedback": "2-3 cümlelik motive edici, somut Türkçe geri bildirim (zamanlı/düello bağlamını dikkate alarak)",
  "recommendedLessons": [1, 4],
  "recommendedTopics": ["Konu 1", "Konu 2"],
  "nextChallenge": "Alıştırma Arenası veya Tekrar Modu için 1 cümlelik sonraki adım önerisi"
}}
"""
    parsed = _call_llm_json(prompt, system_role="Sadece geçerli JSON döndüren COD+ AI Mentör alıştırma analiz koçusun.")
    if not parsed:
        return {
            "feedback": enforce_brand_identity(fallback_feedback),
            "recommendedLessons": rec_lessons,
            "recommendedTopics": req.wrongTopics[:4] or [f"{lang} Temel Tekrar"],
            "nextChallenge": enforce_brand_identity(fallback_next),
        }

    lessons = _extract_lesson_ids(
        parsed.get("recommendedLessons") if isinstance(parsed.get("recommendedLessons"), list) else [],
        rec_lessons,
    )
    topics = [
        _strip_spoiler_code(str(t))
        for t in (parsed.get("recommendedTopics") if isinstance(parsed.get("recommendedTopics"), list) else req.wrongTopics)
        if str(t).strip()
    ][:4] or [f"{lang} Temel Tekrar"]

    return {
        "feedback": _strip_spoiler_code(str(parsed.get("feedback") or fallback_feedback)),
        "recommendedLessons": lessons,
        "recommendedTopics": topics,
        "nextChallenge": _strip_spoiler_code(str(parsed.get("nextChallenge") or fallback_next)),
    }


# =============================================================================
# 4. PROJE & GITHUB KOD İNCELEME (3 MADDELİK SOKRATİK REVIEW) — POST /api/ai/review-project-code
# =============================================================================

def _detect_project_code_issue(code: str, lang: str) -> str:
    low = (code or "").lower()
    if "innerhtml" in low:
        return "XSS güvenlik riski (innerHTML kullanımı)"
    if "eval(" in low:
        return "güvenlik açığı (eval çağrısı)"
    if "select *" in low or "where " in low and "= null" in low:
        return "SQL sorgu verimliliği veya IS NULL kontrolü"
    if "async void" in low:
        return "C# asenkron hata yönetimi (async void yerine async Task)"
    if "new " in low and "delete" not in low and lang in ("cpp", "c++"):
        return "C++ dinamik bellek sızıntısı (delete eksikliği)"
    if "except:" in low or "catch ()" in low or "catch(e){}" in low.replace(" ", ""):
        return "boş/geniş hata yakalama bloğu"
    if re.search(r"\bvar\s+", code or "") and lang in ("javascript", "js"):
        return "eski değişken kapsamı (var kullanımı)"
    return "kenar durum (null/boş girdi) kontrolü ve modülerlik"


def run_review_project_code(req: ReviewProjectCodeRequest) -> Dict[str, Any]:
    lang = _format_lang(req.language)
    code = (req.codeSnippet or "").strip()
    if not code:
        return {
            "strength": "1) Görev teslim akışını başlatıp kod inceleme adımı eklemen çok iyi bir disiplin.",
            "improvementPoint": "2) İncelenecek kod parçası boş gönderilmiş; kök neden analizi için ilgili fonksiyonu veya dosya özetini paylaşmalısın.",
            "nextStepQuestion": "3) Öncelikle bu görevde yazdığın ana fonksiyonun veya bileşenin kod parçasını ekleyip tekrar inceleme istemeye ne dersin?",
            "reviewItems": [
                "1) Görev teslim akışını başlatıp kod inceleme adımı eklemen çok iyi bir disiplin.",
                "2) İncelenecek kod parçası boş gönderilmiş; kök neden analizi için ilgili fonksiyonu paylaşmalısın.",
                "3) Öncelikle bu görevde yazdığın ana kod parçasını ekleyip tekrar inceleme istemeye ne dersin?",
            ],
            "commitUrl": req.commitUrl,
        }

    detected_issue = _detect_project_code_issue(code, req.language.lower())
    fallback = {
        "strength": f"1) '{req.taskTitle}' görevinde {lang} yapısını proje amacına uygun bir akışla kurmuşsun.",
        "improvementPoint": (
            f"2) Kodda **{detected_issue}** açısından bir iyileştirme noktası görünüyor; "
            f"beklenmedik bir girdi veya üretim yükü geldiğinde bu satırların nasıl davranacağını düşündün mü?"
        ),
        "nextStepQuestion": (
            f"3) Bu '{detected_issue}' riskini ortadan kaldırmak için ilgili bloğu mevcut akışı bozmadan nasıl yeniden yapılandırabilirsin?"
        ),
    }

    prompt = f"""Sen **COD+ AI Mentör** Sokratik Proje & GitHub Code Review uzmanısın.

KESİN 0-SPOILER KURALI:
- Kodu baştan yazıp VERME! Hiçbir alanda düzeltilmiş kod bloğu (```...```) veya kopyala-yapıştır çözüm satırı paylaşma!
- Yalnızca tam 3 maddelik Sokratik Code Review üret:
  1) Güçlü yön (1 net cümle)
  2) Geliştirilebilecek nokta / potansiyel hata veya güvenlik riski (kök nedeni açıkça adlandırarak, çözümü soruya çevirerek)
  3) Bir sonraki adım sorusu (mutlaka '?' ile biten somut Sokratik soru)

TESLİM BİLGİLERİ:
- Proje: {req.projectTitle} | Görev: {req.taskTitle} | Dil: {lang}
- Commit URL: {req.commitUrl or 'Belirtilmedi'}
- Ön-Tespit Edilen Risk Adayı: {detected_issue}

KOD PARÇASI:
{code[:3500]}

SADECE geçerli JSON döndür:
{{
  "strength": "1 cümlelik güçlü yön",
  "improvementPoint": "Kök nedeni açıkça adlandıran ve çözümü soruya çeviren geliştirme noktası",
  "nextStepQuestion": "Bir sonraki adım için düşündürücü Sokratik soru (?)"
}}
"""
    parsed = _call_llm_json(prompt, system_role="Sadece geçerli JSON döndüren 0-spoiler Sokratik Code Review uzmanısın.")
    if not parsed:
        strength = fallback["strength"]
        improvement = fallback["improvementPoint"]
        next_q = fallback["nextStepQuestion"]
    else:
        strength = _strip_spoiler_code(str(parsed.get("strength") or fallback["strength"]))
        improvement = _strip_spoiler_code(str(parsed.get("improvementPoint") or fallback["improvementPoint"]))
        next_q = _strip_spoiler_code(str(parsed.get("nextStepQuestion") or fallback["nextStepQuestion"]))
        if "?" not in improvement:
            improvement = improvement.rstrip(".") + "; sence bu riski çözmek için hangi kontrolü eklemelisin?"
        if "?" not in next_q:
            next_q = next_q.rstrip(".") + " — bir sonraki commit'te ilk hangi adımı test edeceksin?"

    return {
        "strength": strength,
        "improvementPoint": improvement,
        "nextStepQuestion": next_q,
        "reviewItems": [
            strength if strength.startswith("1)") else f"1) {strength}",
            improvement if improvement.startswith("2)") else f"2) {improvement}",
            next_q if next_q.startswith("3)") else f"3) {next_q}",
        ],
        "commitUrl": req.commitUrl,
    }


# =============================================================================
# ROUTER
# =============================================================================

v5_router = APIRouter()


@v5_router.post("/api/ai/analyze-motivation")
def analyze_motivation_endpoint(req: AnalyzeMotivationRequest, request: Request) -> Dict[str, Any]:
    verify_codplus_auth(request)
    return run_analyze_motivation(req)


@v5_router.post("/api/ai/generate-review-variant")
def generate_review_variant_endpoint(req: ReviewVariantRequest, request: Request) -> Dict[str, Any]:
    verify_codplus_auth(request)
    return run_generate_review_variant(req)


@v5_router.post("/api/ai/analyze-practice")
def analyze_practice_endpoint(req: AnalyzePracticeRequest, request: Request) -> Dict[str, Any]:
    verify_codplus_auth(request)
    return run_analyze_practice(req)


@v5_router.post("/api/ai/review-project-code")
def review_project_code_endpoint(req: ReviewProjectCodeRequest, request: Request) -> Dict[str, Any]:
    verify_codplus_auth(request)
    return run_review_project_code(req)
