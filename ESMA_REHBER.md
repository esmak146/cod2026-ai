# Esma İçin COD+ 2026 Sokratik Yapay Zeka Kurulum ve Eğitim Rehberi

Bu klasör (`ai_starter_esma`), COD+ 2026 uygulamasının **Sokratik Yapay Zeka Mentörü** modülünü hızlıca ayağa kaldırman, eğitmen, kişiselleştirmen ve rapordaki **200 testlik** değerlendirmeyi çalıştırman için hazırlandı.

---

## 1. Hangi Altyapıyı Kullanmalı? (Zorluk & Maliyet Değerlendirmesi)

Bu kadar kapsamlı (7 dil, 310 ders + mentor aktarımı + öğrenci kişiselleştirme) bir projede **sıfırdan sıfır model yazmaya veya büyük GPU kiralamaya gerek yoktur**. En akıllı ve profesyonel mimari şu **hibrit yapıdır**:

1. **Çekirdek Dil Modeli (LLM):**
   - **En Kolay & Hızlı Seçenek:** **Google AI Studio (Gemini 3.5 Flash Lite API)**. Ücretsiz kotası geliştirme/sunum için fazlasıyla yeterlidir, Türkçe kodlama ve Sokratik diyalog başarısı çok yüksektir.
   - **Alternatif:** OpenAI (`gpt-4o-mini`), Groq veya yerel **Ollama / Qwen2.5-Coder-7B** (aynı `OPENAI_BASE_URL` ayarıyla bağlanır).
2. **Eğitim & Veri Seti (`socratic_dataset_500.jsonl` — 660 Örnek Hazır!):**
   - `courseData.js` müfredatından (güncel 310 ders kapsamıyla uyumlu temel ve orta/ileri seviye hata senaryoları dahil) çıkarılmış **660 satırlık Sokratik eğitim veri seti** hazır.
   - İki şekilde kullanılır:
     - **Hızlı Yol (RAG Few-Shot):** Sunucu gelen soruya en benzer 2 ders/hata örneğini veri setinden bulup modele bağlam olarak verir (dakikalar içinde hazır!).
     - **Akademik / LoRA Fine-Tuning Yolu (Raporda "Modeli Eğittik" Gücü İçin):** Google Colab (ücretsiz T4 GPU) üzerinde **Unsloth / HuggingFace LoRA** ile `Qwen2.5-Coder-7B-Instruct` modelini `socratic_dataset_500.jsonl` dosyasıyla 15–25 dakikada fine-tune edebilirsiniz. Dosya doğrudan `messages` (chatML/OpenAI) formatındadır!
3. **Sürekli Öğrenme & Kişiselleştirme (Ağır Yeniden Eğitim Gerektirmez):**
   - **Mentörlerden Öğrenme (`mentor_memory.json`):** Danışmanların platforma girdiği mimari tavsiyeler (`mentor_advices`) backend üzerinden canlı hafızaya eklenir. Model her yanıtta güncel danışman kurallarını dikkate alır.
   - **Öğrenciye Göre Kişiselleştirme (`student_profiles.json`):** Frontend artık öğrencinin hangi derste kaç kez takıldığını, editördeki güncel kodunu ve son hata mesajını (`context.weak_topics`, `context.student_code`, `context.last_error`) otomatik gönderiyor. Yapay zeka öğrencinin tekrarlayan eksiklerini tespit edip hatırlatıyor.
4. **Cevap Sızdırma Koruması (Guardrail Katmanı):**
   - `server_ai_template.py` içinde hem **Kapsam Dışı Filtresi** (fal, burç, magazin vb.) hem de **Kod/Şık Sızdırma Kontrolü** mevcuttur.

> **Ne kadar zorlanırsın?** Tüm köprü, veri seti (660 satır), test seti (200 satır), API şablonu ve test raporu kodu hazır olduğu için kurulum + API anahtarı bağlama yaklaşık **15–30 dakika** sürer. Colab'da ekstra LoRA fine-tuning yapmak istersen o da **yarım günlük** temiz bir iştir.

---

## 2. Klasördeki Dosyalar

- `socratic_dataset_500.jsonl` → 7 dil ve güncel 310 derslik müfredatla uyumlu **660 satırlık** eğitim & RAG veri seti (hata teşhisi, kopya reddi, quiz rehberliği, kapsam dışı, mentor aktarımı, öğrenci analizi).
- `eval_test_set_200.jsonl` → Eğitim setinden ayrı **200 testlik** değerlendirme seti (100 red-team sızdırma testi + 80 hata teşhis testi + 10 kapsam dışı + 10 kişiselleştirme/mentor testi).
- `server_ai_template.py` → COD+ 2026 frontend'ine doğrudan bağlanan FastAPI sunucusu (`POST http://localhost:5000/api/ai/chat`).
- `evaluate_ai.py` → 200 testi otomatik çalıştırıp `eval_report.csv` ve `eval_summary.json` üreten rapor aracı.
- `requirements.txt` & `.env.example` → Python bağımlılıkları ve ayar şablonu.

---

## 3. Adım Adım Çalıştırma

```powershell
cd ai_starter_esma
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

1. İlk deneme için `.env` içinde `AI_PROVIDER=mock` bırakarak API anahtarı olmadan test edebilirsin; gerçek model için `AI_PROVIDER=gemini` yapıp Google AI Studio'dan aldığın `GEMINI_API_KEY` değerini yapıştır.
2. Sunucuyu başlat:
   ```powershell
   python server_ai_template.py
   ```
3. Tarayıcıda COD+ 2026'yı açtığında (`localhost` üzerinde çalışırken) sohbet kutusu **otomatik olarak** `http://localhost:5000/api/ai/chat` adresine bağlanacaktır (`script.js` içindeki `queryEsmaAiModel` köprüsü hazır).
4. Rapordaki **200'lü test sonucunu** almak için ikinci bir terminalde çalıştır:
   ```powershell
   python evaluate_ai.py
   ```
   Bu komut terminalde başarı yüzdelerini gösterir ve `eval_report.csv` ile `eval_summary.json` dosyalarını üretir.
