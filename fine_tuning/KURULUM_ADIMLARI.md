# COD+ 2026 — Özel Model Eğitimi (Colab) + Ollama + AnythingLLM Kurulum Rehberi

Bu rehber, **Seçenek B (`Qwen2.5-Coder-7B-Instruct`)** modelini ücretsiz Google Colab T4 GPU'da eğitip bilgisayarınızdaki **Ollama** ve **AnythingLLM** üzerinden **3 ayrı yapay zekâ** olarak çalıştırmanız ve COD+ 2026 uygulamanıza bağlamanız için adım adım hazırlanmıştır.

---

## Adım 1: Google Colab'da Modeli Eğitin (Yaklaşık 25–30 Dakika)

1. Tarayıcıdan [Google Colab](https://colab.research.google.com/) adresini açın ve Google hesabınızla giriş yapın.
2. **Dosya (File) → Not defteri yükle (Upload notebook)** seçeneğine tıklayın.
3. Bilgisayarınızdan şu dosyayı seçin:
   `ai_starter_esma/fine_tuning/train_codplus_qwen7b_colab.ipynb`
4. **ÖNEMLİ GPU AYARI:** Üst menüden **Çalışma Zamanı (Runtime) → Çalışma zamanı türünü değiştir (Change runtime type) → T4 GPU** seçip **Kaydet**'e basın.
5. **Çalışma Zamanı → Tümünü Çalıştır (Run all)** deyin:
   - İlk hücre Google Drive izni isteyecektir, izin verin.
   - 3. hücre `codplus_3ai_train.jsonl` ve `codplus_3ai_val.jsonl` dosyalarını GitHub'dan otomatik çeker (çekemezse dosya seçme penceresi açılır; `ai_starter_esma/fine_tuning/` içindeki bu 2 dosyayı seçin).
   - 6. hücre 3 epoch boyunca 3 AI rolünü eğitir (~15–22 dk).
   - 7. hücre eğitilen modeli 3 rolde canlı test edip çıktıyı ekrana yazar.
   - 8. hücre modeli **`codplus-ai-7b-q4_k_m.gguf`** (~4.7 GB) olarak dönüştürüp Google Drive'daki **`COD2026_AI/`** klasörüne otomatik kaydeder.

---

## Adım 2: Eğitilen `.gguf` Modelini Bilgisayarınıza İndirip Ollama'ya Tanıtın

1. Google Drive → **`COD2026_AI`** klasöründen **`codplus-ai-7b-q4_k_m.gguf`** dosyasını bilgisayarınıza indirin.
2. İndirdiğiniz dosyayı şu klasörün içine taşıyın (Modelfile ile aynı klasörde olmalı):
   `C:\Users\11\Desktop\ai_starter_esma\fine_tuning\codplus-ai-7b-q4_k_m.gguf`
3. PowerShell açıp şu iki komutu çalıştırın:
   ```powershell
   cd C:\Users\11\Desktop\ai_starter_esma\fine_tuning
   ollama create codplus-ai -f Modelfile
   ```
4. Modelin kurulduğunu doğrulayın:
   ```powershell
   ollama list
   ```
   Listede `codplus-ai` görünüyorsa özel modeliniz Ollama'da hazır demektir!

---

## Adım 3: AnythingLLM'de 3 Ayrı Yapay Zekâ (Workspace) Oluşturun

1. **AnythingLLM** masaüstü uygulamasını açın.
2. **Ayarlar (Settings) → LLM Preference** bölümüne girin:
   - **LLM Provider:** `Ollama`
   - **Ollama Base URL:** `http://127.0.0.1:11434`
   - **Ollama Model:** `codplus-ai`
   - **Max Tokens / Context:** `8192` → **Save** basın.
3. Sol menüden **`+ New Workspace`** diyerek tam olarak şu **3 çalışma alanını (slug isimleri birebir aynı olsun)** oluşturun:

| Sıra | Workspace Adı (Slug) | Sistem Prompt Dosyası (`Workspace Settings -> Chat Settings -> Prompt`) | Yüklenecek RAG Belgesi (Upload & Pin) |
|---|---|---|---|
| **1. AI** | `codplus-ders` | `anythingllm_workspaces/01_codplus_ders_prompt.txt` | `anythingllm_workspaces/rag_01_ders_sokratik_rehberi.md` |
| **2. AI** | `codplus-asistan` | `anythingllm_workspaces/02_codplus_asistan_prompt.txt` | `anythingllm_workspaces/rag_02_proje_copilot_rehberi.md` |
| **3. AI** | `codplus-mentor` | `anythingllm_workspaces/03_codplus_mentor_prompt.txt` | `anythingllm_workspaces/rag_03_danisman_klonu_ve_gizlilik.md` |

> **İpucu:** Her Workspace'e kendi `.md` rehber dosyasını yükledikten sonra **"Move to Workspace"** → **"Save and Embed"** (ve isteğe bağlı **"Pin"**) yapın. `codplus-ders` için Temperature değerini **0.25–0.35**, `codplus-asistan` ve `codplus-mentor` için **0.4–0.5** yapabilirsiniz.

4. **AnythingLLM API Anahtarı Alın:**
   - **Settings → Developer API → Generate New API Key** butonuna basın ve oluşan anahtarı kopyalayın.

---

## Adım 4: COD+ 2026 FastAPI Sunucusunu AnythingLLM veya Doğrudan Ollama'ya Bağlayın

`C:\Users\11\Desktop\ai_starter_esma\.env` dosyasında iki seçeneğiniz hazırdır:

### Seçenek 1 — AnythingLLM Üzerinden (3 Ayrı Workspace + RAG Hafızası)
```env
AI_PROVIDER=anythingllm
ANYTHINGLLM_BASE_URL=http://localhost:3001
ANYTHINGLLM_API_KEY=buraya_anythingllm_api_keyiniz
ANYTHINGLLM_WS_DERS=codplus-ders
ANYTHINGLLM_WS_ASISTAN=codplus-asistan
ANYTHINGLLM_WS_MENTOR=codplus-mentor
```

### Seçenek 2 — Doğrudan Ollama Üzerinden (AnythingLLM Kapalıyken Bile Çalışır)
```env
AI_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=codplus-ai
```

*(Not: Render'daki canlı bulut sunucusu `AI_PROVIDER=gemini` ile kesintisiz çalışmaya devam eder; yerel sunum/test yaparken `.env` dosyasından tek satırla `anythingllm` veya `ollama` moduna geçebilirsiniz.)*

Sunucuyu başlatmak için:
```powershell
cd C:\Users\11\Desktop\ai_starter_esma
.\.venv\Scripts\python.exe server_ai_template.py
```
