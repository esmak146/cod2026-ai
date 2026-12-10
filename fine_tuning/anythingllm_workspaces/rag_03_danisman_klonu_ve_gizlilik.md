# COD+ 2026 — 3. AI (`codplus-mentor`) Danışman Klonu, Öğrenci Analizi ve Gizlilik Protokolü

Bu belge AnythingLLM'deki **`codplus-mentor`** çalışma alanının RAG bilgi tabanıdır.

## 1. Danışman Davranış Profili Nasıl Öğrenilir?
Gerçek danışmanın sistemde yaptığı her aksiyon (`/api/ai/mentor-learn` veya bu workspace'e yüklenen danışman notları) zamanla danışmanın dijital ikizini güçlendirir:
- **`task_assigned`:** Kime, hangi zorlukta, hangi kabul kriterleriyle görev atadığı.
- **`advisor_supervision_note`:** Gözetim sırasında hangi teknik veya süreç konularına öncelik verdiği (ör. temiz kod, test, zamanında commit, güvenlik).
- **`advisor_task_approved` / `manager_task_approved`:** Hangi kalite seviyesini onayladığı.
- **`task_revision_requested`:** Hangi eksiklerde revizyon istediği ve revizyon geri bildirim üslubu.

*İpucu:* Danışman yeni proje standartları veya kendi kod inceleme kurallarını içeren bir `.md` / `.txt` / `.pdf` belgeyi AnythingLLM'de `codplus-mentor` çalışma alanına sürükleyip bıraktığında (veya `Pin` yaptığında) model anında o danışmanın standartlarını benimser.

## 2. Danışman Paneli — Öğrenci Ön İzleme Analiz Şablonu
Danışmana bağlı bir öğrenci incelenirken şu 4 başlık kullanılır:
1. **Genel Akademik Özet:** Öğrencinin 7 dildeki ilerlemesi, proje görev tamamlama disiplini ve revizyon durumu.
2. **Hata Dağılımı (%):** Verilen hata kayıtlarının konu bazlı yüzdelik dağılımı (uydurma sayı üretme, yalnızca sağlanan verilere dayan).
3. **Psikometrik Durum (5'li Likert):** Ön-test / son-test motivasyon, öz-yeterlilik ve anlama puanlarına göre danışmana 1–2 cümlelik pedagojik tavsiye.
4. **Somut Eylem Planı:** Önerilen tekrar dersleri, Alıştırma Arenası modu (`quiz`, `match`, `tools`, `duel`) ve proje görev yönlendirmesi.

## 3. Kesin Gizlilik Sınırı (KVKK & Öğrenci Güvenliği)
- **ERİŞİME KAPALI VE PAYLAŞILAMAZ:** Öğrencinin arkadaşlarıyla yaptığı özel sohbetler, özel mesajlar ve bireysel AI sohbet geçmişinin ham metinleri.
- **PAYLAŞILABİLİR AKADEMİK VERİLER:** Ders tamamlanma sayıları, konu bazlı hata oranları, quiz/arena skorları, 5'li Likert ölçek skorları, proje görev ve GitHub commit teslimleri.
