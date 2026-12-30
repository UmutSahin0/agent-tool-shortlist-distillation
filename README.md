# Tool Shortlist Distillation

**Agent'ım her adımda 54 aracın hepsini okumak zorunda mı?**

LLM agent'ları her adımda elindeki tüm araçların tanımını prompt'a koyar ve "şimdi hangisini çağırayım?" diye sorar. Bu projede bu işin önüne küçük bir **CatBoost** modeli koydum. CatBoost, o adımda büyük ihtimalle lazım olacak 9 aracı seçiyor. LLM 54 araç yerine yalnızca bu 9 araç arasından karar veriyor.

CatBoost'u, LLM'in başarıyla çözdüğü görevlerin izlerinden eğittim. Yani büyük modelin araç seçme davranışını küçük ve hızlı bir modele aktardım (*distillation*).

Yazar: **Umut Şahin**

[English summary](#english-summary)

---

## Kısaca sonuçlar

- **Doğru aracı ilk 9'da tutma oranı (Recall@9):** CatBoost %99, BM25 %89, e5 embedding %56.
- **BM25'in kaçırdığı yerde CatBoost yakaladı.** Test setinde BM25'in ilk 9'a bile sokamadığı 11 doğru aracın 11'ini de CatBoost ilk 9'a soktu.
- **Tokenlar azaldı, başarıda düşüş gözlenmedi.** Claude Haiku 5.5 ile tam katalogda başarı %75, CatBoost kısa listesiyle %75–85. Araç tanımı tokenları %84,5 azaldı. Başarı farkı istatistiksel olarak anlamlı değil; 20 görev, başarının korunduğunu kanıtlamaya da yetmez.
- **CatBoost hızlı:** 54 aracı sıralamak p95 3,7 ms sürüyor. Bir LLM çağrısı ~1 saniye.
- **Lokal küçük modelde fark daha büyük:** Qwen3 4B'de görev süresi ve GPU enerjisi yaklaşık 3 kat düştü. Süre farkı [istatistiksel olarak anlamlı](#6-hangi-sonuçlar-istatistiksel-olarak-anlamlı). Lokalde prefix caching ile karşılaştırma yapılmadı.
- **Dürüst not:** Araç kataloğu sabitse, tam katalog + prompt caching bu deneyde kısa listeden de ucuz çıktı. Kısa listenin asıl değeri caching'in kullanılamadığı yerlerde ve lokal modellerde.

---

## Amaç

Araç sayısı 5–10 iken her şeyi prompt'a koymak sorun değil. 50, 100, 300 araç olunca üç şey kötüleşiyor:

1. **Maliyet:** Benim 54 araçlık kataloğumda araç tanımları her LLM çağrısında **5.739 token** tutuyor.
2. **Süre:** Uzun prompt, özellikle lokal GPU'da yavaş işleniyor.
3. **Karışıklık:** `cancel_order` ile `cancel_booking`, `search_email` ile `search_notes` gibi birbirine benzeyen araçlar modeli şaşırtabiliyor.

Yaygın çözüm, araçları BM25 veya embedding benzerliğiyle önceden süzmek. Ama bu yöntemler yalnızca **cümleye** bakıyor. Agent'ın o an nerede olduğunu bilmiyorlar:

- Müşteri bulundu mu?
- Sipariş yüklendi mi?
- Bir önceki adımda hangi araç çağrıldı?

Ben şunu sordum: **Başarılı agent izlerinden öğrenen, cümlenin yanında adım bağlamını da kullanan küçük bir model, doğru aracı kısa listede tutabilir mi?**

---

## Sistem nasıl çalışıyor?

![Her adımda talimat, geçmiş ve elde edilen bilgilerden özellik çıkarılır; CatBoost 54 aracı sıralar, ilk 9'u LLM'e sunar ve araç sonucu sonraki adımın bağlamını günceller.](docs/images/system-workflow.svg)

*Şema sabit top-9 modunu gösteriyor. Adaptif ve top-1 + fallback modlarında LLM'e sunulan araç sayısı değişiyor.*

CatBoost LLM'in yerine geçmiyor. Sadece LLM'in bakacağı listeyi küçültüyor. Son kararı ve argümanları yine LLM üretiyor.

---

## Sisteme ne input veriliyor?

Üç şey:

| Input | Örnek | Nereden gelir |
|---|---|---|
| **Talimat** | `"ayse.yilmaz@example.com musterisinin 4521 numarali siparisini iptal et"` | Kullanıcı |
| **Önceki araçlar** | `["find_customer", "get_order"]` | Agent'ın kendi geçmişi |
| **Elde edilen bilgiler** | `{"customer", "order"}` | Başarılı araç sonuçları |

BM25 skoru, e5 benzerliği, ön koşul kontrolü gibi **26 özelliği siz hesaplamıyorsunuz.** `FeatureExtractor` bunları talimattan ve araç kataloğundan kendisi çıkarıyor.

```python
from src.shortlist import CatBoostShortlister

shortlister = CatBoostShortlister(fx, ranker, calibrator, mode="topk", k=9)
result = shortlister(
    "ayse.yilmaz@example.com musterisinin 4521 numarali siparisini iptal et ve ucretini iade et",
    ["find_customer", "get_order"],   # önceki araçlar
    {"customer", "order"},            # elde edilen bilgiler
)
result.tools   # -> LLM'e gidecek 9 araç
```

Hazır demo:

```bash
uv run python scripts/shortlist_demo.py \
  "ayse.yilmaz@example.com musterisinin 4521 numarali siparisini iptal et ve ucretini iade et" \
  --onceki find_customer get_order
```

```
LLM'e gidecek ilk 9 araç:
   1. cancel_order               olasılık 0.930
   2. issue_refund               olasılık 0.755
   3. get_customer_profile       olasılık 0.028
   ...
```

Aynı cümle ilk adımda (`--onceki` boş) verildiğinde 1. sırada `find_customer` (0.999) çıkıyor. Sipariş iptal edilmeden önce müşterinin bulunması gerekiyor ve model bunu öğrenmiş.

**Maliyet notu:** Araçların BM25 indeksi ve e5 vektörleri uygulama açılırken bir kez hesaplanıyor. Her yeni görevde yalnızca kullanıcı cümlesi işleniyor:

| İşlem | Süre |
|---|---|
| Cümlenin e5 vektörü (görev başına 1 kez) | ~20 ms |
| BM25 skoru (54 araç) | ~0,005 ms |
| Tüm CatBoost kararı (her adımda) | p95 3,7 ms |
| LLM çağrısı (karşılaştırma için) | ~1.000 ms |

**Canlıya alırken dikkat:** "Elde edilen bilgiler"i sizin takip etmeniz gerekiyor. Simülatörde bu bilgi ortamın kendisinden geliyor. Demo, kataloğun `produces` alanından tahmin ediyor. Özellikleri başka bir dilde yeniden yazarsanız, eğitimdeki hesaplamayla birebir aynı olmalı. Aynı tokenizer, aynı BM25 ayarları ve aynı e5 modeli kullanılmalı, yoksa model sessizce bozulur.

---

## Veri setini nasıl hazırladım?

![Veri ve eğitim akışı: 300 sentetik görev şablon ailesine göre train, validation ve test kümelerine ayrılır. Başarılı LLM izleri ve oracle dizileri ayrı modelleri eğitir; kalibrasyon yalnızca validation kullanır, test benchmark için saklanır.](docs/images/data-training-workflow.svg)

*200/50/50, tam veri setinin ayrımı. Küçük LLM koşusunda 60 train görevinin 55 başarılı izi kullanıldı; büyük oracle koşusunda 200 görevin doğru dizisi kullanıldı. İki kaynak aynı eğitim yönteminden geçiyor, fakat ayrı veri kümeleri ve ayrı modeller olarak tutuluyor.*

### 1. Simülasyon ortamı

Gerçek sistemlere dokunmayan, tamamen yerel ve deterministik bir ortam kurdum ([environment.py](tool-shortlist-distillation/src/environment.py)).

- 10 domain'de 54 araç var: e-posta, takvim, dosya, e-ticaret, müşteri hesabı, seyahat, notlar, müzik, hava durumu, hesap makinesi.
- Araçların **ön koşulları** var. Örneğin `cancel_order`, sipariş `get_order` ile yüklenmeden çalışmıyor. `get_order` da müşteri `find_customer` ile doğrulanmadan çalışmıyor.
- Araç açıklamaları İngilizce, parantez içinde Türkçe anahtar kelimeler var. Katalog: [tool_catalog.json](tool-shortlist-distillation/data/tool_catalog.json).

### 2. Görevler

60 şablon ailesinden 300 görev ürettim ([dataset.py](tool-shortlist-distillation/src/dataset.py)). Her görevde şunlar var:

- Türkçe bir talimat (ASCII, Türkçe karakter yok)
- Rastgele üretilmiş bir başlangıç durumu (müşteriler, siparişler, mailler...)
- Doğru araç dizisi ve argümanları
- Doğru dizi çalıştırıldığında ortaya çıkan beklenen son durum

Örnek:

> *"ozan.kaya@example.com musterisinin 7330 numarali teslim edilmemis siparisini iptal et ve ucretini iade et."*
> Doğru dizi: `find_customer -> get_order -> cancel_order -> issue_refund`

### 3. LLM izleri

Train görevlerini Claude Haiku 5.5'e tam katalogla (54 araç) çözdürdüm. **Yalnızca başarılı çözümleri** tuttum. Başarı ölçütü katı: son durum beklenen durumla birebir aynı olmalı ve gerekli okumalar yapılmış olmalı. Küçük koşuda 60 görevin 55'i başarılı oldu.

LLM izlerinin yanında, görevlerin doğru dizilerinden eğitilmiş bir **oracle** model de var. Bu model "öğretmen hiç hata yapmasaydı ne olurdu?" sorusunu cevaplıyor. 200 görevlik büyük koşu bu modelle yapıldı.

### 4. CatBoost eğitim satırları

Her satır şu soruyu soruyor: **"Bu görevin bu adımında, bu araç doğru seçim mi?"**

- **Pozitif (`label=1`):** O adımda başarılı izde kullanılan araç.
- **Negatif (`label=0`):** Aynı adımdaki diğer adaylar. Rastgele seçmedim:
  - aynı domain'deki araçlar,
  - e5 ve BM25'e göre en benzer araçlar (zor negatifler),
  - artı 8 rastgele araç.

Her karar noktası yaklaşık 22 satır ediyor. Pozitif:negatif oranı yaklaşık 1:21.

Örnek: *"emre.celik@example.com musterisi hesabini kapatmak istiyor, hesabi kapat."* görevinin ilk adımı:

| tool | label | bm25 | precond_ok | arg_hint_frac | trans_prob |
|---|---|---|---|---|---|
| **find_customer** | **1** | 3.0 | 1 | 1.0 | 0.190 |
| close_account | 0 | **14.6** | **0** | 1.0 | 0.002 |
| get_customer_profile | 0 | 2.9 | 0 | 1.0 | 0.002 |
| cancel_order | 0 | 0.0 | 0 | 0.0 | 0.002 |

BM25'e göre en iyi aday `close_account`, çünkü cümlede "hesap kapat" geçiyor. Ama ön koşulu sağlanmadığı için (`precond_ok=0`) ilk adımda doğru cevap değil. CatBoost'un öğrendiği şey tam olarak bu.

Özellikler ([features.py](tool-shortlist-distillation/src/features.py)):

| Grup | Özellikler |
|---|---|
| Metin benzerliği | `e5_cos`, `e5_rank`, `bm25`, `bm25_norm`, `bm25_rank` |
| Domain | `task_domain`, `tool_domain`, `domain_match`, `tool_domain_score` |
| Adım bağlamı | `step`, `prev_tool`, `prev2_tools`, `tool_used_before`, `tool_use_count` |
| Ön koşul ve argüman | `precond_ok`, `n_preconds`, `arg_hint_frac`, `n_required_args` |
| Eğitim istatistikleri | `trans_prob`, `trans_count`, `knn_usage_rate`, `knn_next_rate` |
| Araç ve görev | `is_write`, `tool_category`, `desc_len`, `task_len` |

En önemli özellikler: `precond_ok` (18,6), `trans_prob` (12,6), `arg_hint_frac` (7,7). Metin benzerliği özellikleri listenin ortasında kalıyor.

### 5. Dikkat ettiklerim

- **Şablon sızıntısı yok.** Train/val/test ayrımı görev bazında değil, **şablon ailesi** bazında yapıldı. Her domain'den 4/1/1 aile alındı, toplam 200/50/50 görev. Model, testte "aynı cümlenin isim ve sayı değiştirilmiş halini" ezberden tanıyamıyor. Train ve test arasında ortak aile sayısı 0.
- **Gelecek bilgisi yok.** Doğru dizi, sonraki adımlar veya beklenen son durum hiçbir zaman özellik olarak kullanılmıyor. `trans_prob` ve `knn_*` özellikleri hesaplanırken görevin kendi ailesi dışarıda bırakılıyor. Testlerle doğrulanıyor ([test_features.py](tool-shortlist-distillation/tests/test_features.py)).
- **Çapraz doğrulama aileye göre gruplu.** `GroupKFold`, aynı ailenin satırlarını aynı fold'da tutuyor.
- **Kalibrasyon ve eşikler yalnızca validation'da.** Isotonic ve sigmoid denendi, Brier/ECE'si düşük olan seçildi. Adaptif k ve fallback eşikleri, doğru aracın listede olmama oranı validation'da en fazla %2 olacak şekilde seçildi. Test verisi bu aşamaya dokunmuyor, kod bunu zorluyor.
- **Her şey tekrar üretilebilir.** Görevler seed'li üretiliyor. Aynı komut aynı veriyi veriyor.

---

## Neden BM25 yetmez?

Test setindeki 100 karar noktasında doğru aracın sırası (200 görevle eğitilmiş model):

| | BM25 | e5 | CatBoost |
|---|---|---|---|
| Doğru araç ilk 9'da | %89 | %56 | **%99** |
| Doğru araç 1. sırada | %40 | %19 | **%72** |

![Doğru aracın ilk 9'da ve 1. sırada olma oranı: BM25 %89 ve %40, e5 %56 ve %19, CatBoost %99 ve %72.](docs/images/chart_retrieval.png)

BM25'in doğru aracı **ilk 9'a bile sokamadığı 11 karar noktası** var. CatBoost bunların 11'ini de ilk 9'a soktu. Ters durum, yani CatBoost'un kaçırıp BM25'in yakaladığı, yalnızca 1 kez oldu.

| Karar noktası | Doğru araç | BM25 sırası | CatBoost sırası | BM25'in 1. seçimi | Neden |
|---|---|---|---|---|---|
| mail_read-1#0 | search_email | 16 | **1** | read_file | "ac ve oku" kelimeleri BM25'te dosya okumayla eşleşiyor |
| trv_weather_flight-0#1 | search_flights | 38 | **2** | get_forecast | Hava tahmini zaten çağrıldı, CatBoost `prev_tool`'a bakıyor |
| note_create_tag-1#0 | create_note | 39 | **6** | delete_note | BM25 "not" kelimesine takılıyor |

Uçtan uca da aynı yön görülüyor: BM25 top-9 ile başarı %60, CatBoost top-9 ile %75–80, e5 top-9 ile %35. BM25 ve CatBoost farkı 20 görevle anlamlı değil. Anlamlı çıkan tek fark e5'in düşüşü.

---

## Karşılaştırmalar

![Benchmark akışı: eğitimde görülmeyen test görevleriyle offline araç sıralaması, doğru geçmişten tek adımlık LLM kararı ve agent'ın kendi geçmişiyle uçtan uca görev başarısı ayrı ayrı ölçülür.](docs/images/benchmark-workflow.svg)

*Offline testte her karar doğru araç geçmişinden başlar; uçtan uca testte agent kendi kararlarının sonuçlarıyla ilerler. Şemadaki 100 karar noktası büyük offline koşuya, 40 karar noktası ve 20 görev küçük koşuya ait. Ölçüm akışı: [benchmark.py](tool-shortlist-distillation/src/benchmark.py); koşu ayarları: [default.yaml](tool-shortlist-distillation/config/default.yaml).*

### 1. Kısa liste doğru aracı tutuyor mu? (offline, 100 karar noktası)

| Yöntem | Recall@3 | Recall@9 | MRR | Top-1 |
|---|---|---|---|---|
| BM25 | %65 | %89 | 0,57 | %40 |
| e5 (multilingual-e5-small) | %29 | %56 | 0,30 | %19 |
| CatBoost (oracle, 200 görev) | **%91** | **%99** | **0,82** | **%72** |
| CatBoost (LLM izleri, 55 görev) | — | %96 | — | %62 |

**Yorum:** Az veriyle (55 iz) bile CatBoost BM25'i geçiyor. Veri arttıkça fark açılıyor.

### 2. Aracı doğrudan LLM'e seçtirseydim? (40 karar noktası, tam katalog)

| Yöntem | Doğru araç | Doğru araç + argüman | Süre p50 | Karar başına maliyet |
|---|---|---|---|---|
| Claude Haiku 5.5 (JSON) | **%100** | %87,5 | 1.068 ms | $0,00065 |
| Claude Haiku 5.5 (native tool calling) | **%100** | %87,5 | 1.001 ms | $0,00071 |
| Qwen3 4B Instruct (lokal) | %85 / %87,5 | %75 / %77,5 | 2,6 / 5,6 sn | — |
| Qwen3 1.7B (lokal) | %70 / %77,5 | %57,5 / %65 | ~2,4 sn | — |
| CatBoost tek başına | %60–67,5 | argüman üretmiyor | ~3 ms | ~$0 |

**Yorum:** Aracı seçmekte LLM çok daha iyi. CatBoost'un işi LLM'in yerine geçmek değil, listeyi küçültmek. CatBoost 1. sırada %60–72 isabet ediyor, ama doğru aracı ilk 9'da %96–99 tutuyor.

### 3. Uçtan uca agent, Claude Haiku 5.5 (20 test görevi)

| Kol | LLM'e ne gidiyor | Başarı | Araç tokenı / çağrı | Başarı başına $ |
|---|---|---|---|---|
| A: Tam katalog | 54 araç | %75 | 5.739 | $0,00269 |
| A: Tam katalog + prompt caching | 54 araç, önbellekli | %75 | 5.739 | **$0,00051** |
| A: Tam katalog, native | 54 araç | %75 | 5.739 | $0,00298 |
| B: BM25 top-9 | 9 araç | %60 | 943 | $0,00078 |
| C: e5 top-9 | 9 araç | %35 | 893 | $0,00162 |
| **D: CatBoost top-9** | 9 araç | **%80** | **887** | $0,00063 |
| **E: CatBoost adaptif** | 3–54 araç | **%85** | 1.784 | $0,00090 |
| F: CatBoost top-1 + fallback | 1 veya 54 araç | %75 | 4.499 | $0,00207 |

![Claude Haiku 5.5 ile uçtan uca sonuçlar. Görev başarısı: tam katalog %75, caching'li %75, BM25 %60, e5 %35, CatBoost top-9 %80, CatBoost adaptif %85. Caching'li tam katalog en ucuz seçenek.](docs/images/chart_success_cost.png)

![LLM'e her çağrıda giden araç tanımı tokenı: tam katalog 5.739, CatBoost top-9 887 (%84,5 azalma), adaptif 1.784, top-1 + fallback 4.499.](docs/images/chart_tokens.png)

**Yorum:**

- CatBoost kısa listesi araç tokenlarını **%84,5** azalttı. Başarıda düşüş gözlenmedi, ama 20 görev bunu kanıtlamaya yetmez.
- Aynı 9 aracı BM25 veya e5 seçtiğinde başarı düştü. Fark listenin boyundan değil, adım bağlamını bilmekten geliyor.
- **Prompt caching tam kataloğu en ucuz seçenek yaptı.** Katalog sabitse ilk yapılacak şey caching. Kısa liste her adımda değiştiği için aynı önbelleği kullanamıyor.
- API'de prompt'u kısaltmak LLM'i hızlandırmadı. Bütün kollarda yanıt süresi ~1 saniye.
- F kolunda CatBoost kararların yalnızca %22–25'inde kendine yeterince güvendi, kalanında tam kataloğa döndü. Bu yüzden ciddi tasarruf sağlamadı.

### 4. Uçtan uca agent, lokal Qwen3 (20 test görevi, RTX 5070 Ti Laptop)

Model Ollama üzerinden, Q4_K_M quantization ve 8K context ile çalıştı. Ek eğitim yapılmadı. CatBoost modeli Haiku deneyindekiyle aynı.

Hücrelerde başarı / ortalama görev süresi:

| Kol | Qwen3 1.7B | Qwen3 4B | 4B LLM p50 | 4B girdi tokenı / çağrı | 4B enerji / görev* |
|---|---|---|---|---|---|
| Tam katalog (JSON) | %45 / 9,5 sn | %40 / 52,3 sn | 8,1 sn | 4.480 | 0,48 Wh |
| Tam katalog (native) | %30 / 5,7 sn | %60 / 24,1 sn | 6,4 sn | 4.945 | 0,19 Wh |
| CatBoost top-9 (JSON) | %50 / 9,6 sn | %65 / 17,2 sn | 2,8 sn | 927 | 0,14 Wh |
| CatBoost adaptif (JSON) | %50 / 11,2 sn | %60 / 12,3 sn | 2,7 sn | 1.974 | 0,12 Wh |
| CatBoost top-9 (native) | %50 / 7,0 sn | **%70 / 7,5 sn** | 2,6 sn | 1.006 | **0,07 Wh** |

\* Bütün GPU'nun `nvidia-smi` güç ölçümünden hesaplanan tahmin, donanım enerji sayacı değil. Boşta çekilen gücü de içeriyor.

Karşılaştırmayı aynı çağırma biçimi içinde yapmak gerekiyor: JSON'u JSON'la, native'i native'le.

![Lokal Qwen3 4B'de görev süresi ve GPU enerjisi. JSON modunda tam katalog 52,3 sn ve 0,48 Wh, CatBoost top-9 17,2 sn ve 0,14 Wh. Native modunda 24,1 sn ve 0,19 Wh, CatBoost top-9 7,5 sn ve 0,07 Wh.](docs/images/chart_local_qwen.png)

![Qwen3 4B görev başarısı: JSON modunda %40'tan %65'e, native modunda %60'tan %70'e. 20 görevde fark istatistiksel olarak anlamlı değil.](docs/images/chart_local_success.png)

**Yorum:**

- **4B'de kısa liste süreyi ve enerjiyi yaklaşık 3 kat düşürdü.** Lokal GPU'da uzun prompt'u işlemek belirgin zaman alıyor, kısa liste bunu kesiyor.
- 4B, tam katalogla JSON modunda sık sık aynı çağrıyı tekrarlayıp döngüye girdi. Kısa listeyle bu azaldı.
- 1.7B'de süre kazancı olmadı. LLM çağrısı prompt boyundan bağımsız ~2,3 sn sürdü.
- Başarı artışları 20 görevle anlamlı değil (McNemar p = 0,06–1,00). Yön olumlu, kanıt zayıf.
- **Eksik karşılaştırma:** Lokal tarafta prefix caching'i (vLLM veya llama.cpp KV cache) denemedim. API'de caching tam kataloğu en ucuz seçenek yapmıştı. Lokalde de 3 katlık kazancın bir kısmı caching ile elde edilebilir.

### 5. Baştan koyduğum ölçütler

| Ölçüt | Hedef | Sonuç | Durum |
|---|---|---|---|
| Recall@9 | ≥ %95 | %97,5 (büyük koşuda %99) | Geçti |
| CatBoost top-9 başarısı, tam kataloğa göre | en fazla 3 puan düşük | %75–80'e karşı %75 | Geçti |
| Araç tokenlarında azalma | ≥ %50 | %84,5 | Geçti |
| CatBoost p95 gecikmesi | < 50 ms | 3,7 ms | Geçti |
| Top-1 + fallback başarısı | en fazla 2 puan düşük | %75'e karşı %75 | Geçti |
| Şablon sızıntısı | 0 ortak aile | 0 | Geçti |
| Kalibrasyon hatası (ECE) | ≤ 0,10 | 0,206 / 0,226 | Kaldı |
| Adaptif listenin ortalama boyu | < 9 | 11,2 / 17,2 | Kaldı |

Kalan iki ölçüt 200 görevlik büyük koşuda tuttu: ECE 0,096, adaptif liste ortalaması 4,2. Sorun büyük olasılıkla eğitim verisinin azlığı. Bunu 200 görevle uçtan uca doğrulamadım.

### 6. Hangi sonuçlar istatistiksel olarak anlamlı?

| Karşılaştırma | Sonuç | Fark (%95 güven aralığı) | p | p (Holm) | Anlamlı mı? |
|---|---|---|---|---|---|
| Görev süresi, Qwen3 4B, CatBoost top-9 (JSON) | 52,3 → 17,2 sn | 35 sn kazanç (29–41) | < 0,001 | < 0,001 | **Evet** |
| Görev süresi, Qwen3 4B, CatBoost adaptif (JSON) | 52,3 → 12,3 sn | 40 sn kazanç (34–46) | < 0,001 | < 0,001 | **Evet** |
| Görev süresi, Qwen3 4B, CatBoost top-9 (native) | 24,1 → 7,5 sn | 17 sn kazanç (11–22) | < 0,001 | < 0,001 | **Evet** |
| Görev süresi, Qwen3 1.7B, CatBoost top-9 (JSON) | 9,5 → 9,6 sn | 0,1 sn kayıp (−2,3 ile +2,0) | 0,67 | 0,67 | Hayır |
| Başarı, Haiku, CatBoost top-9 | %75 → %80 | +5 puan (−15 ile +30) | 1,00 | 1,00 | Hayır |
| Başarı, Haiku, CatBoost adaptif | %75 → %85 | +10 puan (0 ile +30) | 0,50 | 1,00 | Hayır |
| Başarı, Haiku, BM25 top-9 | %75 → %60 | −15 puan (−35 ile 0) | 0,25 | 0,75 | Hayır |
| Başarı, Haiku, e5 top-9 | %75 → %35 | −40 puan (−65 ile −15) | 0,008 | 0,031 | **Evet, daha kötü** |
| Başarı, Qwen3 4B, CatBoost top-9 (JSON) | %40 → %65 | +25 puan (+5 ile +45) | 0,06 | 0,38 | Hayır |
| Recall@9, CatBoost ve BM25 (100 karar noktası) | %89 → %99 | +10 puan (0 ile +21) | 0,006 | — | **Belirsiz** |

*Son satır dışında referans, aynı çağırma biçimindeki tam katalog. Son satırda referans BM25.*

- **Recall@9 neden belirsiz?** p küçük, ama test karar noktalarını bağımsız sayıyor. CatBoost'un BM25'e karşı kazandığı 11 kararın hepsi 10 test ailesinin 3'ünden geliyor, 7'si tek aileden (`trv_weather_flight`). Aileye göre hesaplanan aralık 0'a değiyor. Kesin konuşmak için daha fazla aile gerekiyor.
- **"Anlamlı değil", "fark yok" demek değil.** 20 görev, 5–10 puanlık bir başarı farkını yakalamaya yetmiyor.
- **Yöntem:** Başarı ve Recall için exact McNemar, süre için Wilcoxon signed-rank. Güven aralıkları bootstrap ile, görevler değil şablon aileleri örneklenerek hesaplandı. Holm düzeltmesi aynı soruyu soran testlere birlikte uygulandı (Haiku başarı 4, lokal başarı 6, lokal süre 6 test). Uçtan uca satırlar 20 görev ve tek koşu. Bu tablodaki testler deney bittikten sonra planlandı, baştan belirlenmiş değildi. Enerji ve maliyet için test yapmadım.

Bütün karşılaştırmaları yeniden hesaplamak için `tool-shortlist-distillation` klasöründe:

```bash
uv run --extra export python scripts/significance.py
```

Script: [significance.py](tool-shortlist-distillation/scripts/significance.py), görev bazında veri: [per_task_results.csv](tool-shortlist-distillation/results/per_task_results.csv).

---

## Sınırlamalar

- **Örneklem küçük.** Uçtan uca test 20 görev ve tek çalıştırma. 1 görev = 5 puan.
- **Ortam sentetik.** 54 araç, gerçek kurumsal kataloglara (yüzlerce araç) göre küçük. Büyük katalogda ne olacağını ölçmedim.
- **LLM izleri az.** 80 hedeflendi, 55 başarılı iz toplandı. Bu yüzden oracle model de raporlandı.
- **Lokal modeller Haiku izleriyle eğitilmiş CatBoost'u kullandı.** Qwen'in kendi izleriyle eğitim denenmedi.
- **Lokalde prefix caching denenmedi.** Qwen3 4B'deki 3 katlık süre kazancı, önbelleksiz tam katalogla karşılaştırıldı. vLLM veya llama.cpp'nin KV cache'i ile tam katalog daha hızlı olabilir.
- **Bir zayıflık:** `task_domain` e5 ile tahmin ediliyor. Cümlede `example.com` gibi bir e-posta adresi geçince görev bazen "email" domain'i sanılıyor. Model bunu diğer özelliklerle telafi ediyor, ama iyileştirilebilir.

## Ne zaman işe yarar?

- Araç listesi dinamikse veya kullanıcıya göre değişiyorsa, yani prompt caching kullanılamıyorsa.
- Prompt işlemenin pahalı olduğu lokal modellerde.
- Context'i zorlayacak kadar büyük kataloglarda (ölçülmedi).

Katalog sabit ve LLM API'den geliyorsa önce prompt caching deneyin.

---

## Kurulum ve çalıştırma

Python 3.11 ve [uv](https://docs.astral.sh/uv/) gerekiyor.

```bash
cd tool-shortlist-distillation
uv sync --extra export
make test
```

**API anahtarı olmadan** (oracle model, offline ölçümler):

```bash
uv run python run.py full --offline-only
```

**Claude Haiku ile** (LLM izleri ve uçtan uca agent). `tool-shortlist-distillation/.env` dosyasına `ANTHROPIC_API_KEY=...` yazın:

```bash
uv run python run.py experiment-small
```

**Lokal model ile** ([Ollama](https://ollama.com) gerekiyor):

```bash
uv run python run.py local-llm --model qwen3:4b-instruct
```

Ayarlar: [config/default.yaml](tool-shortlist-distillation/config/default.yaml). Sonuçlar `results/<mod>/` altına yazılıyor: `report.md`, `summary.json`, `raw_benchmark.jsonl`.

## Veri seti (Excel)

Bütün veri tek dosyada: [dataset/tool_shortlist_dataset.xlsx](tool-shortlist-distillation/dataset/tool_shortlist_dataset.xlsx)

| Sayfa | İçerik |
|---|---|
| `Oku_Beni` | Sayfaların ve her sütunun açıklaması |
| `Gorevler` | 300 görev: talimat, doğru araç dizisi, argümanlar |
| `Arac_Katalogu` | 54 araç: açıklama, argümanlar, ön koşullar |
| `Egitim_LLM` | 2.695 eğitim satırı (Haiku'nun 55 başarılı izi) |
| `Egitim_Oracle` | 9.799 eğitim satırı (200 görevin doğru dizisi) |
| `Test_Karsilastirma` | 100 test karar noktasında BM25 / e5 / CatBoost sıraları |
| `Sonuclar` | Offline, LLM ve uçtan uca sonuçlar |

Yeniden üretmek için:

```bash
uv run python scripts/export_excel.py
```

## Proje yapısı

```
tool-shortlist-distillation/
├── config/default.yaml       deney ayarları
├── data/                     görevler (jsonl) ve araç kataloğu
├── dataset/                  Excel veri seti
├── scripts/
│   ├── export_excel.py       veriyi Excel'e döker
│   ├── make_charts.py        results/ içindeki ölçümlerden grafikleri çizer
│   ├── shortlist_demo.py     kendi cümlenizle kısa liste
│   └── significance.py       p değerleri ve güven aralıkları
├── src/
│   ├── environment.py        simülasyon ortamı ve 54 araç
│   ├── dataset.py            görev üretici
│   ├── agent.py              agent döngüsü (JSON ve native tool calling)
│   ├── collect_traces.py     LLM izlerini toplama
│   ├── features.py           özellik çıkarımı
│   ├── train_catboost.py     eğitim satırları ve CatBoost
│   ├── calibrate.py          kalibrasyon, adaptif k, fallback eşikleri
│   ├── shortlist.py          kısa liste stratejileri
│   ├── benchmark.py          offline, gecikme ve uçtan uca ölçümler
│   └── report.py             rapor
├── tests/                    sızıntı, özellik, kalibrasyon, metrik testleri
└── run.py                    komut satırı
```

---

## English summary

**Can a small CatBoost model, distilled from successful LLM agent traces, shortlist the right tools so the LLM only sees 9 of 54?**

- **Inputs:** the user instruction, the tools called so far, and the fact types obtained so far (`customer`, `order`, ...). All 26 features, including BM25, e5 similarity and precondition checks, are computed internally by `FeatureExtractor`.
- **Data:** 300 synthetic multi-step Turkish tasks from 60 template families in a deterministic simulator. Splits are by template family (200/50/50, zero overlap). CatBoost rows are (decision point × candidate tool). The positive is the tool used in a successful Claude Haiku 5.5 trace. Negatives are same-domain, BM25/e5 hard negatives plus random tools. No gold or future information is used as a feature. Calibration and thresholds use validation data only.
- **Results:** Recall@9 is 99% for CatBoost, 89% for BM25 and 56% for e5. CatBoost put all 11 tools that BM25 missed from its top 9 into the top 9. End-to-end with Haiku, success was 75% on the full catalog and 75–85% with the CatBoost shortlist, with 84.5% fewer tool-schema tokens. The success difference is not statistically significant, and 20 tasks are too few to prove that success was preserved. The Recall@9 gain over BM25 is inconclusive: McNemar p = 0.006, but all 11 wins come from 3 of the 10 test families, and the family-level 95% CI touches 0. On local Qwen3 4B, task time and GPU energy dropped about 3×; the time saving is significant (top-9 JSON: 35 s per task, 95% CI 29–41, Wilcoxon p < 0.001). The full catalog ran without local prefix caching, which I did not test. With a static catalog, full catalog + prompt caching was cheaper than shortlisting.

---

## Lisans

Apache License 2.0. Bkz. [LICENSE](LICENSE).

© 2026 Umut Şahin
