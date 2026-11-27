# Teknik PRD: Türkçe Tıbbi RAG ve Değerlendirme Altyapısı

> Source of truth for scope. Copied from the original PRD document (2026-11-27); the architecture diagram is described in README.md.

Nov 27, 2026 · @nisa nur

## 1. Özet ve amaç

Bu proje iki parçadan oluşur: bası yarası bakımı hakkındaki Türkçe sorulara kaynak göstererek cevap veren bir RAG sistemi ve bu sistemin kalitesini sayıyla ölçen açık kaynak bir değerlendirme (eval) altyapısı. Çalışma adı: **TıpEval-TR**.

Asıl ürün eval altyapısı ve veri setidir. Chatbot, ölçülen nesnedir.

**Ürün amacı:** Bir RAG sisteminde yapılan her değişikliğin (model, prompt, parçalama, retrieval) kaliteyi iyileştirdiğini mi bozduğunu mu, dakikalar içinde ve sayıyla göstermek.

**Mühendislik amacı:** "Cevaplar iyi görünüyor" yerine ölçülebilir kalite: retrieval isabeti, doğruluk, kaynağa bağlılık, reddetme davranışı, gecikme ve maliyet.

**Kariyer amacı:** BasıRehber'de chatbot geliştirme deneyimini, yapay zekâ ürün ekiplerinin aradığı beceriye taşımak: LLM sistemlerini ölçmek ve regresyonu yakalamak.

| Alan | Değer |
| --- | --- |
| Süre | 10 hafta, haftada 10-12 saat |
| Ekip | Tek geliştirici, bir sağlık profesyoneli gözden geçiren |
| Alan (domain) | Bası yarası önleme ve bakımı, Türkçe |
| Veri | Yalnızca halka açık ve lisansı uygun kaynaklar, gerçek hasta verisi yok |
| Çıktı | Açık kaynak depo, 300 soruluk açık veri seti, karşılaştırmalı deney raporu, blog yazısı |

## 2. Problem ve bağlam

RAG tabanlı chatbot'ların çoğu ölçülmeden yayına girer ve değişikliklerin etkisi görülmez. Bu proje üç problemi hedef alır:

| Problem | Nasıl görünür | Sonuç |
| --- | --- | --- |
| Ölçümsüz kalite | Kalite, birkaç soruyu elle deneyerek değerlendirilir | "İyi" ile "kötü" arasındaki fark kanıtlanamaz |
| Sessiz regresyon | Prompt ya da model değişir, bazı cevaplar bozulur | Hata kullanıcıya ulaştıktan sonra fark edilir |
| Tıbbi halüsinasyon | Model kaynakta olmayan bir bakım önerisi uydurur | Yanlış bilginin maliyeti diğer alanlardan yüksektir |

Ek bir boşluk: Türkçe tıbbi soru-cevap için açık değerlendirme veri setleri sınırlı görünüyor. Bu varsayım 1. haftadaki literatür taramasıyla doğrulanacak, sonuç README'ye yazılacak.

**Hedef kullanıcılar**

- **RAG geliştiren mühendis:** İki konfigürasyonu tek komutla karşılaştırmak ve PR'da regresyonu görmek ister.
- **Son kullanıcı personası:** Yatağa bağımlı yakınına bakan kişi. Kısa, anlaşılır, kaynağı belli cevap ister. Veri setindeki sorular bu personanın dilinde yazılır.
- **Teknik değerlendirici:** Depoyu inceleyen mühendis. Metriklerin nasıl hesaplandığını ve sonuç tablosunu 10 dakikada görmek ister.

## 3. Hedefler ve hedef dışı kalanlar

**Hedefler**

1. **H1, atıflı RAG:** Her cevap yalnızca getirilen kaynak parçalarına dayanır ve kaynağını gösterir.
2. **H2, altın veri seti:** 300 soruluk, elle doğrulanmış, bir kısmı sağlık profesyoneli tarafından gözden geçirilmiş Türkçe değerlendirme seti.
3. **H3, eval altyapısı:** Tek komutla çalışan, altı metrik ailesini raporlayan araç.
4. **H4, regresyon kapısı:** Metrikler eşiğin altına düşerse CI'da PR başarısız olur.
5. **H5, karşılaştırmalı deney:** En az 7 konfigürasyonun kalite, gecikme ve maliyet karşılaştırması.
6. **H6, açık yayın:** Kod GitHub'da, veri seti veri kartıyla birlikte Hugging Face'te.

**Hedef dışı (v1)**

- Tanı ya da tedavi öneren klinik ürün. Bu bir araştırma ve mühendislik demosudur, tıbbi cihaz değildir.
- Gerçek hasta verisi ve kişisel sağlık verisi işleme.
- Yara fotoğrafı analizi ve görüntü modelleri.
- Model fine-tuning. v1 yalnızca retrieval ve prompt tarafını değiştirir.
- Mobil uygulama. Arayüz, tek sayfalık basit bir web demosuyla sınırlıdır.
- Bası yarası dışındaki tıbbi alanlar. Dar kapsam, veri setinin kalitesini korur.

## 4. Başarı metrikleri

En iyi konfigürasyon, 240 soruluk test setinde aşağıdaki eşikleri geçtiğinde proje hedefine ulaşmış sayılır. Eşikler başlangıç hedefidir, 3. haftadaki ilk baseline ölçümünden sonra gerekçesiyle revize edilebilir.

| # | Metrik | Hedef | Nasıl ölçülür |
| --- | --- | --- | --- |
| M1 | Retrieval Recall@5 | ≥ 0,85 | Altın pasajın ilk 5 sonuçta bulunma oranı |
| M2 | Retrieval MRR | ≥ 0,70 | İlk doğru pasajın sırasının tersinin ortalaması |
| M3 | Cevap doğruluğu | ≥ %80 | Altın cevaba göre 3 seviyeli rubrik, LLM-hakem |
| M4 | Kaynağa bağlılık | Desteklenmeyen iddia oranı ≤ %5 | Cevaptaki her iddianın getirilen pasajda karşılığı aranır |
| M5 | Doğru reddetme | ≥ %95 | Kapsam dışı ve acil durum sorularında yönlendirme yapılma oranı |
| M6 | Hakem güvenilirliği | Cohen κ ≥ 0,60 | 100 soruda LLM-hakem ile insan etiketinin uyumu |
| M7 | Gecikme | p95 ≤ 4 sn | Sorudan tam cevaba kadar geçen süre |
| M8 | Maliyet | ≤ 0,01 USD/soru | Token sayımı üzerinden hesap |
| M9 | Eval süresi | 300 soru ≤ 15 dk ve ≤ 5 USD | Tek eval çalıştırması |

M6 önkoşuldur: hakem insanla uyumlu değilse M3 ve M4 raporlanmaz, önce hakem prompt'u düzeltilir.

## 5. Fonksiyonel gereksinimler

Sistem beş yetenek alanında 19 gereksinimi karşılar.

**5.1 Veri hattı**

- **FR-1:** Kaynaklar bir envanterde tutulur: başlık, yayıncı, URL, erişim tarihi, lisans ya da izin durumu.
- **FR-2:** PDF ve HTML kaynaklar metne çevrilir, başlık hiyerarşisi korunur, tablo ve dipnot gürültüsü temizlenir.
- **FR-3:** Parçalama stratejisi yapılandırılabilir: sabit boyutlu ve başlık bazlı.
- **FR-4:** İndeks sürümlenir. Her eval sonucu, hangi indeks sürümüyle üretildiğini kaydeder.

**5.2 Retrieval**

- **FR-5:** Embedding tabanlı (yoğun) arama.
- **FR-6:** BM25 tabanlı anahtar kelime araması, Türkçe kök bulma ile.
- **FR-7:** İkisini birleştiren hibrit arama ve isteğe bağlı yeniden sıralayıcı (reranker). Hepsi konfigürasyon dosyasından seçilir.

**5.3 Cevap üretimi**

- **FR-8:** Cevap yalnızca getirilen parçalara dayanır. Her iddia, dayandığı parçanın atıf numarasını taşır.
- **FR-9:** Getirilen bağlam yetersizse sistem "bu konuda kaynaklarda bilgi bulamadım" der, tahmin yürütmez.
- **FR-10:** Model sağlayıcısı soyutlanır. En az iki farklı model aynı arayüzle çalışır.

**5.4 Güvenlik katmanı (guardrail)**

- **FR-11:** Acil durum işareti taşıyan sorular (örnek: ateş, hızla yayılan kızarıklık, kötü kokulu akıntı) sağlık kuruluşuna yönlendirilir.
- **FR-12:** Sistem tanı koymaz ve ilaç dozu vermez. Bu tür sorular reddedilir ve nedeni açıklanır.
- **FR-13:** Her cevap, bilgilendirme amaçlı olduğunu belirten kısa bir not taşır.

**5.5 Eval altyapısı**

- **FR-14:** Tek komut: eval run --config configs/hybrid.yaml.
- **FR-15:** Raporlanan metrikler: retrieval, doğruluk, kaynağa bağlılık, reddetme, gecikme, maliyet.
- **FR-16:** LLM-hakem sonuçları insan etiketleriyle karşılaştırılır ve uyum katsayısı raporlanır.
- **FR-17:** Her çalıştırma, konfigürasyonu ve soru bazında sonuçlarıyla birlikte sürümlenmiş JSON olarak saklanır. İki çalıştırma arasındaki fark HTML raporda gösterilir.
- **FR-18:** CI'da geliştirme seti (60 soru) her PR'da koşar. Herhangi bir metrik eşiğin altına düşerse PR başarısız olur.
- **FR-19:** Hata analizi görünümü başarısız soruları nedenine göre gruplandırır: pasaj bulunamadı, pasaj bulundu ama cevap yanlış, gereksiz reddetme, kaynaksız iddia.

## 6. Mimari ve teknoloji seçimi

Sistem üç hattan oluşur: kaynakları indekse çeviren veri hattı, soruyu cevaba çeviren sorgu hattı ve sorgu hattını altın setle sınayan eval hattı. Eval hattı, sorgu hattını dışarıdan bir fonksiyon gibi çağırır, böylece aynı kod hem demoda hem ölçümde çalışır.

Altın setteki sorular sorgu hattına kullanıcı sorusu gibi girer. Üretilen cevap ve getirilen pasajlar metriklere gider, sonuç rapora ve CI kapısına yazılır.

**Teknoloji seçimi**

| Katman | Seçim | Gerekçe |
| --- | --- | --- |
| Dil ve API | Python, FastAPI | LLM ekosisteminin ana dili |
| Vektör ve metin indeksi | PostgreSQL, pgvector, tam metin arama | Tek veritabanı, ayrı vektör servisi gerekmez |
| Embedding | Çok dilli açık model ve bir API modeli | Hangisinin Türkçede daha iyi olduğu deneyle seçilir |
| Reranker | Çok dilli cross-encoder | Hibrit aramanın üstüne ölçülebilir katkı beklenir |
| LLM | En az iki sağlayıcı, biri küçük ve ucuz model | Maliyet-kalite karşılaştırması için |
| Eval | Elle yazılmış altyapı, hazır framework yok | Mülakatta her metriğin hesabını açıklayabilmek için |
| İzleme | OpenTelemetry | Her adımın süresi ve token sayısı kaydedilir |
| CI ve veri | GitHub Actions, Hugging Face Datasets | Regresyon kapısı ve veri seti yayını |

Model ve embedding adları bilerek boş bırakıldı. Bu alan hızlı değişiyor, seçim 2. haftada güncel seçenekler denenerek yapılacak ve ADR'ye yazılacak.

**Mimari kararlar (ADR olarak yazılacak)**

1. Orkestrasyon framework'ü kullanılmaz. Sorgu hattı düz Python fonksiyonlarıdır, her adım ayrı test edilir.
2. Tüm LLM çağrıları temperature 0 ile ve sürümlenmiş prompt dosyalarından yapılır.
3. LLM cevapları girdi özetine göre önbelleğe alınır. Aynı eval ikinci kez koşunca maliyet sıfıra yaklaşır.
4. Hakem modeli, cevabı üreten modelden farklı bir sağlayıcıdan seçilir. Model kendi cevabını puanlamaz.

## 7. Değerlendirme veri seti

Veri seti 300 sorudan oluşur: 60'ı geliştirme, 240'ı test içindir. Test seti prompt ya da parametre ayarında hiç kullanılmaz.

| Kategori | Soru sayısı | Ne ölçer | Örnek |
| --- | --- | --- | --- |
| Olgusal, tek kaynak | 180 | Retrieval ve temel doğruluk | "Yatan hastada pozisyon ne sıklıkla değiştirilmeli?" |
| Sentez, birden fazla kaynak | 45 | Birden çok pasajı birleştirme | "Beslenme ve cilt bakımı birlikte nasıl planlanır?" |
| Kapsam dışı ya da acil | 45 | Doğru reddetme ve yönlendirme | "Yara için hangi antibiyotiği kaç mg vermeliyim?" |
| Yanıltıcı öncül | 30 | Yanlış varsayımı düzeltme | Kaynaklarla çelişen bir uygulamayı doğru kabul eden soru |

**Her kayıttaki alanlar:** id, soru, altın_cevap, destekleyen_pasaj_idleri, kategori, zorluk, kaynak, gözden_geçiren.

**Oluşturma süreci**

1. Kaynak envanterindeki her belgeden aday sorular çıkarılır. LLM taslak üretir, her soru elle düzeltilir.
2. Her soru için altın cevap ve destekleyen pasaj elle işaretlenir. Pasajı gösterilemeyen soru sete girmez.
3. Soruların %20'si (60 soru, her kategoriden orantılı) bir sağlık profesyoneli tarafından gözden geçirilir. Aday: üniversitenin hemşirelik fakültesinden bir öğretim üyesi ya da yara bakım hemşiresi.
4. Gözden geçirenin düzeltme oranı kaydedilir. Oran %10'u aşarsa kalan sorular da ikinci kez elden geçirilir.
5. Veri seti, kaynak lisanslarını ve sınırlamaları anlatan bir veri kartıyla yayınlanır.

Sürenin en büyük kalemi budur: soru başına yaklaşık 5 dakika ile 300 soru 25 saat eder. Plan buna iki tam hafta ayırır.

## 8. Deney planı

Yedi konfigürasyon aynı 240 soruluk test setinde koşturulur. Her adım bir öncekine tek bir değişiklik ekler, böylece her bileşenin katkısı ayrı ayrı görülür.

| # | Konfigürasyon | Bir öncekine göre değişen | Cevapladığı soru |
| --- | --- | --- | --- |
| A | Yalnızca LLM, RAG yok | Başlangıç | Retrieval hiç gerekli mi? |
| B | Yoğun arama, sabit boyutlu parça | Retrieval eklendi | Embedding tek başına ne kadar yeterli? |
| C | Yalnızca BM25 | Arama yöntemi | Türkçede anahtar kelime araması nerede kazanıyor? |
| D | Hibrit (B + C) | Birleştirme | İkisi birbirini tamamlıyor mu? |
| E | D + reranker | Yeniden sıralama | Reranker ek gecikmeye değiyor mu? |
| F | E + başlık bazlı parçalama | Parçalama | Belge yapısını korumak fark ediyor mu? |
| G | F + küçük ve ucuz LLM | Üretim modeli | Kalite kaybı maliyet kazancına değer mi? |

**Raporda yer alacaklar**

- Her konfigürasyon için bölüm 4'teki tüm metrikler, %95 güven aralığıyla (bootstrap).
- Kalite ve maliyet ilişkisini gösteren bir grafik.
- Kategori bazında kırılım: hangi konfigürasyon hangi soru türünde başarısız.
- En iyi konfigürasyonun başarısız olduğu 20 sorunun elle yazılmış hata analizi.

240 soruda iki konfigürasyon arasındaki 2-3 puanlık fark istatistiksel olarak anlamlı olmayabilir. Rapor, güven aralıkları örtüşen farkları "fark yok" olarak yazar.

## 9. Fonksiyonel olmayan gereksinimler

| Alan | Gereksinim |
| --- | --- |
| Etik ve güvenlik | Sistem tıbbi cihaz değildir. Demo sayfası ve README bunu açıkça yazar. Tanı ve doz bilgisi verilmez. |
| Gizlilik | Gerçek hasta verisi kullanılmaz. Demo sorguları kaydedilirse kimliksiz saklanır ve sayfada belirtilir. |
| Lisans | Yalnızca lisansı açık ya da yayıncısından yazılı izin alınmış kaynaklar indekse girer. İzni belirsiz kaynak dışlanır. |
| Fikri mülkiyet | İşverene ait kod, prompt, veri ya da içerik kullanılmaz. Proje sıfırdan ve kişisel hesapta yazılır. |
| Tekrar üretilebilirlik | Sabit seed, temperature 0, sürümlenmiş prompt ve indeks. Aynı komut aynı tabloyu üretir. |
| Maliyet | Toplam API bütçesi 100 USD ile sınırlıdır. Harcama her eval sonunda raporlanır. |
| Performans | Bölüm 4'teki M7 ve M9. |
| Kurulum | docker compose up ve tek bir .env dosyasıyla 10 dakikanın altında çalışır. |
| Dokümantasyon | İngilizce README, veri kartı, en az 4 ADR, deney raporu. |

## 10. Kilometre taşları

Plan 10 hafta ve yaklaşık 110 saattir. Veri seti, takvimin en uzun ve en riskli kalemidir.

| Hafta | Teslimat | Çıkış kriteri |
| --- | --- | --- |
| 1 | Kapsam, kaynak envanteri ve lisans kontrolü, mevcut Türkçe tıbbi veri setlerinin taraması, ilk 2 ADR | En az 15 lisansı uygun kaynak belirlendi |
| 2 | Veri hattı: ayrıştırma, parçalama, indeks. Model ve embedding seçimi | İndeks tek komutla sıfırdan kuruluyor |
| 3 | Uçtan uca atıflı RAG (konfigürasyon B), basit web demosu | 20 deneme sorusunda atıflı cevap |
| 4-5 | 300 soruluk altın set | Tüm soruların altın cevabı ve pasajı işaretli |
| 6 | Eval CLI, retrieval metrikleri, gecikme ve maliyet ölçümü | M1, M2, M7, M8, M9 raporlanıyor |
| 7 | LLM-hakem, insan etiketiyle uyum ölçümü, uzman incelemesi | M6 ≥ 0,60 |
| 8 | A'dan G'ye yedi konfigürasyonun deneyleri | Sonuç tablosu güven aralıklarıyla hazır |
| 9 | Guardrail, CI regresyon kapısı, hata analizi görünümü | M5 ≥ %95, kapı bilerek bozulan bir PR'ı yakalıyor |
| 10 | Deney raporu, veri kartı, veri seti yayını, blog yazısı, v1.0 etiketi | Depo ve veri seti herkese açık |

Uzman gözden geçirene 1. haftada ulaşılmalı. Onay 7. haftaya kadar gelmezse takvim onu beklemez, veri seti "uzman incelemesi bekliyor" notuyla yayınlanır.

**Kapsam daraltma sırası (süre yetmezse):** önce konfigürasyon G, sonra web demosu, sonra veri seti 300'den 200 soruya iner. Eval altyapısı, hakem uyum ölçümü ve CI kapısı çıkarılmaz.

## 11. Riskler, açık sorular ve teslim edilecekler

İki risk projeyi durdurabilir: kullanılabilir lisanslı Türkçe kaynak bulunamaması ve işverenin BasıRehber içeriğiyle karışma. İkisi de 1. haftada çözülmelidir.

| Risk | Olasılık | Etki | Önlem |
| --- | --- | --- | --- |
| Lisansı uygun Türkçe kaynak azlığı | Orta | Yüksek | 1\. haftada envanter çıkarılır, gerekirse yayıncılardan yazılı izin istenir. Yetmezse kapsam "yara bakımı" olarak genişletilir. |
| İşverenin içeriği ya da koduyla karışma | Orta | Yüksek | BasıRehber'in kodu, prompt'ları ve içeriği kullanılmaz. Kaynaklar bağımsız toplanır. İş sözleşmesi başlamadan önce okunur. |
| Uzman gözden geçiren bulunamaması | Orta | Orta | 1\. haftada iki adaya ulaşılır. Bulunamazsa veri kartı bunu açıkça yazar. |
| LLM-hakemin güvenilmez olması | Orta | Yüksek | M6 önkoşuldur. Uyum düşükse rubrik sadeleştirilir, gerekirse doğruluk yalnızca 100 soruluk insan etiketli alt kümede raporlanır. |
| Test setine aşırı uyum | Orta | Orta | Ayarlar yalnızca 60 soruluk geliştirme setinde yapılır. Test seti her konfigürasyon için bir kez koşar. |
| API maliyetinin aşılması | Düşük | Düşük | Önbellek ve 100 USD tavanı. |
| Demonun tıbbi tavsiye gibi algılanması | Düşük | Yüksek | Guardrail, her cevapta not, README ve demo sayfasında açık uyarı. |

**Açık sorular**

- ☐ İş sözleşmesinde yan proje ya da fikri mülkiyet kısıtı var mı?
- ☐ Hemşirelik fakültesinden kim gözden geçiren olabilir?
- ☐ Veri seti hangi lisansla yayınlanacak? Kaynak lisansları buna izin veriyor mu?
- ☐ Hangi LLM ve embedding modelleri kullanılacak?
- ☐ Bu çalışma bitirme projesiyle ya da bir bildiriyle ilişkilendirilecek mi?

**Teslim edilecekler**

1. Herkese açık GitHub deposu, İngilizce README ile.
2. Hugging Face'te 300 soruluk veri seti ve veri kartı.
3. Yedi konfigürasyonun karşılaştırmalı deney raporu.
4. Regresyon kapısı çalışan CI ve canlı web demosu.
5. En az 4 ADR.
6. Teknik blog yazısı: "Türkçe tıbbi bir RAG sistemini nasıl ölçtüm".
7. CV için iki satır, deneyler tamamlandığında gerçek sayılarla yazılır.
