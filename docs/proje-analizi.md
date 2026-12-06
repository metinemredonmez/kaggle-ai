# Proje analizi ve yol haritası

*6 Aralık 2026 · Rehber: [Kaggle-Claude-AI-Proje-Rehberi.pdf](../Kaggle-Claude-AI-Proje-Rehberi.pdf)*

## 1. Rehberin durumu

Rehber beş sayfada ücretsiz bir Kaggle oturumunda model eğitip Mac'e indirmeyi anlatıyor: donanım seçimi,
el yazısı rakam örneği, çalıştırılabilir kod, kabul koşulları ve Claude'a verilecek prompt.

**Sayılar tekrar üretilebiliyor.** Rehberdeki kodu Mac'te scikit-learn 1.9.1 ile çalıştırdım (rehber 1.8.0 ile
yazılmış): 1.257 / 180 / 360 bölme, en sık sınıf 36/360 (makro F1 0,0182), lojistik regresyon doğrulamada
0,9833, testte **344/360 · 0,9556 · 0,9549**. Hepsi birebir tuttu.

**Güçlü yanları**

- Veri sözleşmesi net: veri kaynağı, bölme oranları, seed, ön işleme ve beklenen sonuç yazılı.
- Kabul koşulları ölçülebilir: ayrık indeksler, kaydet/yükle eşitliği, `block_until_ready()`, erişilemeyen
  cihaz için "çalıştırılmadı". Çoğu başlangıç rehberinde bu disiplin yok.
- Sır ve kişisel veri yok, önce CPU, kota bilinci var.
- 5. sayfadaki prompt doğrudan uygulanabilir bir şartname; [`01-digits`](../01-digits/) bu şartnameyle kuruldu.

**Düzeltilmesi önerilenler**

| # | Yer | Sorun | Öneri |
|---|---|---|---|
| 1 | s. 2, Model seçimi | "Ayarları doğrulama kümesiyle seç" deniyor ama lojistik regresyon `C=1` ile sabit; ayar seçilmiyor. | Cümleyi "JAX ağında en iyi adım doğrulama ile seçilir" diye daralt. `C` ızgarası eklenirse 344 referansı değişir. |
| 2 | s. 1, TPU | "TPU v5e-8" yazıyor. Tunix Hack'te Kaggle TPU v5e-8 kullanıldı, ama 2026 ortasına ait bazı kaynaklar v6e-8 bildiriyor. | "Menüde ne sunuluyorsa (ör. v5e-8 / v6e-8)" de. Defter cihaz adını sabitlemiyor, gerçek `device_kind`'i yazıyor. |
| 3 | s. 1, Kota | Yalnızca TPU kotası var. Kaggle sabit haftalık rakam yayınlamıyor; sık anılan değerler GPU için ~30 sa, TPU için ~20 sa; oturum sınırı CPU/GPU 12 sa, TPU 9 sa. | GPU oturum sınırını da ekle; "kota göstergesine bak" uyarısı doğru, kalsın. |
| 4 | s. 3–5, GPU | "Paket indirmeden" şartı yalnızca CPU için. GPU oturumunda JAX'in CUDA sürümü hazır gelmeyebilir. | GPU için Internet'i açıp JAX kurma ihtimalini yaz. Defter bunu anlaşılır hatayla söylüyor. |
| 5 | s. 4, Dosyalar | `baseline.joblib` pickle tabanlıdır; başkasının dosyasını yüklemek kod çalıştırabilir. | "Yalnızca kendi ürettiğin `.joblib` dosyasını yükle" notu ekle (red-team INP-04). |
| 6 | s. 3 | "Beklenen çıktı" sürüme bağlı olabilir. | "scikit-learn 1.8.0 ve 1.9.1'de aynı sonuç gözlendi" diye güncelle. |

## 2. Dünyada şu an ne yapılıyor? (2026)

| Örnek | Ne oldu | Senin için ders |
|---|---|---|
| [Google Tunix Hack](https://developers.googleblog.com/en/how-the-community-trained-gemma-to-think-with-tunix-and-tpus/) (Kaggle, kazananlar Mayıs 2026) | Gemma-2-2B / Gemma-3-1B, tek bir 9 saatlik Kaggle TPU v5e-8 oturumunda "düşünen" modele çevrildi. Birinci: SFT + GRPO + rubrik tabanlı ödül. Teslim: writeup + açık notebook + ≤3 dk video. | Rehberdeki JAX/TPU yolu, ücretsiz kotayla gerçek LLM post-training'e açılan kapı. |
| [Gemma 4 Good Challenge](https://blog.google/innovation-and-ai/technology/developers-tools/winning-entries-gemma-4-good-challenge/) (Ağustos 2026) | Etki odaklı Kaggle yarışması. LiteRT ödülü, yaşlılar için tamamen cihazda çalışan bir yürüyüş navigasyonu asistanına gitti. | Jüri "cihazda uçtan uca çalışıyor mu" sorusunu ödüllendiriyor. |
| [Kaggle Community Benchmarks](https://blog.google/innovation-and-ai/technology/developers-tools/kaggle-community-benchmarks/) (Ocak 2026) + [yerel geliştirme](https://blog.google/innovation-and-ai/technology/developers-tools/build-kaggle--benchmarks-locally/) (Haziran 2026) | Herkes `kaggle-benchmarks` SDK'sıyla kendi değerlendirmesini yazıp önde gelen modellere koşturabiliyor, liderlik tablosu çıkıyor. Kodlama ajanı için hazır bir skill da var. | Kendi değerlendirmeni yayımlamak artık bir notebook işi. |
| [Kaggle Game Arena](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/kaggle-game-arena-updates/) (Şubat 2026'da genişledi) | Satrançla başladı; Werewolf ve poker eklendi. Modeller oyunlarda kafa kafaya ölçülüyor. | Değerlendirme statik soru setinden etkileşimli ortama kayıyor. |
| [ARC Prize 2026](https://arcprize.org/competitions/2026) | 2 milyon dolar, üç parkur; ARC-AGI-3 etkileşimli akıl yürütme ortamları. Sonuçlar 4 Aralık 2026'da açıklanacaktı. | Araştırma sınırı; ilk proje için fazla zor, ama izlemeye değer. |
| [Playground Series S6](https://developer.nvidia.com/blog/winning-a-kaggle-competition-with-generative-ai-assisted-coding/) (aylık tablo yarışmaları) | Mart 2026 müşteri kaybı yarışmasını NVIDIA ekibi, LLM ajanlarıyla kurulmuş bir model yığınıyla kazandı. | Düşük riskli, aylık liderlik tablosu pratiği; ajan destekli kodlama işe yarıyor. |

Türkiye'ye ait veriler: Kaggle'da Kandilli deprem kataloğu (1994–2023) ve deprem tweet setleri var. Deprem
kataloğu keşifsel analiz ve görselleştirme için iyi, ama deprem "tahmini" bilimsel olarak desteklenmeyen bir
iddia; proje başlığı olmamalı. Tweet setleri kişisel veri içerir, public bir repo için uygun değil.

## 3. Ne yapmalısın?

Önerim üç basamaklı bir yol. Her basamak bir öncekinin çıktısını kullanıyor ve hepsi ücretsiz Kaggle kotasında
kalıyor.

### Basamak 1 · Rakam tanıma (hazır)

[`01-digits`](../01-digits/) rehberin şartnamesini uyguluyor ve yerelde doğrulandı. Sıradaki iş: Kaggle'da
CPU ve TPU ile bir kez çalıştırıp README'deki "çalıştırılmadı" satırlarını gerçek değerlerle doldurmak.

### Basamak 2 · "Kaggle'da eğit, tarayıcıda çalıştır" (1–2 gün)

`mlp.npz` ağırlıklarını JSON'a çevir; 8×8 ızgarada rakam çizilen tek bir HTML sayfası 64–64–10 ağı tarayıcıda
çalıştırsın ve 10 sınıfın olasılığını göstersin. Sunucu yok, kota yok, paylaşılabilir bir demo. Gemma 4 Good'daki
"cihazda uçtan uca" dersinin en küçük hali; web/mobil tarafındaki deneyimini doğrudan kullanır.

### Basamak 3 · Ana proje: Türkçe yazım benchmark'ı + Gemma'yı Kaggle TPU'da iyileştirmek (3–6 hafta)

1. **Benchmark.** Cevabı kuralla kontrol edilebilen Türkçe görevler: "de/da", "ki", "mi" ayrı mı bitişik mi;
   özel adlara gelen ekler ve kesme işareti; büyük harf kuralları; sayıların yazıyla yazımı. Soruları kendin
   üret (kural tabanlı üretici + elle kontrol edilmiş örnekler), kişisel veri yok, lisans senin.
   `kaggle-benchmarks` ile Kaggle Community Benchmark olarak yayımla: önde gelen modeller Türkçe yazımda nerede
   hata yapıyor, liderlik tablosu gösterir.
2. **Ortam.** Aynı veriyi Prime Lab çalışma alanında bir verifiers ortamına çevir (`prime env init` →
   `prime eval run`). Ödül programatik olduğu için LLM hakemine gerek yok.
3. **Eğitim.** Gemma-3-1B'yi Kaggle TPU'da Tunix ile SFT → GRPO tarifiyle (Tunix Hack kazananlarının yolu)
   eğit, benchmark'ta önce/sonra farkını ölç. Writeup + açık notebook + kısa video ile yayımla.

**Neden bu:** Ödülü doğrulanabilir (otomatik puanlanır), hesaplaması ücretsiz, Kaggle + Claude + Prime Lab'i tek
hikâyede birleştiriyor, ve Türkçe konuşan bir geliştiricinin dünya genelinde fark yaratabileceği dar bir alan.

**Başlamadan önce:** Genel Türkçe değerlendirmeler zaten var (ör. TurkishMMLU, dilbilimsel minimal çiftler için
TurBLiMP). Kaggle Benchmarks'ta ve Hugging Face'te yazım kurallarına odaklı benzer bir set olup olmadığını ara;
varsa farkını (görev türü, otomatik puanlama, eğitim ortamı) netleştir.

**Riskler:** Veri kalitesi her şeyi belirler; ilk 200 örneği elle kontrol et. Yarışma sonlarına doğru Kaggle TPU
kuyruğu uzayabiliyor (Tunix Hack katılımcıları 50–60 kişilik kuyruk bildirdi); eğitimi erken planla.

### Alternatif · Aylık liderlik tablosu pratiği

Daha kısa döngü istersen Playground Series'in o ayki yarışmasına `01-digits`'teki aynı disiplinle gir: sabit
bölme, doğrulama ile seçim, `metrics.json`, kaydet/yükle kontrolü. Her ay bir teslim, ölçülebilir ilerleme.

## Kaynaklar

- [How the community trained Gemma to "Think" with Tunix and TPUs](https://developers.googleblog.com/en/how-the-community-trained-gemma-to-think-with-tunix-and-tpus/)
- [How developers build AI for good with Gemma 4](https://blog.google/innovation-and-ai/technology/developers-tools/winning-entries-gemma-4-good-challenge/)
- [Introducing Community Benchmarks on Kaggle](https://blog.google/innovation-and-ai/technology/developers-tools/kaggle-community-benchmarks/)
- [Kaggle is making AI benchmark creation effortless](https://blog.google/innovation-and-ai/technology/developers-tools/build-kaggle--benchmarks-locally/)
- [Advancing AI benchmarking with Game Arena](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/kaggle-game-arena-updates/)
- [ARC Prize 2026](https://arcprize.org/competitions/2026)
- [Winning a Kaggle Competition with Generative AI–Assisted Coding (NVIDIA)](https://developer.nvidia.com/blog/winning-a-kaggle-competition-with-generative-ai-assisted-coding/)
- [Free Cloud GPUs in 2026 (Kaggle kota ve oturum sınırları)](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- [Kandilli deprem verisi 1914–2023 (Kaggle aynası)](https://baselight.app/u/kaggle/dataset/ozgecinko_turkey_earthquake_data_1914_2023)
