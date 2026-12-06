# 01 · El yazısı rakam tanıma

[Kaggle + Claude rehberinin](../Kaggle-Claude-AI-Proje-Rehberi.pdf) 5. sayfadaki talimatla kurulan ilk proje.
Tek dosya: [`kaggle_digits.ipynb`](kaggle_digits.ipynb). Veri indirmez, API anahtarı istemez; varsayılan CPU sürümü
yalnızca Kaggle'ın hazır gelen `numpy` ve `scikit-learn` paketleriyle çalışır.

| Adım | Ne yapar |
|---|---|
| Veri | `sklearn.datasets.load_digits()`: 1.797 örnek, 8×8 piksel, değerler 0–16 |
| Bölme | Önce %20 test, kalanın %12,5'i doğrulama → **1.257 / 180 / 360**; iki adımda da `stratify`, `random_state=42` |
| Ön işleme | 64 özelliğe düzleştir, 16'ya böl; aynı fonksiyon tahminde de kullanılır |
| CPU | En sık sınıf taban çizgisi + lojistik regresyon (`C=1`, `max_iter=1000`) |
| GPU/TPU | JAX ile tek cihazlı 64–64–10 ReLU ağı, Adam, tam yığın; en iyi adım doğrulama makro F1'ine göre |

## Kaggle'da çalıştırma

1. Kaggle'da **Create → Notebook** ile boş bir defter aç. Editörde **File → Import Notebook** ile
   `kaggle_digits.ipynb` dosyasını yükle.
2. **Settings → Accelerator** ayarını seç ve defterin ilk kod hücresindeki `MODE` değerini aynı cihaza getir:

   | Accelerator | `MODE` |
   |---|---|
   | None | `"cpu"` (ilk deneme için önerilen) |
   | GPU (ör. T4 x2) | `"gpu"` |
   | TPU (menüde ne sunuluyorsa; ör. v5e-8) | `"tpu"` |

3. **Run All**. Son hücre özet tabloyu ve `Tüm kontroller geçti ✓` satırını basar.
4. Kalıcı çıktı için **Save Version → Save & Run All**. Bitince sürümün **Output** sekmesinden dosyaları indir.
5. İşin bitince açık etkileşimli oturumu durdur; yeniden çalıştırma da kota tüketir.

> GPU oturumunda JAX'in CUDA sürümü hazır gelmeyebilir. Defter bunu anlaşılır bir hatayla söyler; o durumda
> oturumda Internet'i açıp JAX'in GPU sürümünü kurman gerekir (ör. `pip install -U "jax[cuda12]"`). TPU
> oturumu JAX ile gelir. Seçtiğin cihaz yoksa defter `MODE` ile Accelerator ayarının uyuşmadığını söyleyerek durur.

## Çıktılar

Kaggle'da `/kaggle/working/`, yerelde `./outputs/` altına yazılır. CPU sonuçları her modda üretilir; JAX
sonuçları ayrı alt klasöre gider.

| Dosya | İçerik |
|---|---|
| `cpu/baseline.joblib` | Lojistik regresyon + kullanılan ölçek (`input_divisor=16`) |
| `cpu/metrics.json` | Cihaz, kütüphane sürümleri, seed, eğitim süresi, iki modelin doğrulama/test doğruluk ve makro F1'i, referansla eşleşme |
| `cpu/predictions.csv` | 360 test satırı: `sample_id` (orijinal indeks), `y_true`, `y_pred` |
| `cpu/split_indices.json` | Eğitim/doğrulama/test indeksleri |
| `gpu/` veya `tpu/` → `mlp.npz` | En iyi ağ ağırlıkları + ölçek ve katman boyutları |
| `gpu/` veya `tpu/` → `metrics.json` | Gerçek cihaz adı (`device_kind`), JAX sürümü, derleme ve eğitim süresi ayrı, en iyi adım, doğrulama geçmişi |
| `gpu/` veya `tpu/` → `predictions.csv` | JAX ağının 360 test tahmini |

## Kabul koşulları ve defterdeki kontroller

| Rehberdeki koşul | Defterde |
|---|---|
| 1 · Bölmeler kesişmez, 360 tahmin, referans 344 doğru | `assert` ile ayrıklık ve boyut kontrolü; `predictions.csv` 360 satır ve test kimlikleriyle birebir; 344 tutmazsa uyarı verir, bölme ve sürümler kaydedilir |
| 2 · Cihaz seçimle eşleşir, derleme ayrı ölçülür | `jax.devices(MODE)` yoksa açık hata; derleme `lower().compile()` ile ayrı, eğitim süresi `block_until_ready()` sonrası |
| 3 · Diskten yükle, ilk 10 ham görüntü aynı tahmini verir | Her iki model için `assert`; ham 0–16 görüntüler dosyadaki ölçekle dönüştürülür |
| 4 · Çıktılar `/kaggle/working/` altında | Yol otomatik seçilir; CPU modunda JAX'in hiç içe aktarılmadığı da `assert` edilir |

## Yerelde çalıştırma (CPU)

```bash
cd 01-digits
```

```bash
uv run --no-project --python 3.13 --with scikit-learn --with nbconvert --with ipykernel jupyter nbconvert --to notebook --execute kaggle_digits.ipynb --output executed.ipynb
```

`uv` yoksa: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`, ardından
aynı `jupyter nbconvert` komutu. Çıktılar `01-digits/outputs/` altına yazılır (git'e girmez).

**Geliştirici testi (JAX yolunu hızlandırıcı olmadan denemek):** `DIGITS_MODE` ortam değişkeni `MODE`'u geçersiz
kılar; yalnızca yerel test için `jax-cpu` değeri de kabul edilir ve sonuçlar `outputs/jax-cpu/` altına yazılır.

```bash
DIGITS_MODE=jax-cpu uv run --no-project --python 3.13 --with scikit-learn --with jax --with nbconvert --with ipykernel jupyter nbconvert --to notebook --execute kaggle_digits.ipynb --output executed.ipynb
```

## Gözlenen değerler

| Ortam | Model | Test doğru | Doğruluk | Makro F1 | Not |
|---|---|---|---|---|---|
| Mac arm64 · Python 3.13.7 · scikit-learn 1.9.1 · numpy 2.5.5 | En sık sınıf | 36/360 | 0,1000 | 0,0182 | |
| aynı | Lojistik regresyon | 344/360 | 0,9556 | 0,9549 | Referansla aynı; doğrulama 0,9833 |
| aynı · JAX 0.12.1 (`jax-cpu` testi) | JAX MLP 64–64–10 | 350/360 | 0,9722 | 0,9721 | En iyi adım 90; derleme 0,17 sn, eğitim 0,29 sn |
| Kaggle CPU | — | çalıştırılmadı | | | |
| Kaggle GPU | — | çalıştırılmadı | | | |
| Kaggle TPU | — | çalıştırılmadı | | | |

Rehberdeki referans scikit-learn 1.8.0 ile alınmıştı; 1.9.1'de aynı bölme ve aynı sonuç çıktı. Bu küçük veride
hızlandırıcının amacı hız değil, cihazda çalıştırmayı öğrenmektir; GPU/TPU süresi CPU'dan uzun çıkabilir.
Kaggle satırlarını kendi çalıştırmanın `metrics.json` değerleriyle doldur.

## Güvenlik notu

- `baseline.joblib` pickle tabanlıdır: yalnızca kendi ürettiğin dosyayı yükle, başkasından gelen `.joblib`
  dosyasını açma (red-team INP-04). `mlp.npz` `allow_pickle=False` ile yüklenir.
- Defter hiçbir sır kullanmaz. `kaggle.json` ve `.env` `.gitignore`'dadır; repoya koyma (KEY-02).
