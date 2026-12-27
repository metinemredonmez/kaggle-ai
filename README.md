# kaggle-ai

Kaggle'ın ücretsiz CPU/GPU/TPU oturumlarında, kodu Claude ile hazırlanan, tekrar üretilebilir AI projeleri.
Her proje tek bir Kaggle defteri, net bir veri sözleşmesi ve çalıştırılabilir kabul kontrolleriyle gelir.

| Proje | Durum | Sonuç |
|---|---|---|
| [01 · El yazısı rakam tanıma](01-digits/) | Yerelde doğrulandı; Kaggle'da henüz çalıştırılmadı | Lojistik regresyon 344/360 (%95,56); JAX MLP 350/360 (%97,22, CPU testi) |
| 02 · Tarayıcıda rakam tanıma demosu | Planlandı | — |
| 03 · Türkçe yazım benchmark'ı + Gemma'yı Kaggle TPU'da iyileştirme | Planlandı | — |

## Başlangıç

1. [`01-digits/kaggle_digits.ipynb`](01-digits/kaggle_digits.ipynb) dosyasını indir.
2. Kaggle'da **Create → Notebook → File → Import Notebook** ile yükle, Accelerator **None** kalsın.
3. **Run All**: testte 344/360 doğru görürsen hat doğru kurulmuştur.

Ayrıntılar: [01-digits/README.md](01-digits/README.md).

## Kurulum (GitHub'dan çekip yerelde çalıştırma)

Gerekenler: [`gh`](https://cli.github.com) ve [`uv`](https://docs.astral.sh/uv/). `.env`, API anahtarı ya da veri
indirme gerekmez ([`.env.example`](.env.example) yalnızca isteğe bağlı ayarı gösterir).

```bash
gh repo clone metinemredonmez/kaggle-ai
```

```bash
cd kaggle-ai/01-digits
```

```bash
uv run --no-project --python 3.13 --with scikit-learn --with nbconvert --with ipykernel jupyter nbconvert --to notebook --execute kaggle_digits.ipynb --output executed.ipynb
```

Komut hatasız biterse kabul kontrolleri geçmiştir; `outputs/cpu/metrics.json` içinde lojistik regresyon için
344/360 görünür. `uv` olmadan kurulum ve JAX testi: [01-digits/README.md](01-digits/README.md).

## Belgeler

- [Kaggle + Claude proje rehberi (PDF)](Kaggle-Claude-AI-Proje-Rehberi.pdf): donanım seçimi, örnek proje,
  kabul koşulları ve Claude'a verilecek prompt.
- [Proje analizi ve yol haritası](docs/proje-analizi.md): rehberin değerlendirmesi, 2026'dan dünya örnekleri
  ve sıradaki projeler.

## İlkeler

- Önce CPU: hızlandırıcı kotası yalnızca CPU sürümü doğrulandıktan sonra harcanır.
- Test kümesi yalnızca nihai değerlendirmede kullanılır; seçimler doğrulama kümesiyle yapılır.
- Her çalıştırma `metrics.json` (cihaz, sürümler, seed, süre, ölçümler) ve tahmin dosyası bırakır.
- Erişilemeyen ortam "çalıştırılmadı" diye yazılır; tahmini değer yazılmaz.
- Sır yok: `kaggle.json` ve `.env` repoya girmez.
