# CLAUDE.md

Kaggle'da çalışan küçük AI projeleri. Genel bakış: [README.md](README.md), yol haritası:
[docs/proje-analizi.md](docs/proje-analizi.md).

- Repo: https://github.com/metinemredonmez/kaggle-ai (**public**: özel belge ve kişisel veri koyma).
- Kurulum ve test: [README.md](README.md) içindeki "Kurulum" bölümü. Ayrı bir build yok; test, defterin baştan sona
  çalışması ve son hücrede `Tüm kontroller geçti ✓` yazmasıdır.
- `.env` ve sertifika gerekmez. Defter çıktıları (`outputs/`, `executed*.ipynb`) yeniden üretilir, commitlenmez.

## GITHUB ÇALIŞMA KURALLARI

- Projenin aslı GitHub'dadır, lokal klasör geçici kopyadır.
- Yeni çekildiyse README'ye göre kur, eksik .env ve sertifikaların adını söyle, değerini sohbete yazdırma.
- İşe git fetch ile başla, güncel main'den ayrı branch aç.
- Bitince test ve build, commit, push, PR. Hepsi geçerse main'e merge et. Kalırsa merge etme, bana söyle.
- Yarım kalan işi de ayrı branch'e pushla. Oturum sonunda pushlanmamış iş bırakma.
- Yeni PDF ve dokümanları da pushla. Sırları asla commitleme.
- Force push yok. Lokal klasörü sadece kullanıcı siler.
- "silme kontrolü" dersem: GitHub'da olmayan bir şey var mı bak, SİLEBİLİRSİN veya SİLME: sebep yaz.
