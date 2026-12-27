# Yapay Zekâ Destekli İç Tehdit Tespit Sistemi

Güvenlik denince akla çoğunlukla dışarıdan gelen saldırganlar gelir. Oysa sisteme zaten giriş yetkisi olan bir kullanıcının (ya da hesabı ele geçirilmiş birinin) davranışını yakalamak daha zordur. Bilişim güvenliği öğrencisi olarak bu projede şu soruya cevap aradım:

> Bir kullanıcının normal davranışını öğrenirsem, ondan sapan hareketleri yakalayabilir miyim?

Bunun için sentetik kullanıcı logları ürettim, dört farklı tespit yöntemini bir kural tabanlı (SIEM benzeri) yaklaşımla karşılaştırdım ve şüpheli olayları risk puanıyla önceliklendirdim.

> ⚠️ Bu bir eğitim projesidir. Gerçek kurum verisiyle denenmemiştir ve üretim ortamında kullanıma hazır değildir.

## Tehdit senaryoları

Veri setinde 100 kullanıcının 30 günlük saatlik kaydı vardır (72.000 satır). Bunlardan 5'i kötü niyetli davranış sergiler.

| Senaryo | Ne oluyor? | Logdaki izi |
|---|---|---|
| Veri sızdırma (`DATA_EXFILTRATION`) | Büyük miktarda veri dışarı aktarılıyor | Yüksek transfer hacmi, mesai dışı işaretli |
| Yetki istismarı (`PRIVILEGE_ABUSE`) | Mesai dışında yoğun dosya erişimi | Çok sayıda farklı kaynağa erişim |
| Kimlik bilgisi hırsızlığı (`CREDENTIAL_THEFT`) | Hesap ele geçirilmeye çalışılıyor | Tekrarlanan başarısız girişler |

Veri yapısı [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) veri setinden esinlenmiştir, ancak PaySim verisi kullanılmaz. Tüm kayıtları `generate_sample_data.py` üretir.

## Sistem nasıl çalışıyor?

```text
Sentetik loglar
      │
Ön işleme (13 özellik, zamana göre %70 eğitim / %10 doğrulama / %20 test)
      │
      ├── Kural tabanlı yaklaşım (karşılaştırma için)
      ├── Isolation Forest ─┐
      ├── Autoencoder ──────┴── Hybrid
      └── LSTM
      │
Risk motoru (0-100 puan)
      │
Yerel LLM açıklaması (Ollama) ──► Dashboard
```

| Yöntem | Temel fikir |
|---|---|
| Isolation Forest | Sıra dışı kayıtlar, rastgele bölmelerle daha çabuk yalnız kalır. |
| Autoencoder | Normal kayıtları yeniden üretmeyi öğrenir; üretemediği kayıt şüphelidir. |
| Hybrid | İlk iki modelin skorlarını eşit ağırlıkla birleştirir. |
| LSTM | Kullanıcının önceki 24 saatine bakıp sıradaki davranışı tahmin eder. |

Autoencoder ve LSTM'i hazır derin öğrenme kütüphanesi kullanmadan, **NumPy ile** yazdım.

Modeller yalnızca normal kayıtlarla eğitilir, eşikler de normal doğrulama kayıtlarından belirlenir. Test verisi sadece son değerlendirmede kullanılır.

## Sonuçlar

Test kümesi: 14.400 kayıt, bunların 108'i anomali.

| Yöntem | Precision | Recall | F1 | Yanlış alarm oranı (FPR) | ROC-AUC |
|---|---|---|---|---|---|
| Kural tabanlı (SIEM) | 0,115 | 0,843 | 0,203 | %4,89 | yok |
| Isolation Forest | 0,138 | 1,000 | 0,242 | %4,72 | 0,999 |
| Autoencoder | 0,126 | 1,000 | 0,224 | %5,23 | 1,000 |
| Hybrid | 0,132 | 1,000 | 0,233 | %4,99 | 1,000 |
| LSTM | 0,129 | 1,000 | 0,228 | %5,11 | 0,998 |

### Bu tabloyu nasıl okumalı?

- **Recall 1,00:** Dört model de testteki 108 anomalinin tamamını yakaladı.
- **Precision düşük:** Isolation Forest 108 gerçek anomaliyle birlikte yaklaşık 675 normal kaydı da alarm olarak işaretledi. Yani her 7 alarmdan yaklaşık 1'i gerçek.
- **Sebebi:** Eşik, normal kayıtların %95'lik dilimine ayarlı; yaklaşık %5 yanlış alarm baştan kabul ediliyor. Anomaliler verinin yalnızca %0,75'i olduğu için bu küçük oran bile gerçek alarmları bastırıyor. SOC ekiplerinin yaşadığı alarm yorgunluğunun küçük bir örneği.
### ROC-AUC neden neredeyse 1?

ROC-AUC, rastgele seçilen bir anomalinin rastgele seçilen bir normal kayıttan daha yüksek skor alma olasılığıdır. Burada 1'e çok yakın çıkmasının nedeni modellerin üstünlüğünden çok **verinin kolay olmasıdır**. Test verisinde hiçbir model kullanmadan:

- yalnızca erişilen farklı kaynak sayısına bakmak ROC-AUC ≈ 0,998,
- yalnızca aktivite skorundaki düşüş oranına bakmak ROC-AUC ≈ 0,990

veriyor. Çünkü veri üretici, normal ve anomali kayıtlarını belirgin biçimde farklı dağılımlardan üretiyor (örneğin ortalama kaynak sayısı 3'e karşı 15). Gerçek loglarda saldırganlar normale daha çok benzeyeceği için bu başarı beklenmemelidir.

ROC-AUC yüksekken precision'ın düşük olması çelişki değildir: ROC-AUC sıralama başarısını ölçer, precision ise seçilen eşiğe ve anomalilerin ne kadar seyrek olduğuna bağlıdır.

## Risk puanlama

Model çıktısı tek başına "bu kullanıcı suçlu" demek değildir. Bu yüzden puanı LLM değil, sabit kurallarla çalışan bir risk motoru hesaplar:

| Gösterge | Puan |
|---|---|
| Kaydı işaretleyen her model | +10 (en fazla 40) |
| Başarısız giriş ≥ 5 / ≥ 10 | +10 / +20 |
| Mesai dışı saat (22:00-06:00) | +10 |
| Veri aktarımı ≥ 500 MB / ≥ 1000 MB | +10 / +20 |
| Farklı kaynak sayısı ≥ 25 | +10 |

**Seviyeler:** 0-29 Düşük, 30-59 Orta, 60-79 Yüksek, 80-100 Kritik.

En yüksek puanlı 10 olay yerel LLM'e gönderilir. LLM yalnızca olayı özetler; puanı, kanıtları ve önerileri risk motoru belirler. Model yerelde çalıştığı için log verisi dışarıdaki bir servise gönderilmez.

## Kurulum

Gereksinimler: Python 3, Git ve isteğe bağlı olarak [Ollama](https://ollama.com).

```bash
git clone https://github.com/elf03/insider-threat-detection.git
cd insider-threat-detection
python -m venv venv
```

Sanal ortamı etkinleştirin:

```powershell
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source venv/bin/activate
```

Kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt
```

LLM açıklamaları için (isteğe bağlı):

```bash
ollama pull llama3.2:1b
```

Ollama çalışmıyorsa analiz yine tamamlanır; raporlarda LLM açıklaması yerine bir uyarı görünür.

## Çalıştırma

```bash
python main.py
python -m http.server 8000 --directory dashboard
```

Ardından http://localhost:8000 adresini açın. Grafikler için internet bağlantısı gerekir (Chart.js CDN'den yüklenir).

Testler:

```bash
python -m pytest -v
```

## Proje yapısı

```text
insider-threat-detection/
├── main.py                    # Tüm akış
├── generate_sample_data.py    # Sentetik log üretici
├── src/
│   ├── data_preprocessing.py
│   ├── isolation_forest.py
│   ├── autoencoder.py
│   ├── hybrid_detector.py
│   ├── lstm_detector.py
│   ├── evaluation.py
│   ├── risk_engine.py
│   ├── threat_explainer.py
│   └── visualization.py
├── dashboard/                 # Web paneli
├── test_risk_engine.py
├── test_threat_explainer.py
└── requirements.txt
```

`main.py` çalışınca `data/` (loglar) ve `results/` (modeller, grafikler, raporlar) klasörleri oluşur.

## Sınırlamalar ve sıradaki adımlar

- Veri sentetik. CERT Insider Threat gibi bir veri setiyle denemek istiyorum.
- Hybrid, diğer iki modelden türediği halde risk puanında ayrı bir "model" sayılıyor.
- Eşik için precision / yanlış alarm dengesi ayrıca incelenmeli.
- LLM açıklama testi, test ettiği metodu taklit (mock) ediyor. Ollama isteğinin taklit edilmesi daha doğru olur.
- Sentetik anomaliler daha gerçekçi (normale daha yakın) hale getirilmeli.

## Etik not

Kullanıcı davranışını izlemek kişisel veriyle ilgilidir. Gerçek bir ortamda KVKK'ya uygunluk, çalışanların bilgilendirilmesi ve erişim kısıtlaması gerekir. Sistemin işaretlediği kayıt bir suçlama değil, bir insanın incelemesi gereken bir ipucudur.
