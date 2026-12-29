# DPO uzman modelleri ve politika üzerinde damıtma (OPD)

Qwen2.5-1.5B-Instruct, MedMCQA'nın Anatomy, Pharmacology ve Pathology derslerinde LoRA + DPO ile eğitilir.
Ders uzmanları OPD ile tek modelde birleştirilir ve bütün veriyle eğitilen tek modelle karşılaştırılır.

## Test sonuçları (3000 soru)

| Model | Doğruluk (%) | Temele göre (puan) |
|---|---|---|
| Temel model | 47,2 | |
| Tüm veri modeli | 55,1 | +8,0 |
| Uzmanlar (her ders kendi uzmanıyla) | 53,0 | +5,8 |
| OPD öğrencisi | 52,4 | +5,3 |

Güven aralıkları, McNemar testleri ve denenen bütün ayarlar: [sonuclar/tam/test/rapor.md](sonuclar/tam/test/rapor.md)

## Klasörler

| Klasör | İçerik |
|---|---|
| `kaynak/` | Defterlerin kaynak kodu (`python kaynak/uret.py` defterleri yeniden üretir) |
| `notebooks/` | Google Colab defterleri |
| `analiz/` | Kayıtlı tahminlerden grafik ve ek analiz |
| `sonuclar/` | Ölçüm dosyaları (JSON) |

Model ağırlıkları ve soru metinleri depoda yoktur; veri `01_veri` ile Hugging Face'ten yeniden üretilir.

## Çalıştırma

Defterleri Colab'e yükleyip sırayla çalıştırın. Dosyalar `MyDrive/dpo_ensemble` altına yazılır.
Asıl koşularda `HIZLI = False` yapın.

1. `01_veri` (GPU gerekmez)
2. `02_temel_model`
3. `03_arama` (beş deneme)
4. `04_egitim` (`hepsi`)
5. `05_opd` (öğrenme oranları: 0.00005, 0.0001, 0.0002)
6. `06_test_rapor`

Grafikler ve ek analiz:

```bash
pip install matplotlib
python analiz/analiz.py sekiller
```

Sürümler defterlerin kurulum hücresinde sabittir: trl 1.20.0, peft 0.22.0, transformers 5.27.1, datasets 5.2.0, accelerate 1.16.0.
