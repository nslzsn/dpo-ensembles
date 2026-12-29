## Doğruluk (%), test kümesi, toplam 3000 soru

Köşeli parantez: %95 güven aralığı.

| Model | Anatomy | Pharmacology | Pathology | Toplam |
|---|---|---|---|---|
| Temel | 41,4 [38,4-44,5] | 50,4 [47,3-53,5] | 49,7 [46,6-52,8] | 47,2 [45,4-49,0] |
| Uzman Anatomy | 44,6 [41,5-47,7] | 55,5 [52,4-58,6] | 51,9 [48,8-55,0] | 50,7 [48,9-52,5] |
| Uzman Pharmacology | 43,4 [40,4-46,5] | 59,9 [56,8-62,9] | 52,8 [49,7-55,9] | 52,0 [50,2-53,8] |
| Uzman Pathology | 43,1 [40,1-46,2] | 56,5 [53,4-59,5] | 54,5 [51,4-57,6] | 51,4 [49,6-53,2] |
| Tüm veri | 48,5 [45,4-51,6] | 59,3 [56,2-62,3] | 57,6 [54,5-60,6] | 55,1 [53,3-56,9] |
| OPD öğrenci | 44,9 [41,8-48,0] | 58,8 [55,7-61,8] | 53,6 [50,5-56,7] | 52,4 [50,6-54,2] |
| Uzmanlar (kendi dersinde) | 44,6 [41,5-47,7] | 59,9 [56,8-62,9] | 54,5 [51,4-57,6] | 53,0 [51,2-54,8] |

## Asıl karşılaştırma: OPD öğrenci - Tüm veri

| Ders | Soru | Fark (puan) | Yalnız OPD öğrenci doğru | Yalnız Tüm veri doğru | p |
|---|---|---|---|---|---|
| Anatomy | 1000 | -3,6 | 78 | 114 | 0,011 |
| Pharmacology | 1000 | -0,5 | 79 | 84 | 0,754 |
| Pathology | 1000 | -4,0 | 71 | 111 | 0,004 |
| Toplam | 3000 | -2,7 | 228 | 309 | <0,001 |

Asıl sonuç Toplam satırıdır; ders satırları ikincildir.

## Temel modele göre (toplam)

| Model | Fark (puan) | p |
|---|---|---|
| Uzman Anatomy | +3,5 | <0,001 |
| Uzman Pharmacology | +4,9 | <0,001 |
| Uzman Pathology | +4,2 | <0,001 |
| Tüm veri | +8,0 | <0,001 |
| OPD öğrenci | +5,3 | <0,001 |
| Uzmanlar (kendi dersinde) | +5,8 | <0,001 |

## Denenen ayarlar (geliştirme kümesi)

| Deney | lr | beta | epoch | Geliştirme doğruluğu | GPU |
|---|---|---|---|---|---|
| Arama (Pharmacology) | 0.0001 | 0.3 | 1 | 61,1 | NVIDIA L4 |
| Arama (Pharmacology) | 0.0001 | 0.1 | 1 | 61,0 | NVIDIA L4 |
| Arama (Pharmacology) | 1e-05 | 0.1 | 1 | 58,5 | Tesla T4 |
| Arama (Pharmacology) | 0.0002 | 0.1 | 1 | 60,2 | NVIDIA L4 |
| Arama (Pharmacology) | 5e-05 | 0.1 | 1 | 59,3 | NVIDIA L4 |
| Anatomy | 0.0001 | 0.1 | 1 | 44,5 | Tesla T4 |
| Anatomy | 0.0001 | 0.1 | 2 | 44,0 | Tesla T4 |
| Anatomy | 0.0001 | 0.1 | 3 | 44,1 | Tesla T4 |
| Pathology | 0.0001 | 0.1 | 1 | 58,0 | Tesla T4 |
| Pathology | 0.0001 | 0.1 | 2 | 58,6 | Tesla T4 |
| Pathology | 0.0001 | 0.1 | 3 | 58,2 | Tesla T4 |
| Pharmacology | 0.0001 | 0.1 | 1 | 59,1 | Tesla T4 |
| Pharmacology | 0.0001 | 0.1 | 2 | 62,0 | Tesla T4 |
| Pharmacology | 0.0001 | 0.1 | 3 | 62,0 | Tesla T4 |
| tum_veri_1 | 0.0001 | 0.1 | 1 | 56,2 | Tesla T4 |
| tum_veri_1 | 0.0001 | 0.1 | 2 | 56,1 | Tesla T4 |
| tum_veri_1 | 0.0001 | 0.1 | 3 | 56,7 | Tesla T4 |
| tum_veri_2 | 5e-05 | 0.1 | 1 | 54,9 | Tesla T4 |
| tum_veri_2 | 5e-05 | 0.1 | 2 | 55,5 | Tesla T4 |
| tum_veri_2 | 5e-05 | 0.1 | 3 | 55,5 | Tesla T4 |
| OPD | 0.0001 | - | 1 | 52,5 | Tesla T4 |
| OPD | 0.0001 | - | 2 | 53,3 | Tesla T4 |
| OPD | 0.0001 | - | 3 | 53,9 | Tesla T4 |
| OPD | 0.0002 | - | 1 | 50,5 | Tesla T4 |
| OPD | 0.0002 | - | 2 | 51,9 | Tesla T4 |
| OPD | 0.0002 | - | 3 | 53,0 | Tesla T4 |
| OPD | 5e-05 | - | 1 | 54,2 | Tesla T4 |
| OPD | 5e-05 | - | 2 | 54,5 | Tesla T4 |
| OPD | 5e-05 | - | 3 | 54,7 | Tesla T4 |

## Kullanılan ekler

| Model | Ek |
|---|---|
| Temel | temel model |
| Uzman Anatomy | egitim/Anatomy/epoch_1 |
| Uzman Pharmacology | egitim/Pharmacology/epoch_2 |
| Uzman Pathology | egitim/Pathology/epoch_1 |
| Tüm veri | egitim/tum_veri_1/epoch_1 |
| OPD öğrenci | opd/lr_5e-05/epoch_1/student |