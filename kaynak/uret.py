"""kaynak/*.py dosyalarından notebooks/*.ipynb üretir:  python kaynak/uret.py"""
import json
import re
from pathlib import Path

KAYNAK = Path(__file__).parent
HEDEF = KAYNAK.parent / "notebooks"

KURULUM = """# Sürümler sabit. torch Colab'de hazır gelir.
!pip install -q trl==1.20.0 peft==0.22.0 transformers==5.27.1 datasets==5.2.0 accelerate==1.16.0
# Colab'deki eski torchao sürümü PEFT'in içe aktarılmasını bozabiliyor; bu projede kullanılmıyor
!pip uninstall -y -q torchao"""


def hucreler(metin):
    """'# %%' işaretlerine göre (tür, kaynak) listesi döndürür."""
    sonuc = []
    for parca in re.split(r"(?m)^(?=# %%)", metin):
        if not parca.strip():
            continue
        baslik, _, govde = parca.partition("\n")
        govde = govde.strip("\n")
        if "[markdown]" in baslik:
            sonuc.append(("markdown", "\n".join(re.sub(r"^# ?", "", s) for s in govde.split("\n"))))
        elif m := re.search(r"\[(ortak\w*)\]", baslik):
            sonuc.append((m.group(1), ""))  # kaynak/<ad>.py hücreleri buraya girer
        else:
            sonuc.append(("code", govde))
    return sonuc


def hucre(tur, kaynak, no):
    h = {"cell_type": tur, "id": f"h{no}", "metadata": {}, "source": kaynak.splitlines(keepends=True)}
    if tur == "code":
        h.update(execution_count=None, outputs=[])
    return h


def uret(yol):
    liste = []
    for tur, kaynak in hucreler(yol.read_text(encoding="utf-8")):
        if tur.startswith("ortak"):
            liste += hucreler((KAYNAK / f"{tur}.py").read_text(encoding="utf-8"))
        else:
            liste.append((tur, kaynak))
    liste.insert(1, ("code", KURULUM))  # başlıktan hemen sonra
    defter = {
        "cells": [hucre(t, k, i) for i, (t, k) in enumerate(liste)],
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU"},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    if yol.stem == "01_veri":
        del defter["metadata"]["accelerator"]
    HEDEF.mkdir(exist_ok=True)
    (HEDEF / f"{yol.stem}.ipynb").write_text(json.dumps(defter, ensure_ascii=False, indent=1), encoding="utf-8")
    print("üretildi:", yol.stem)


if __name__ == "__main__":
    for yol in sorted(KAYNAK.glob("0*.py")):
        uret(yol)
