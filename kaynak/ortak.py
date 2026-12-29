# %% [markdown]
# ## Ortak kod
# Bu hücre bütün defterlerde aynıdır. Elle değiştirme; `kaynak/ortak.py` dosyasını değiştirip `uret.py` çalıştır.

# %%
import gc, json, math, os, random, re, shutil, socket, time, unicodedata
from pathlib import Path

import torch
from datasets import load_dataset

try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    print("Colab dışında çalışıyor, Drive bağlanmadı.")

KOK = Path("/content/drive/MyDrive/dpo_ensemble")
GPU_ZORUNLU = True

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
VERI = "openlifescienceai/medmcqa"
VERI_REV = "91c6572c454088bf71b679ad90aa8dffcd0d5868"

SEED = 42
DERSLER = ["Anatomy", "Pharmacology", "Pathology"]
HARFLER = "ABCD"
VERI_DIZIN = KOK / "veri"

random.seed(SEED)
torch.manual_seed(SEED)


def json_yaz(yol, veri):
    """Yarım dosya kalmasın diye önce geçici dosyaya yazar."""
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    gecici = yol.with_name(yol.name + ".tmp")
    gecici.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(gecici, yol)


def json_oku(yol):
    return json.loads(Path(yol).read_text(encoding="utf-8"))


def cikti_dizini(hizli):
    # Hızlı deneme sonuçları asıl sonuçlara karışmasın
    return KOK / ("hizli" if hizli else "tam")


def veri_oku(ad, adet=None):
    if not (VERI_DIZIN / "manifest.json").exists():
        raise RuntimeError("Veri yok. Önce 01_veri defterini çalıştır.")
    ds = load_dataset("parquet", data_files=str(VERI_DIZIN / f"{ad}.parquet"), split="train")
    return ds if adet is None else ds.select(range(min(adet, len(ds))))


def donanim():
    if not torch.cuda.is_available():
        if GPU_ZORUNLU:
            raise RuntimeError("GPU yok. Çalışma zamanı > Çalışma zamanı türünü değiştir > L4 ya da T4 seç.")
        return {"cihaz": "cpu", "gpu": "cpu", "bf16": False, "fp16": False, "dtype": torch.float32}
    # T4 (kapasite 7.5) bf16'yı donanımda desteklemez; L4 ve A100 destekler
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    return {"cihaz": "cuda", "gpu": torch.cuda.get_device_name(), "bf16": bf16, "fp16": not bf16,
            "dtype": torch.bfloat16 if bf16 else torch.float16}


def model_yukle(hw):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, dtype=hw["dtype"])
    return model.to(hw["cihaz"]), tok


def bellek_bosalt():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def degerlendir(model, tok, ds, parti=16):
    """Asistan cevabının ilk tokeninde A/B/C/D olasılığı en yüksek harfi tahmin sayar."""
    egitimde = model.training
    model.eval()
    harf_id = [tok.encode(h, add_special_tokens=False)[0] for h in HARFLER]
    metinler = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in ds["prompt"]]
    tahmin, kutle = [], []
    for i in range(0, len(metinler), parti):
        x = tok(metinler[i:i + parti], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        logit = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        olasilik = logit.softmax(-1)[:, harf_id]
        tahmin += [HARFLER[j] for j in olasilik.argmax(-1).tolist()]
        kutle += olasilik.sum(-1).tolist()
    if egitimde:
        model.train()
    dogru = [t == g for t, g in zip(tahmin, ds["gold"])]
    return {
        "dogruluk": 100 * sum(dogru) / len(dogru),
        "soru": len(dogru),
        # Düşükse model harfle cevap vermiyor demektir; format kontrol edilmeli
        "harf_kutlesi": sum(kutle) / len(kutle),
        "tahmin": tahmin,
        "dogru": dogru,
    }


class Kilit:
    """Aynı işin iki sekmede birden çalışmasını engeller.
    Drive eşitlemesi gecikebildiği için kesin bir kilit değildir, yanlışlıkla çift çalıştırmaya karşıdır."""

    SURE = 15 * 60

    def __init__(self, dizin, zorla=False):
        self.yol = Path(dizin) / "kilit.json"
        self.sahip = socket.gethostname()
        if self.yol.exists() and not zorla:
            eski = json_oku(self.yol)
            if eski["sahip"] != self.sahip and time.time() - eski["zaman"] < self.SURE:
                raise RuntimeError(
                    f"{dizin} başka bir oturumda çalışıyor görünüyor. O oturum kapandıysa ZORLA = True yap."
                )
        self.yenile()

    def yenile(self):
        json_yaz(self.yol, {"sahip": self.sahip, "zaman": time.time()})

    def birak(self):
        self.yol.unlink(missing_ok=True)
