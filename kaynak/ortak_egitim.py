# %% [markdown]
# ## Ortak eğitim kodu
# Eğitim yapan defterlerde aynıdır (`kaynak/ortak_egitim.py`).

# %%
from peft import LoraConfig
from transformers import TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from trl import DPOConfig, DPOTrainer

BERABERLIK = 1.0      # puan
SON_ESIK = 5.0        # temelin bu kadar altı: başarısız say


def lora_ayari():
    return LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")


def son_saglam_kayit(dizin, hw):
    """Kopma sırasında yarım kalan kayıtları siler, en son sağlam kaydı döndürür."""
    while dizin.exists() and (yol := get_last_checkpoint(str(dizin))):
        gerekli = ["trainer_state.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt"]
        if all((Path(yol) / f).exists() and (Path(yol) / f).stat().st_size > 0 for f in gerekli):
            # fp16 kaydında scaler.pt bulunur, bf16 kaydında bulunmaz; biri diğerinde devam edemez
            if (Path(yol) / "scaler.pt").exists() != hw["fp16"]:
                eski = "fp16 (T4)" if not hw["fp16"] else "bf16 (L4/A100)"
                raise RuntimeError(
                    f"Yarım kalan kayıt {eski} ile alınmış, bu oturum {hw['gpu']}. "
                    f"Aynı GPU türüne dön ya da baştan eğitmek için şu klasörü sil: {dizin.parent}"
                )
            return yol
        print("Yarım kayıt siliniyor:", yol)
        shutil.rmtree(yol)
    return None


def dpo_ayari(dizin, lr, beta, epoch, hw, hizli):
    return DPOConfig(
        output_dir=str(dizin / "kayitlar"),
        learning_rate=lr, beta=beta, num_train_epochs=epoch,
        per_device_train_batch_size=8, max_length=1024,
        bf16=hw["bf16"], fp16=hw["fp16"],  # ikisi de açıkça verilmeli
        gradient_checkpointing=True,
        logging_steps=2 if hizli else 10,
        logging_nan_inf_filter=False,  # açık kalırsa nan kayıp gizlenir
        save_strategy="steps", save_steps=5 if hizli else 50, save_total_limit=1,
        report_to="none", seed=SEED, data_seed=SEED,
    )
