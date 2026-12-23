# Qwen4-35B-A3B DeepSeek v4.1 Flash Distill + QLoRA + DPO (`LoRA Adapter · MoE`)

**Proof of Concept (PoC) penyelarasan efisiensi & ketuntasan pada model besar `Qwen/Qwen4-35B-A3B` (~35B total parameter MoE, ~3B aktif/token)** menggunakan **Response-Based Knowledge Distillation (`1.408` baris emas dari `deepseek-v4.1-flash`) + QLoRA 4-bit (MoE-Safe) + DPO (*Direct Preference Optimization*)** di **Google Colab A100 40 GB** — menghasilkan adapter LoRA super ringan (**`4.1 MB`**) yang membuat jawaban selesai **`1.6×` lebih cepat** dan **`38.5%` lebih hemat token** tanpa menurunkan kecerdasan (**`10/10` tetap utuh**).

> **Catatan transparan:**
> - Berbasis **`Qwen/Qwen4-35B-A3B` standar** (bukan model *uncensored/abliterated*).
> - Adapter final murni menggunakan **DeepSeek-Distill (`1.408` baris) + QLoRA + DPO** (tahap NKC pada notebook sengaja dilewati demi efisiensi kuota A100, dan `100%` data guru berasal dari `deepseek-v4.1-flash`).
> - Model `35B` membutuhkan **GPU ≥ 24 GB VRAM** (seperti Colab L4 / RTX 3090/4090 / A100) atau **RAM ≥ 32 GB** jika di-merge ke GGUF `Q4_K_M` — **tidak untuk laptop RAM 8 GB** (untuk laptop RAM 8 GB 100% CPU-only, lihat rilis `Qwen3.5-2B v3` atau `Qwen3.5-4B-Distill`).

- **Model GGUF Standalone (`Q4_K_M` · `33.59 GiB`, Hugging Face):** [PeterPetir/Qwen4-35B-A3B-DeepSeek-v4.1-Flash-DPO-Q4KM-GGUF](https://huggingface.co/PeterPetir/Qwen4-35B-A3B-DeepSeek-v4.1-Flash-DPO-Q4KM-GGUF)
- **Adapter LoRA (`4.1 MB`, Hugging Face):** [PeterPetir/Qwen4-35B-A3B-DeepSeek-Distill-DPO-LoRA](https://huggingface.co/PeterPetir/Qwen4-35B-A3B-DeepSeek-Distill-DPO-LoRA)
- **Rilis Ringan Laptop 8 GB (`Qwen3.5-2B v3 Q6_K`):** [peterpetir123/qwen3.5-2b-deepseek-distill-dpo-nkc](https://github.com/peterpetir123/qwen3.5-2b-deepseek-distill-dpo-nkc)
- **Portfolio:** [peterpetir123.github.io](https://peterpetir123.github.io)

---

## 1. Tahapan (*Step-by-Step*) Pipeline

1. **Generate Dataset di Runtime CPU Gratis (`0` kuota GPU):**
   - Membuat **`1.344` baris baru 100% bersih** dari guru `deepseek-v4.1-flash` (`0` JSON rusak, `0` kebocoran `<think>`/`</think>`/`freepi_plan`, `0` duplikat).
   - Komposisi pilar: *anti-halusinasi & anti-yes-man* (`348`), *math word problems* (`341`), *physics concepts* (`321`), *logic deduction* (`302`), *code debug* (`24`), *structured extraction* (`8`).
   - Digabung dengan `64` baris `GOLD_ANCHORS` (`4×`) → total **`1.408` baris emas** (sengaja dijaga selektif agar tidak merusak kecerdasan bawaan `35B-A3B`).
2. **QLoRA 4-bit (MoE-Safe) di NVIDIA A100-SXM4-40GB (`Bfloat16`):**
   - Menggunakan `Unsloth` (`2026.12.14`, *Fast `Qwen4_MoE` patching*) + `Transformers 5.27.1` + `xgrammar`.
   - Menargetkan proyeksi attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `r=16, α=32`, `1 epoch`) agar *expert routing* MoE tetap utuh.
3. **DPO (*Direct Preference Optimization*) Langsung di Atas 4-bit LoRA:**
   - Dilatih dengan `TRL DPOTrainer` pada pasangan `chosen` vs `rejected` tanpa perlu merge `BF16` 70 GB di tengah jalan — menekan jawaban bertele-tele, loop `</think>`, *yes-man*, halusinasi file, dan LaTeX mentah.
4. **Evaluasi Head-to-Head (`BEFORE` vs `AFTER`) & Distribusi:**
   - Diuji memakai `model.disable_adapter()` pada **10 soal identik** (termasuk **3 soal *holdout* baru**).

Notebook reproduksi lengkap tersedia di [`pipeline/colab_qwen4_35b_a3b_qlora_dpo_nkc.ipynb`](./pipeline/colab_qwen4_35b_a3b_qlora_dpo_nkc.ipynb).

---

## 2. Hasil Benchmark Objektif (`BEFORE` vs `AFTER`)

Diukur langsung di **Google Colab NVIDIA A100-SXM4-40GB (`Bfloat16`, `load_in_4bit=True`, `max_new_tokens=180`, `do_sample=False`)** dengan `model.disable_adapter()` vs adapter aktif:

| Metrik | **BEFORE (`Base Qwen4-35B-A3B`)** | **AFTER (`DeepSeek-Distill + DPO`)** | Perubahan Nyata |
|---|---:|---:|---|
| **Skor Akurasi (10 soal, 3 holdout)** | **`10 / 10`** | **`10 / 10`** | **0% penurunan kecerdasan** |
| **Total Token Jawaban** | `1.131 tok` *(2 soal terpotong di batas 180 tok)* | **`696 tok`** *(10/10 selesai tuntas)* | **`-38.5%` lebih padat & hemat token** |
| **Waktu Soal 2–10** *(adil, tanpa cold-start soal 1)* | `333.1 detik` | **`206.9 detik`** | **`1.6×` lebih cepat selesai** |
| **Format & Kebersihan** | Bertele-tele (`## Penyelesaian`, emoji) | **100% konsisten `Langkah → Jawaban:`**, `0` LaTeX, `0` loop | **Jauh lebih disiplin & siap pakai** |

> **Catatan jujur pengukuran:** Pada log mentah, soal ke-1 `BEFORE` (`sapaan`) memakan `194.0s` akibat *cold-start* kompilasi kernel pertama kali (total mentah `527.1s → 210.6s`). Angka perbandingan adil tanpa *cold-start* (soal 2–10) adalah **`333.1s → 206.9s` (`1.6×` lebih cepat selesai)**.

---

## 3. Spesifikasi Minimum & Tech Stack

### Minimal Hardware
| Kebutuhan | GPU / VRAM | RAM Sistem | Storage Kosong |
|---|---|---:|---:|
| **Generate Dataset (API Guru)** | `0 GPU` (CPU gratis) | `4–8 GB` | `< 100 MB` |
| **Inferensi / Uji Pakai (GPU)** | **Min. 24 GB VRAM** *(Colab L4, RTX 3090/4090)* | `32 GB` | `~80 GB` *(cache HF)* |
| **Inferensi CPU-Only (GGUF `Q4_K_M`, jika di-merge)** | `0 GPU` | **Min. 32 GB** | `25 GB SSD` |
| **Training Ulang (QLoRA + DPO)** | **A100 40 GB** *(atau L4 24 GB mode hemat `r=8`)* | `50–83 GB` | `100 GB+` |

### Tech Stack
`Qwen/Qwen4-35B-A3B` · `deepseek-v4.1-flash` (Teacher API) · `Google Colab (CPU + A100 40GB)` · `Unsloth 2026.12.14` · `Transformers 5.27.1` · `TRL (SFTTrainer & DPOTrainer)` · `PEFT (LoRA)` · `BitsAndBytes (NF4)` · `PyTorch 2.14 + CUDA 13.0` · `xgrammar`

---

## 4. Cara Pakai (GGUF Standalone & LoRA Adapter)

### Opsi A — GGUF Standalone (`Q4_K_M` · `33.59 GiB`, `llama-server` / Ollama)
```bash
wget -c https://huggingface.co/PeterPetir/Qwen4-35B-A3B-DeepSeek-v4.1-Flash-DPO-Q4KM-GGUF/resolve/main/Qwen4-35B-A3B-DeepSeek-v4.1-Flash-DPO-Q4_K_M.gguf

# llama-server
llama-server -m Qwen4-35B-A3B-DeepSeek-v4.1-Flash-DPO-Q4_K_M.gguf \
  --alias Qwen4-35B-A3B-DPO --host 127.0.0.1 --port 8081 \
  --ctx-size 8192 --jinja --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0

# atau Ollama
ollama create qwen4-35b-a3b-dpo -f Modelfile && ollama run qwen4-35b-a3b-dpo
```

### Opsi B — LoRA Adapter (`4.1 MB`, Colab L4 24 GB / A100)

```bash
pip install -U "transformers>=5.26.0" "huggingface-hub>=1.32.0,<2.0" accelerate peft bitsandbytes xgrammar
python3 scripts/eval_head_to_head.py
```

Atau pasang adapter langsung di Python:
```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B", trust_remote_code=True)
base = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen4-35B-A3B", quantization_config=bnb, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(base, "PeterPetir/Qwen4-35B-A3B-DeepSeek-Distill-DPO-LoRA")
model.config.use_cache = True
```
