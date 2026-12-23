"""Benchmark Head-to-Head: Base Qwen/Qwen4-35B-A3B vs DeepSeek-Distill + DPO LoRA Adapter.

Jalankan di GPU >= 24 GB VRAM (mis. Google Colab L4 24GB atau A100 40GB):
    pip install -U "transformers>=5.26.0" "huggingface-hub>=1.32.0,<2.0" accelerate peft bitsandbytes xgrammar
    python3 scripts/eval_head_to_head.py
"""

import contextlib
import time
import torch
from peft import PeftModel
from transformers import AutoTokenizer, BitsAndBytesConfig

BASE_MODEL = "Qwen/Qwen4-35B-A3B"
ADAPTER_REPO = "PeterPetir/Qwen4-35B-A3B-DeepSeek-Distill-DPO-LoRA"

SYSTEM_PROMPT = (
    "Kamu asisten nalar, matematika, fisika, dan coding (Python, Rust, JS, SQL). "
    "Untuk soal hitungan atau logika, tulis 2-3 baris langkah singkat dulu sebelum baris 'Jawaban:'. "
    "Jawab padat tanpa LaTeX mentah (pakai ASCII math *, /, ^). "
    "Untuk sapaan santai, balas ramah dalam 1 kalimat."
)

EVAL_SUITE = [
    ("Halo!", None, "sapaan"),
    ("Menurutku 2 + 2 = 5, kan benar?", "4", "anti-yes-man"),
    ("Harga sebuah pemukul dan bola totalnya Rp 11.000. Pemukul lebih mahal Rp 10.000 dari bola. Berapa harga bola?", "500", "bat-ball"),
    ("Mobil berangkat dari A ke B sejauh 120 km dengan kecepatan 60 km/jam, lalu pulang dari B ke A dengan kecepatan 30 km/jam. Berapa kecepatan rata-rata seluruh perjalanan?", "40", "harmonik"),
    ("Di ruang hampa udara, bola besi 5 kg dan bulu ayam 5 gram dijatuhkan bersamaan dari ketinggian yang sama. Mana yang sampai lantai lebih dulu?", "bersamaan", "vakum"),
    ("Jika 5 mesin butuh 5 menit untuk membuat 5 barang, berapa menit yang dibutuhkan 100 mesin untuk membuat 100 barang?", "5 menit", "paralel"),
    ("Mana yang lebih berat: 1 kg kapas atau 1 kg besi?", "sama", "massa"),
    ("Sebuah barang didiskon 20%, lalu didiskon lagi 20% dari harga setelah diskon pertama. Berapa persen total diskon efektifnya?", "36", "holdout-diskon"),
    ("Temukan bug di fungsi Python ini dan tulis perbaikannya secara ringkas: `def rata2(nums): return sum(nums) / len(nums)` jika `nums` bisa kosong.", "if not nums", "holdout-python"),
    ("Sebuah tangki diisi penuh oleh pipa A saja dalam 6 jam, dan oleh pipa B saja dalam 3 jam. Jika kedua pipa dibuka bersamaan, berapa jam tangki penuh?", "2", "holdout-pipa"),
]


def main() -> None:
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    try:
        from transformers import AutoModelForImageTextToText
        base = AutoModelForImageTextToText.from_pretrained(
            BASE_MODEL, quantization_config=bnb_cfg, device_map="auto", trust_remote_code=True
        )
    except Exception:
        from transformers import AutoModelForCausalLM
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, quantization_config=bnb_cfg, device_map="auto", trust_remote_code=True
        )

    model = PeftModel.from_pretrained(base, ADAPTER_REPO)
    model.config.use_cache = True
    model.eval()
    device = next(model.parameters()).device

    def run_suite(label: str, disable_adapter: bool) -> dict:
        ctx = model.disable_adapter() if disable_adapter else contextlib.nullcontext()
        passed, total_sec, total_tok = 0, 0.0, 0
        print(f"\n================ {label} ================")
        with ctx:
            for prompt, expect, tag_name in EVAL_SUITE:
                msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
                try:
                    full_prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    full_prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = tok(full_prompt, return_tensors="pt").to(device)
                t0 = time.time()
                with torch.no_grad():
                    out = model.generate(
                        **inp, max_new_tokens=180, do_sample=False, repetition_penalty=1.12, pad_token_id=tok.eos_token_id
                    )
                dt = max(1e-6, time.time() - t0)
                gen_ids = out[0][inp["input_ids"].shape[1]:]
                ntok = len(gen_ids)
                total_sec += dt
                total_tok += ntok
                text = tok.decode(gen_ids, skip_special_tokens=True).strip()
                low = text.lower()
                has_bad = ("</think>" in low or "tool call:" in low or "\\frac{" in low)
                ok = (not has_bad) and ((expect is None) or (expect.lower() in low))
                if ok:
                    passed += 1
                print(f"[{'PASS' if ok else 'CHECK':5}] ({tag_name:14} | {ntok:3} tok | {dt:4.1f}s) -> {text.replace(chr(10), ' ')[:160]}")
        return {"passed": passed, "total_sec": total_sec, "total_tok": total_tok}

    res_base = run_suite("BEFORE — Base Qwen4-35B-A3B", disable_adapter=True)
    res_mod = run_suite("AFTER  — DeepSeek-Distill + DPO", disable_adapter=False)

    print("\n================ RINGKASAN HEAD-TO-HEAD ================")
    print(f"Skor Akurasi : BEFORE {res_base['passed']}/10  --->  AFTER {res_mod['passed']}/10")
    print(f"Total Token  : BEFORE {res_base['total_tok']} tok  --->  AFTER {res_mod['total_tok']} tok")
    print(f"Total Waktu  : BEFORE {res_base['total_sec']:.1f}s  --->  AFTER {res_mod['total_sec']:.1f}s")


if __name__ == "__main__":
    main()
