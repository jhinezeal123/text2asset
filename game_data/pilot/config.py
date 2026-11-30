"""Cấu hình pilot: so sánh các tổ hợp (mô hình sinh ảnh × LoRA) → Idol, trên Kaggle T4 x2.

Mọi tổ hợp dùng chung danh sách đối tượng + phong cách + seed để so sánh công bằng.
"""

# (nhóm, đối tượng). Đủ đa dạng: prop, vũ khí, thiên nhiên, công trình, sinh vật, nhân vật, xe.
SUBJECTS = [
    ("prop", "treasure chest"),
    ("weapon", "medieval sword"),
    ("prop", "health potion bottle"),
    ("prop", "wooden barrel"),
    ("weapon", "sci-fi blaster gun"),
    ("nature", "pine tree"),
    ("nature", "mossy boulder"),
    ("building", "wizard tower"),
    ("building", "small cottage house"),
    ("creature", "cute slime monster"),
    ("creature", "baby dragon"),
    ("character", "knight character"),
    ("character", "robot companion"),
    ("vehicle", "go-kart"),
    ("nature", "crystal cluster"),
    ("building", "mushroom house"),
]

# Phong cách xoay vòng theo chỉ số đối tượng (i % len) → mỗi tổ hợp thấy cùng cặp (đối tượng, phong cách).
STYLES = [
    "low-poly flat-shaded",
    "voxel blocky",
    "cartoon toon-shaded",
    "stylized hand-painted",
    "chunky cute chibi",
    "brick-built blocky toy",
]

TAIL = ("single object, centered, entire object visible, three-quarter front view, slightly from above, "
        "plain white background, soft even lighting, no text")

# Mô hình nền. steps/guidance theo model card. Tất cả không gated.
# t4_dtypes: thứ tự dtype thử trên GPU không có bf16 gốc (ảnh đầu hỏng → thử dtype kế tiếp).
GENS = {
    # fp16 cho NaN trên T4 → chỉ bf16; weights lưu fp8 để vừa GPU0 (xem remote_gen.py)
    # Trên T4: ~228 s/ảnh và LoRA không chạy được với weights fp8 (addmm fp8 chưa có) → chỉ nên chạy trên A100.
    "zit": {"repo": "Tongyi-MAI/Z-Image-Turbo", "steps": 9, "guidance": 0.0, "size": 1024,
            "license": "apache-2.0", "t4_dtypes": ["bf16"], "fp8_storage": True, "t4_skip": True},
    "klein4b": {"repo": "black-forest-labs/FLUX.2-klein-4B", "steps": 4, "guidance": 1.0, "size": 1024,
                "license": "apache-2.0"},
    # bản NF4 đã lượng tử hóa sẵn của FLUX.1-dev (12B không vừa T4 16GB ở fp16); mã hóa prompt trước (2 giai đoạn)
    # ~127 s/ảnh trên một T4, chỉ cần một GPU → chạy 2 tiến trình song song (mỗi GPU nửa danh sách)
    "flux1": {"repo": "diffusers/FLUX.1-dev-bnb-4bit", "steps": 24, "guidance": 3.5, "size": 1024,
              "license": "flux-1-dev-non-commercial", "two_stage": True, "parallel_gpus": True},
}

COMBOS = [
    {"name": "zit_base", "gen": "zit", "lora": None,
     "tmpl": "{style} 3D game asset, {subject}, " + TAIL},
    {"name": "zit_3drender", "gen": "zit",
     "lora": ["artificialguybr/3DRenderStyle-REDMOND-ZIMAGE", "[ZImage.Turbo]3DRenderStyle_Redmond.safetensors"],
     "tmpl": "3D Render Style, 3DRenderAF, {style} {subject}, " + TAIL},
    {"name": "zit_iso", "gen": "zit",
     "lora": ["artificialguybr/ISOMETRIC-REDMOND-ZIMAGE", "[ZImage.Turbo]Isometric_Redmond.safetensors"],
     "tmpl": "ISOMETRIC, ISOMETRICREDM, {style} {subject}, " + TAIL},
    {"name": "klein4b_base", "gen": "klein4b", "lora": None,
     "tmpl": "{style} 3D game asset, {subject}, " + TAIL},
    # ảnh vẽ 2D (giống ảnh concept người dùng thật đưa vào) → đo Idol dựng 3D từ tranh phẳng tốt đến đâu
    {"name": "klein4b_concept", "gen": "klein4b", "lora": None,
     "tmpl": "2D game concept art illustration of a {style} {subject}, hand-drawn digital painting, clean line art, "
             "flat colors, single object, centered, entire object visible, three-quarter front view, "
             "plain white background, no text"},
    {"name": "flux1_gameassets", "gen": "flux1",
     "lora": ["gokaygokay/Flux-Game-Assets-LoRA-v2", "game_asst.safetensors"],
     "tmpl": "wbgmsst, {style} {subject} 3D, white background"},
    {"name": "flux1_toybox", "gen": "flux1",
     "lora": ["renderartist/toyboxflux", "Toy_Box_Flux_v2_renderartist.safetensors"],
     "tmpl": "t0yb0x 3d render of a {style} toy design, {subject}, white background"},
]

SEED0 = 1000

IDOL_REPO = "speridlabs/idol-turbo"          # cùng weights với speridlabs/idol + LoRA turbo + turbo.py
IDOL_DINOV3 = "facebook/dinov3-vith16plus-pretrain-lvd1689m"   # gated (duyệt thủ công), cần HF_TOKEN được duyệt
# Cùng weights ViT-H+/16 LVD-1689M, bản timm không gated (license DINOv3). Dùng qua lớp bọc TimmDinoV3.
IDOL_DINOV3_TIMM = "vit_huge_plus_patch16_dinov3.lvd1689m"
# Bản đóng gói ComfyUI của Idol: DINOv3 ViT-H+ bf16 ở ĐÚNG định dạng transformers (không gated) → nạp thẳng vào
# DINOv3ViTModel, cùng cài đặt Idol dùng khi train. Weights DINOv3 vẫn theo license DINOv3.
IDOL_DINOV3_COMFY = ("Comfy-Org/Idol", "clip_vision/dino_v3_vit_h_bf16.safetensors")
IDOL_VAE_REPO = "black-forest-labs/FLUX.2-klein-4B"            # VAE FLUX.2 không gated (Apache-2.0)


def build_items(n_subjects: int, combos: list[str] | None = None) -> list[dict]:
    """Danh sách (combo, i) cần sinh, kèm prompt và seed."""
    items = []
    for c in COMBOS:
        if combos and c["name"] not in combos:
            continue
        for i, (group, subject) in enumerate(SUBJECTS[:n_subjects]):
            style = STYLES[i % len(STYLES)]
            items.append({
                "id": f"{c['name']}_{i:02d}", "combo": c["name"], "gen": c["gen"], "idx": i,
                "group": group, "subject": subject, "style": style, "seed": SEED0 + i,
                "prompt": c["tmpl"].format(style=style, subject=subject),
                "lora": c["lora"],
            })
    return items
