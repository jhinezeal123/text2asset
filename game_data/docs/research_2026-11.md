# Nghiên cứu: dữ liệu chất lượng cao & post-training cho VLM ảnh → Blender (2026-11-30)

Mục tiêu: (tối thiểu) **creature chi tiết cao** từ ảnh tham chiếu; (dài hạn) **scene khổng lồ**.
Student Qwen3.5-9B, teacher Qwen3.8-27B; đã SFT các nguồn code-paired phổ biến.
Mọi arXiv id dưới đây đã đối chiếu tên + ngày trên arxiv.org, trừ chỗ ghi *(chưa kiểm)*.

---

## 0. Ràng buộc đã chốt (2026-11-30): **thuần code, không gọi mô hình 3D làm công cụ**

Mục đích dự án là đo trần của một VLM 9B tự viết bpy dưới nỗ lực training tối đa.
Vì vậy mục 1 chỉ còn là **bằng chứng về độ khó**, không còn là đề xuất kiến trúc.
Mô hình 3D neural chỉ có thể xuất hiện lúc train: làm mục tiêu của reward hoặc ảnh tham chiếu, không bao giờ lúc suy luận.

Các "đòn bẩy" trong phạm vi thuần code, xếp theo mức hứa hẹn:

1. **Thư viện / DSL viết bằng bpy làm môi trường.**
   - Creature của Infinigen chứng minh code *có thể* tả creature chi tiết, nhưng phải dựa trên một thư viện lớn.
   - **aDSL** (2608.17975, 08/2026): LLM mạnh ở quan hệ ngữ nghĩa/không gian và yếu ở số tuyệt đối. Thiết kế DSL dùng toán tử quan hệ giúp
     agent bớt giòn.
   - Áp dụng: cho 9B một thư viện `creature_lib` thuần bpy (thân/chi theo spline + skin/SDF metaball, khớp, đối xứng,
     displacement procedural cho vảy/lông/nếp nhăn, bake normal map).
   - Chương trình ngắn mà chi tiết cao, nên token mang nhiều nội dung hơn và mô hình 9B dễ học hơn.
   - Thư viện có thể **tiến hóa / học dần** từ các chương trình thành công (kiểu library learning).
2. **Chi tiết qua procedural, không qua đỉnh tường minh**:
   - geometry nodes, modifier stack (skin → subsurf → displace bằng noise/voronoi);
   - volume/metaball → mesh;
   - shape keys;
   - normal/AO bake ngay trong bpy cho giới hạn Roblox (≤20K tris).
3. **Dữ liệu tiến hóa** (mục 2): toàn bộ quy trình vốn đã thuần code.
4. **Thuật toán** (mục 3–4): giữ nguyên; ưu tiên credit cấp bộ phận/tiền tố và tinh chỉnh nhiều lượt có phản hồi render.

## 1. Bằng chứng về độ khó: code bpy thuần hiện chạm trần với creature (bối cảnh, KHÔNG phải đề xuất dùng công cụ)

**Bằng chứng code thuần chạm trần với hình hữu cơ**
- **3DCodeBench** (2606.01057, 05/2026), 12 VLM hàng đầu, 212 loại.
  - Creature cần trên 400 dòng code, có khi trên 1000.
  - Model tốt nhất vẫn ra "mảnh rời rạc / khối lơ lửng" với cá, tôm hùm.
  - Nút thắt là tính hợp lý hình học, không phải chạy được.
- **Procedura** (2608.26238, 08/2026) tự nhận: bề mặt hữu cơ tự do "kém tự nhiên hơn neural field".
  Ngay trên benchmark vật cứng chỉ hơn TRELLIS.2 một chút (0.828 so với 0.810).
- **LL3M**: creature là khối cơ bản ghép lại, hay rời phần. **Infinigen creatures**: nhà máy viết tay rất lớn, giống thư viện mẫu hơn.

**Hệ thống lai đã có**
- **LiteReality-Agent** (2610.01863): vật cấu trúc/khớp → code; vật phức tạp → TRELLIS.2; đầu ra là file Blender Python.
- **SceneAssistant** (2603.12238): agent sinh ảnh → Hunyuan3D → lắp scene trong Blender.
- **SAGE** (2602.10116): TRELLIS làm công cụ đặt vật.
- **WorldGen** của Meta (2511.16825): LLM viết blockout procedural → neural dựng scene 50×50 m. Không mở mã.
- **Cầu nối code → chi tiết**:
  - **Hi3D v1.0** (HF `hi3d-official/Hi3Dv1.0`, 10/2026, license riêng *(chưa đọc điều khoản)*): mesh thô + ảnh → hình học 1536³.
  - **Hunyuan3D-Omni** (2509.21245): điều kiện bbox / skeleton / voxel / point cloud.
- **Mô hình image-to-3D**: TRELLIS.2 (MIT, 12/2025, ≥24 GB); FILIGREE3D (2609.34900, 2048³).
  - Hunyuan3D 2.1 **cấm dùng output để train** → chỉ dùng làm công cụ lúc suy luận.
- **LLM sinh mesh trực tiếp** (MeshLLM, MeshWeaver ≈16K faces): chỉ hợp làm công cụ retopo, không làm generator.
- **Lỗ hổng**: chưa thấy bài nào **train RL cho policy điều phối image-to-3D**; mọi hệ lai hiện chỉ dùng prompt.
  Gần nhất là **BlenderFORGE** (2611.10768, 11/2026): Qwen3.5-9B, SFT → RL nhiều lượt trong sandbox, nhưng chỉ cho chỉnh sửa.

**[ĐÃ LOẠI: trái ràng buộc thuần code ở mục 0. Giữ lại chỉ để tham khảo.] Hình thức lai từng đề xuất**

*Creature*:
1. Phân tích: bộ phận, đối xứng, skeleton, tỉ lệ theo stud.
2. Blockout bằng bpy: metaball/SDF/skin modifier + armature, khớp silhouette.
3. Gọi công cụ: `refine(blockout, ref)` (Hi3D), `generate(ref, control=…)` (Hunyuan3D-Omni) hoặc TRELLIS.2. Phụ kiện cứng thì viết code.
4. Hậu xử lý bằng bpy:
   - căn mesh vào blockout;
   - retopo/decimate ≤ 20K tris;
   - UV, bake normal/albedo/AO;
   - rig bằng mẫu hoặc UniRig;
   - LOD.
5. Render → so ảnh → sửa.

*Scene*:
- Code procedural lo địa hình, đường, nhà, khu vực.
- Mỗi vật được định tuyến tới code (vật cứng/khớp), neural (asset hữu cơ chính) hoặc instance thư viện (vật lặp).
- bpy lo va chạm, LOD, chia chunk, ngân sách tris.

**Phần VLM học**: chia bộ phận, định tuyến, code blockout/điều khiển, tham số công cụ, lắp ráp, ngân sách, UV/bake, vật liệu, rig, bố cục.
**Phần giao công cụ**: chi tiết bề mặt, texture, skin weights.

---

## 2. Dữ liệu chất lượng cao: **tiến hóa / tìm kiếm rồi distill** (thay cho ảnh sinh → Idol)

- **CADEvolve** (2602.16317, 02/2026): VLM dẫn dắt tiến hóa chương trình từ khối cơ bản.
  - Kết quả: ~8k generator CAD phức tạp → 1.3M script kèm render.
  - VLM train trên đó đạt SOTA 3 benchmark Image2CAD. Đây là tiền lệ rõ nhất cho "tiến hóa chương trình tạo dữ liệu".
- **Evolution Fine-Tuning / Finch** (2606.29082, 06/2026):
  - OpenEvolve + teacher lớn → 156K bước sửa (cha → con).
  - SFT trên các bước **cải thiện** + KTO (cải thiện vs thoái lui).
  - **Qwen3.5-9B: +10.24% trên tác vụ held-out.** Độ đa dạng tác vụ là động lực chính (15 → 355 tác vụ: +14.1%).
- **Hill Sampling** (2609.25510) và **Simple Baselines are Competitive with Code Evolution** (2602.16805):
  - Baseline đơn giản (lặp lại "sửa chương trình tốt nhất hiện có") ngang hoặc hơn pipeline tiến hóa phức tạp.
  - Thiết lập evaluator và không gian tìm kiếm quan trọng hơn thuật toán. → Bắt đầu bằng hill-climb.
- **Thinking in Blender / SEIG** (2606.02580): agent Blender theo giai đoạn (hình học → vật liệu → bố cục → ánh sáng), không cần train.
  Chia giai đoạn tăng độ trung thực rõ rệt.
- **GEPA** (2507.19457, ICLR'26 Oral): tiến hóa prompt có phản tư + Pareto frontier.
  - Hơn GRPO 6% trung bình (tối đa 20%), ít rollout hơn tới 35×.
  - Cần tín hiệu đánh giá rõ ràng; có nghiên cứu chạy với Qwen3.8-27B cục bộ (2610.26020 *(chưa kiểm)*).
- **optimize_anything** (2605.19633, `pip install gepa`, `gepa.optimize_anything`):
  - Tối ưu bất kỳ văn bản nào (code, prompt, harness).
  - Evaluator trả về điểm + **thông tin phụ dạng ảnh** (render). Có sẵn demo SVG và **3D đa góc** do VLM chấm.
- **P²O** (2603.21877): ảnh mà mọi rollout RL đều thất bại → GEPA tìm prompt cho teacher → distill quỹ đạo thành công vào weights.
  Tối đa +8.2 điểm so với GRPO.

**Pipeline dữ liệu đề xuất**
1. Khóa evaluator. Harness kiểm soát camera, đèn, khung hình (theo RLRF: model từng thu nhỏ viewBox để hack). Seed render cố định.
2. `optimize_anything` chế độ generalization trên **system prompt + harness theo giai đoạn** của teacher 27B: ~50–100 ảnh train + valset, vài trăm đến 1000 lần chấm.
3. Với mỗi ảnh mục tiêu: **hill-climb** 8–32 lần sửa. Lưu mọi cặp cha → con kèm điểm chênh.
4. Với creature: tiến hóa chương trình thuần bpy (có thể gọi `creature_lib`) hướng tới mục tiêu.
   - Mục tiêu đa góc lấy từ mesh creature có sẵn render ra. Mesh chỉ dùng để tính reward lúc tạo dữ liệu.
   - Hoặc ảnh concept đơn (chấm theo silhouette/DINO ở góc input + VLM rubric).
5. Distill (SFT) cả "ảnh → chương trình tốt nhất" **lẫn** "ảnh + render + chương trình → chương trình tốt hơn". Thêm KTO/DPO trên cặp tốt/xấu (offline, chạy được trên T4/TPU).

---

## 3. Thuật toán post-training

**Bài DeepMind kết hợp RL + distill → VOPD: Verifiable On-Policy Distillation** (2611.30325, 23/11/2026; Shi, Ermon, Leskovec, Xu; Stanford + Google DeepMind)
- Coi teacher là reward ngầm (log π_T/π_ref theo token).
- Trong mỗi nhóm prompt, đo tương quan c_x giữa reward verifier và log-ratio teacher.
- Hội tụ về target π_T^(1+λc)·π_ref^(−λc): đẩy **vượt teacher** khi verifier đồng ý, kéo lùi khi bất đồng.
- Kết quả: 4B student đạt 66.38 so với OPD 64.71 và OPD+GRPO 64.75; **student vượt teacher** (64.16). Cộng thô hai loss chỉ được +0.04.
- Setup: 8×A100, verl, G=4, λ=0.25. Khoảng 65% nhóm có phương sai reward bằng 0, phải dùng fallback.
- Liên quan: GKD (2306.13649, gốc của OPD); Reinforced Attention Learning (2602.04884, Google/DeepMind, RL trên attention của MLLM).

**Distillation**
- **On-Policy Distillation** (Thinking Machines, 10/2025):
  - Reverse KL theo token làm advantage.
  - Rẻ hơn RL 50–100× trong thí nghiệm đối chứng; Qwen3: OPD 74.4 / 1.8K GPU-h so với RL 67.6 / 17.9K GPU-h.
  - Cookbook đã chuyển sang Qwen3.5-9B làm student.
- **Sequential Beats Joint** (2609.04108): **OPD trước, RL sau** tốt hơn train chung; OPD là cold-start cho RL tốt hơn SFT.
- **Rủi ro**:
  - **Gains and Collapse in OPD** (2610.03185): OPD có thể hack thành output dài, lặp. Chặn bằng mask response xấu, bắt đầu từ SFT.
  - **Distillation overshoot** (2610.25034, có thí nghiệm cặp Qwen3.5-2B/27B): student vượt teacher rồi suy giảm → **dừng sớm theo validation**.
- **Distilled RL** (2607.17247): hơn OPD, GRPO và OPD+RL khoảng 3 điểm.
- **KDRL / LUFFY**: chèn KD hoặc quỹ đạo teacher vào GRPO cho prompt khó.

**RL**
- **ScaleRL** (2510.13786, Meta, 400K GPU-h):
  - CISPO / GSPO cho tiệm cận cao hơn DAPO/GRPO và ít nhạy với ε_clip.
  - Các núm khác chủ yếu đổi hiệu suất, không đổi trần.
- **ARLArena** (2602.21534, đa lượt): clip cấp chuỗi (GSPO) ổn định nhất: 78.6 so với GRPO 46.2.
- **SAPO** (2511.20347): dùng cho dòng Qwen3-VL.
- Với reward liên tục:
  - bỏ chuẩn hóa std (Dr.GRPO);
  - lọc nhóm có phương sai bằng 0;
  - aggregate theo token;
  - chống sập entropy bằng clip-higher.
- **Tiền lệ trong lĩnh vực**:
  - **cadrille** (2505.22914, ICLR'26): reward 10·IoU / −10 nếu lỗi; chỉ train trên ảnh khó (reward TB < 7.5); G=16, top-4 theo |adv|. IoU 86.1 → 92.2, tỷ lệ invalid → 0%. **Online RL hơn hẳn DPO.**
  - **RLRF** (2505.20793, SVG): **bắt buộc SFT trước RL** (4.42 so với 14.23 MSE). Gặp các kiểu hack: viewBox nhỏ, sập độ dài, chèn chữ.
  - **IR4RL** (2609.34587): reward cấp token từ render các **tiền tố chương trình**, hơn GRPO chỉ dùng outcome.
    Rất hợp với bpy, vốn dựng từng phần.
  - **PartPO** (2611.29213): reward cấp bộ phận, hơn RFT và RL cấp quỹ đạo.
  - **Visual-ERM** (2603.13224): reward embedding (CLIP/DINO) thô, dễ hack; reward model sinh tốt hơn (+8.4).
  - **RULER**: rubric chấm bằng VLM chống hack tốt hơn điểm vô hướng.

---

## 4. Công thức đề xuất cho dự án (theo thứ tự)

0. **Hạ tầng reward**: pool Blender bất đồng bộ + cache.
   - Cổng thực thi: −1 nếu lỗi.
   - Phần chính: 0.5·IoU silhouette đa góc + 0.3·DINO/SigLIP-2 + 0.2·(1 − Chamfer chuẩn hóa).
   - Phạt tris/độ dài chỉ khi đã chạy được.
   - Harness khóa camera/đèn. VLM judge không vào reward chính, chỉ dùng phá hòa / kiểm toán.
1. **SFT** (đã làm). LoRA cả MLP + attention, LR khoảng 10× full-FT (LoRA Without Regret).
2. **Dữ liệu tiến hóa**: GEPA/optimize_anything cho harness teacher → hill-climb từng ảnh → SFT trên chương trình tốt nhất + các bước sửa cải thiện (EFT), cộng KTO.
3. **OPD / VOPD từ 27B**, *chỉ khi* teacher hơn student trên metric render.
   - 64 prompt × 4 mẫu, 100–200 bước, **dừng sớm** theo validation.
   - VOPD gần như miễn phí vì reward render đã có sẵn.
4. **RL ngắn**: GSPO hoặc CISPO + advantage kiểu Dr.GRPO, G=8–16, KL 0, chỉ chạy trên ảnh khó.
   Thêm credit cấp bộ phận / tiền tố (PartPO / IR4RL) cho chương trình dài.
5. **Đa lượt có phản hồi render** (theo BlenderFORGE): reward = điểm cuối + mức cải thiện giữa các lượt.
6. **Vòng cứu P²O**: ảnh mà RL thất bại hoàn toàn → bước 2 → distill lại.

**Phần cứng**
- A100 80GB: OPD / RL bằng TRL hoặc Unsloth.
  Unsloth từng phải tắt vLLM với Qwen3.5 → rollout 4–16K token chậm; cần kiểm lại hỗ trợ hiện tại.
- verl cần nhiều GPU.
- Kaggle T4 / TPU: rollout offline, render, chấm điểm, KTO/DPO.
- Tunix trên TPU: chưa xác nhận hỗ trợ RL cho VLM.

**Kỳ vọng từ các nghiên cứu tương tự**:
- RL sau SFT: +3–9 điểm IoU, tỷ lệ invalid gần 0 (cadrille).
- Prompt-opt + RL so với chỉ RL: +3–5 điểm (mmGRPO 2508.04660 *(chưa kiểm)*).
- EFT ở 9B: khoảng +10%.
- Student có thể vượt teacher (VOPD, RRVF).

## Nguồn
arXiv: 2606.01057, 2608.26238, 2610.01863, 2603.12238, 2602.10116, 2511.16825, 2509.21245, 2609.34900, 2611.10768,
2602.16317, 2606.29082, 2609.25510, 2602.16805, 2606.02580, 2507.19457, 2605.19633, 2603.21877, 2611.30325,
2306.13649, 2602.04884, 2609.04108, 2610.03185, 2610.25034, 2607.17247, 2510.13786, 2602.21534, 2511.20347,
2505.22914, 2505.20793, 2609.34587, 2611.29213, 2603.13224.
Blog: thinkingmachines.ai/blog/on-policy-distillation, thinkingmachines.ai/blog/lora, gepa.dev/blog/2026/02/18/introducing-optimize-anything.
HF: microsoft/TRELLIS.2-4B (MIT), hi3d-official/Hi3Dv1.0 (license other).
