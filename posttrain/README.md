# posttrain — môi trường & thuật toán post-training (thuần bpy)

Mục tiêu: kiểm tra một VLM 4B (`tencent/Youtu-VL-4B-Instruct`, chuyển từ Qwen3.5-9B ngày 2026-12-02) có thể **chỉ bằng code Blender Python** dựng asset/creature/scene chi tiết
từ ảnh tham chiếu hay không. Không có mô hình 3D sinh hình nào được dùng lúc suy luận. Mesh ngoài (Objaverse…) chỉ làm
**đáp án để chấm** lúc train. Thư mục này độc lập, không đụng `colab/phase0`, `tools`, `results`.

```
env/harness.py     chạy TRONG Blender: sandbox (AST allowlist + builtins an toàn + timeout), thống kê hình học, render 4 góc chuẩn;
                   chương trình chia khối "# @part <tên>" → chạy từng khối, gắn nhãn bộ phận, lỗi kèm error_part,
                   bbox từng bộ phận, ảnh ID bộ phận partid_*.png (job part_ids), bản đồ pháp tuyến/độ sâu
                   normal_*.png + depth_*.png (job maps)
env/maps.py        (CPU) đọc/so normal + depth map theo góc: IoU, lệch đường viền px, góc lệch pháp tuyến, độ gồ ghề,
                   sai số độ sâu; theo bộ phận: lỗi pháp tuyến, độ dời ngang + phồng/lún suy từ độ sâu; đối xứng gương;
                   map sheet (ý tưởng gokayfem/image-to-sculpt)
env/pool.py        BlenderPool: N tiến trình Blender bền, timeout/respawn, chạy được trên Windows & Linux
env/reward.py      Scorer: IoU silhouette + DINOv2 + edge-F1 (chi tiết) + F-score@2%/5% + normal consistency + Chamfer
                   + nrm (pháp tuyến theo ảnh, khi target có maps),
                   phạt tris>20K và vỡ mảnh; bất biến xoay/lật (tuỳ chọn)
env/targets.py     dựng target từ code GT hoặc mesh (+license) → tasks.jsonl
lib/creature_lib.py  thư viện thuần bpy cho creature (khung xương → thân kín, sừng/gai/vuốt/răng/cánh, displacement, vật liệu)
lib/t2a_lib.py     thư viện low-poly kiểu Roblox: box/wedge/cylinder/cone/sphere/torus/lathe/extrude/capsule/tube,
                   array/ring/mirror/cut/paint, get(tên khối); mọi hình đặt theo tâm + kích thước hộp bao, màu theo tên/hex;
                   hình tự do: loft (mặt cắt đổi dần), sweep (đường viền dọc đường đi), hull (bao lồi quanh điểm),
                   mesh (đỉnh + mặt, kiểu LLaMA-Mesh; đỉnh không bị bộ khớp số chỉnh); biến dạng bend/taper/twist
lib/examples/      10 chương trình mẫu bằng t2a_lib: tài liệu, smoke test, đáp án cho oracle (rocket, garden_lamp
                   dùng hình tự do, chưa đưa vào oracle)
lib/api_doc.py     sinh tài liệu API (creature_lib, hoặc --t2a cho t2a_lib) để chèn vào system prompt
agent/             vòng "nhìn rồi sửa từng bộ phận" (H-04):
  program.py       chương trình chia khối, đọc lệnh sửa của model (# @part / @delete / @revert / @done)
  feedback.py      so render với tham chiếu, quy về từng bộ phận (thò ra hướng nào, thiếu gần bộ phận nào, màu), overlay
  session.py       trạng thái một phiên: giai đoạn, hoàn tác khi lỗi, best, quan sát gửi model
  auto.py          bước TỰ ĐỘNG sau mỗi lượt: giảm tam giác → khớp hằng số (pattern search theo điểm render rẻ) → khớp màu
  params.py        đọc/ghi hằng số trong code, giảm sides/segments, viết lại màu, sửa lỗi cú pháp máy móc
  run.py           chạy nhiều task đồng bộ theo lượt, chấm chung pool; policy hf (Youtu-VL batch GPU) | api (OpenAI-compatible) | oracle
  prompts/system.txt  system prompt (tài liệu t2a_lib tự nối vào cuối)
models/
  youtu_vl.py      nạp & vá `tencent/Youtu-VL-4B-Instruct` cho train (bs>=1, chunked CE loss, tắt dense_logits, GC, đóng băng siglip2, stub pydensecrf)
data/random_creatures.py  sinh chương trình creature ngẫu nhiên → dữ liệu CÓ CẶP ảnh↔code không giới hạn
algo/losses.py     GRPO / Dr.GRPO / DAPO / GSPO / CISPO, TIS, KL k3, OPD, VOPD, logprob theo khối
algo/prompting.py  định dạng prompt khớp SFT (sft_gpu.py / eval_adapter.py)
algo/rewarder.py   code → pool → Scorer, cache theo hash
algo/code_style.py kiểu code lib / bpy thuần / trộn (lưới an toàn chống thiên vị t2a_lib)
train_rl.py        trainer 1 GPU: phases rl/opd/vopd/mix, backend hf hoặc vllm (LoRA nạp nóng), hard-example mining
search/hill_climb.py  tìm kiếm chương trình có phản hồi render (teacher qua endpoint OpenAI-compatible) → best.jsonl + edits.jsonl
sft/bg_aug.py      đổi nền ảnh ref (v2 bị lệch nền đen): legacy_rgb / composite / augment_views / fixed_variant
sft/build_eval.py  (CPU) dựng bộ eval: bgrobust = 60 object category giữ lại × 5 nền; probe = ảnh 3DCodeData có alpha?
sft/eval_bg.py     gen (GPU, HF batched SDPA / vLLM) → score (CPU, harness+Scorer) → summary.md theo từng nền
sft/sft_replay.py  SFT đa lượt cho Youtu-VL-4B trên dữ liệu replay (t2a_lib, nền ref ngẫu nhiên R-03)
sft/run_sft_replay_colab.sh  script Colab GPU (pin transformers<=4.57.1, hỗ trợ SMOKE_ONLY=1 / DRY_RUN=1)
sft/kaggle_job.py  đẩy giai đoạn CPU lên Kaggle CPU kernel (push/wait/fetch --stage build|score|pilot|harness)
tests/             smoke_pool (sandbox), test_reward_invariance, test_losses (pytest), demo_creature,
                   test_bg_aug / test_reward_res / test_reward_surface / test_eval_bg / test_agent / test_replay / test_youtu_vl / test_maps /
                   test_plain_bpy (chạy local),
                   smoke_agent (cần Blender), smoke_youtu_vl_gpu (cần GPU)
setup_blender.sh   cài Blender 5.0.1 + scipy/trimesh/shapely/scikit-image cho Linux
```

## Cài đặt — CHỈ trên runtime (A100 / Colab / Kaggle), không tải gì về máy local
```bash
BL=$(bash posttrain/setup_blender.sh /opt | tail -1)
pip install "transformers>=4.56.0,<=4.57.1" "peft>=0.14.0,<0.18.0" accelerate bitsandbytes scipy pillow
python -m pytest -q posttrain/tests/test_losses.py posttrain/tests/test_youtu_vl.py
python posttrain/tests/smoke_pool.py --blender $BL           # sandbox 14/14
python posttrain/tests/test_reward_invariance.py --blender $BL
```

## Quy trình đề xuất (ưu tiên Youtu-VL-4B-Instruct + vòng nhìn rồi sửa)
1. **Smoke test model trên GPU** (`SMOKE_ONLY=1 bash posttrain/sft/run_sft_replay_colab.sh`): kiểm tra nạp `tencent/Youtu-VL-4B-Instruct`, vá `bs>=1`/GC/chunked-CE và giảm loss trên 8 bước.
2. **SFT đa lượt "mỗi lượt một bộ phận"**: sinh dữ liệu từ `data/replay.py` (hoặc `kaggle_job.py push --stage pilot --pilot-n 50 --wait`), train bằng `sft/sft_replay.py` (ghép nền ngẫu nhiên R-03 lúc train):
   ```bash
   python posttrain/sft/sft_replay.py --data runs/pilot --model tencent/Youtu-VL-4B-Instruct --out runs/sft_youtu_replay
   ```
3. **Đánh giá agent & tìm kiếm**: chạy `agent/run.py --policy hf --model tencent/Youtu-VL-4B-Instruct --adapter runs/sft_youtu_replay` với `--blender $BL`.
4. **RL / Post-training (`train_rl.py`)**: dùng `--backend hf` (Youtu-VL chưa hỗ trợ native trên vLLM):
   ```bash
   python posttrain/train_rl.py --model tencent/Youtu-VL-4B-Instruct --sft-adapter runs/sft_youtu_replay \
     --system-prompt posttrain/sft/prompts/image_to_3d_system_prompt.txt --tasks data/targets/*/tasks.jsonl --eval-tasks data/eval/tasks.jsonl \
     --blender $BL --out runs/r1 --backend hf --with-lib --phases rl:300 --loss cispo --adv drgrpo --group 8 --prompts 4 --max-new-tokens 2048
   ```

## Vòng nhìn rồi sửa từng bộ phận (agent/)
Mỗi lượt model nhận: ảnh tham chiếu, 4 render của chương trình hiện tại cùng camera, overlay (đỏ = thiếu, xanh = thừa,
nhãn = tên bộ phận), điểm và lịch sử, bảng bộ phận (phần trăm thò ra ngoài bóng đổ + hướng theo trục ±X/±Y/±Z, bbox theo
đơn vị của chương trình), các vùng thiếu và bộ phận gần nhất, bảng màu (giai đoạn color), lỗi kèm tên bộ phận.
Model chỉ trả về các khối cần sửa nên mỗi lượt ngắn (tránh cắt cụt).

**Phân công (quyết định 2026-11-30): việc gì làm được bằng thuật toán xác định thì harness làm, LLM chỉ lo cấu trúc**
(bộ phận nào, loại hình, bố cục, đối xứng, loại vật liệu, còn thiếu gì). Sau mỗi lượt của LLM, harness tự:
1. sửa máy móc: dòng văn xuôi / dấu ``` trong code, đuôi bị cắt cụt, thiếu `from t2a_lib import *` (chỉ khi có gọi hàm
   thư viện) hoặc thiếu `import bpy/math/bmesh/random/mathutils`;
   t2a_lib tự hiểu tên tham số đồng nghĩa (`position=` → `at=`, `segments` ↔ `sides`) và tên màu gần đúng (có cảnh báo);
2. giảm tam giác khi vượt 20K (giảm sides/segments ở bộ phận nặng; với bpy: vertices/segments/ring_count của
   primitive, kể cả thêm kwarg khi đang dùng mặc định, `.levels`/`.segments`/`resolution_u` của modifier/curve);
3. khớp hằng số liên tục (kích thước, vị trí, góc) của bộ phận vừa sửa và các bộ phận lệch nhiều nhất: tìm kiếm mẫu
   theo toạ độ, không ngẫu nhiên, trên điểm rẻ (IoU bóng đổ + F-score 3D, 128 px, 1 sample); số đếm, độ mịn, màu, 0 được
   giữ nguyên; giá trị tốt nhất ghi thẳng vào code; góc trong `rotation_euler`/`rotate(...)` theo radian thì bước dò
   đổi sang radian, góc trong `math.radians(...)` dò theo độ;
4. khớp màu theo từng cặp (bộ phận, màu): màu tham chiếu ở cùng pixel ÷ hệ số chiếu sáng ước lượng (ảnh ID vật liệu);
   màu t2a (tên/hex) ghi lại thành `"#hex"`, màu bpy (tuple tuyến tính ở `Base Color`, `diffuse_color`, `(r,g,b,1)`)
   ghi lại thành tuple tuyến tính giữ alpha; màu cũ lấy từ bảng vật liệu của harness, vật liệu phát sáng không đụng;
5. chỉ nhận kết quả khi điểm đầy đủ (có DINO) không giảm; nhận/hoàn tác/chuyển giai đoạn đều theo luật.
`--no-auto` tắt bước 2–4 (để đo riêng năng lực của model).
```bash
python posttrain/agent/run.py --tasks <tasks.jsonl> --blender $BL --out runs/a1 --policy hf --model tencent/Youtu-VL-4B-Instruct --adapter runs/sft_youtu_replay --turns 8 [--fit-evals 24 --fit-parts 3]
# một lượt rồi sửa: --init-from gen.jsonl (đầu ra một lượt của student); kiểm tra đường ống: --policy oracle --oracle gt.jsonl
```
Đầu ra `trajectories.jsonl` (mỗi lượt: quan sát, đầu ra, điểm trước/sau, code) dùng cho SFT đa lượt / EFT / KTO.

## Bản đồ pháp tuyến / độ sâu (env/maps.py) — học từ image-to-sculpt
Bóng đổ không thấy được mặt nghiêng sai, khối hộp thay khối tròn, hay bộ phận lún/nhô NẰM TRONG bóng đổ (mũi, mắt,
tay cầm trên thân). Nguyên tắc lấy từ [image-to-sculpt](https://github.com/gokayfem/image-to-sculpt): chấm bằng
nhiều bản đồ ở từng góc, không để một con số đại diện chất lượng; mỗi checkpoint có một sheet để người xem.
* Harness (job `maps: true`, mặc định bật trong `Rewarder` và `env/targets.py`): mỗi góc thêm `normal_AAA.png`
  (pháp tuyến theo camera, RGBA 8-bit, Raw) và `depth_AAA.png` (xám 16-bit, đơn vị = cạnh lớn nhất của hộp bao).
  1 sample emission → rẻ hơn nhiều so với render màu.
* Reward: thành phần `nrm` (w 0.15) = Σ_giao max(0, 1 − góc/45°) / |hợp|; chỉ có mặt khi CẢ target và ứng viên có
  maps → **target dựng trước thay đổi này không có maps: dựng lại** (`env/targets.py`) để bật. Số đo phụ (không vào
  tổng) trong điểm: `map_normal_med`, `map_normal_p15`, `map_outline` (px), `map_rough_ratio`, `map_depth_err`.
  Bước khớp số tự động cũng dùng `nrm` (nhạy với góc xoay/độ sâu chứ không chỉ bóng đổ).
* Phản hồi cho model (agent/feedback.py): dòng "Surface (normal & depth maps)", tỉ lệ tổng thể X:Y:Z so với tham chiếu,
  đối xứng gương (tham chiếu đối xứng, bộ phận nào của bạn phá vỡ), và theo bộ phận: "sits ~0.12 too far toward +X
  (depth)", "surface sticks out of / is sunk into the reference", "surface direction off by 40°".
  `sheet.png` trong thư mục ứng viên: mỗi góc một hàng tham chiếu | của bạn | lỗi pháp tuyến | lệch độ sâu.
  `--obs-maps` (run.py) đưa thêm `nerr.png` (lưới lỗi pháp tuyến có nhãn bộ phận) vào ảnh quan sát; `--no-maps` tắt hẳn.
* Giới hạn đã biết: 4 góc cùng cao độ 25° → độ sâu không tách được dời dọc Z với phồng/lún (dời dọc lấy từ bóng đổ);
  bộ phận chỉ thấy từ 2 góc chỉ cho độ dời theo hướng vuông góc phân giác. Không ước lượng góc xoay theo pixel
  (Kabsch trên hộp xoay 25° ghép sai mặt, ra 2.5°) — chỉ báo lỗi pháp tuyến; góc xoay để bước khớp số dò.
* Test: `tests/test_maps.py` (cảnh cầu/hộp ray-cast bằng numpy, đáp án biết trước, chạy local);
  `tests/smoke_agent.py` mục 2b kiểm tra render_maps trong Blender thật (cầu: trục/dấu/độ sâu; lập phương: mặt thấy được).

## Lưới an toàn chống thiên vị t2a_lib (quyết định 2026-12-02)
Giữ t2a_lib, nhưng không để model chỉ còn biết từ vựng của thư viện và quên bpy tổng quát:
* Harness giúp hai kiểu code ngang nhau (các bước 1–4 ở trên); system prompt nói rõ dùng t2a_lib, bpy thuần hay trộn
  đều được → RL không có lợi thế ngầm khi gọi thư viện.
* `algo/code_style.py`: `style_stats(code)` → lib / plain / mixed / none; `summarize_styles` → `lib_rate`, `plain_rate`.
* `train_rl.py evaluate()` tách theo nhóm `with_lib`: `eval_reward_plain` (3DCodeData holdout, không có tài liệu
  thư viện) vs `eval_reward_lib`, kèm `eval_exec_*` và `eval_{plain|lib}_lib_rate/plain_rate`. Dấu hiệu bị khoá vào
  thư viện: `eval_reward_plain` tụt so với checkpoint SFT trong khi `eval_plain_lib_rate` tăng.
* `sft/eval_bg.py`: mỗi dòng có `style`, summary thêm bảng "Kiểu code".
* `sft/sft_replay.py --mix-parquet <packed.parquet> [--mix-frac 0.25]`: trộn dòng 3DCodeData một lượt (parquet đóng gói
  từ `colab/phase0/prep_sft_v2.py`, mode=image) với system prompt gốc (`sft/prompts/image_to_3d_system_prompt.txt`),
  ảnh giữ nguyên; eval_gen báo `plain_prompt_lib_rate` / `plain_prompt_plain_rate` (prompt bpy thuần mà model trả
  t2a_lib là dấu hiệu thiên vị).
* Test: `tests/test_plain_bpy.py`, `tests/test_replay.py::test_load_mix_rows`.

## Dữ liệu "mỗi lượt một bộ phận" (data/)
`data/gen_assets.py` sinh chương trình t2a_lib đã chia `# @part` cho 5 loại vật (car, house, tree, chest, sword), có
biến thể cấu trúc (kiểu xe/mái/tán/nắp/lưỡi, bộ phận tuỳ chọn), license CC0. `data/replay.py` phát lại từng chương trình
qua harness thật với `Session(mode="one_part")`: nhãn = bước chuyên gia (bộ phận kế tiếp đúng số/màu, sửa, xoá,
`# @done`), còn bản gửi harness lệch nhẹ ±3–15% và đôi khi lệch màu để quan sát giống lúc chạy thật; mỗi chương trình có
một lượt hỏng (bộ phận lệch nặng/đổi hình hoặc bộ phận thừa) để có mẫu `fix`/`delete`. Ngân sách lượt cố định (12) để
"Turn k/N" không lộ số bộ phận.
```bash
python -I -X utf8 posttrain/sft/kaggle_job.py push --stage pilot --pilot-n 50 --wait   # Kaggle CPU; dữ liệu đầy đủ trong pilot_data.tar
python posttrain/data/replay.py --blender $BL --out runs/pilot --n-per-cat 50          # chạy trực tiếp trên runtime
```
Đầu ra: `dataset.jsonl` (obs_text, images webp có alpha, target, kind first/add/fix/delete/done, split theo chương trình),
`system.txt`, `gallery_<loại>.png`, `sheet_<id>.png`, `summary.md` (số lượng, thời gian mỗi mẫu, ước lượng token).

## Ghi chú
* Camera/ánh sáng render là chuẩn khoá của `colab/phase0/blender_exec.py` (az 45/135/225/315, el 25, FOV 40) — giữ nguyên
  để reward khớp phân phối SFT.
* `--backend hf` chạy được mọi nơi nhưng chậm; `vllm` lưu base đã merge SFT một lần (~18 GB) rồi nạp LoRA RL mỗi bước.
  Kiểm tra `mm_processor_kwargs` của vLLM khớp `configure_vision_processor` (--vllm-mm-kwargs) để prompt token trùng nhau.
* Theo dõi: `metrics.jsonl` (reward, exec, trunc, iou/sem/edge/cd, clip_frac, vopd_c, thời gian), `samples.jsonl`
  (code tốt nhất mỗi nhóm + lỗi). Reward hacking: xem ảnh render của mẫu điểm cao định kỳ (RLRF cảnh báo).
* Smoke test đầy đủ với model tí hon: xem `tests/README_smoke.txt` (chạy trên runtime sau `setup_blender.sh`).
