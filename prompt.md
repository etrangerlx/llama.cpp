# 背景
llama.cpp(/workspace/project/llama.cpp) 
模型可以下载在/workspace/models
可以使用conda 来创建子环境
# 任务（2026-12-25）
1. 搜索网络咨询、综合当前设备硬件资源，能否部署qwen4-35B-A3B?
2. 帮我更新部署脚本

---

# 分析结果（2026-12-25）

## 1. 能否部署 Qwen4-35B-A3B：可以，采用 GPU + CPU 专家卸载 + SSD 懒加载的混合方案

### 模型信息（网络调研）

- Qwen4-35B-A3B 于 2026-12-04 以 Apache-2.0 开源，35B MoE 主干（每 token 激活约 3B，256 路由专家 + 1 共享专家，共 40 层）+ 20B 逐层 n-gram 表（PLE / Engram，1000 万 bigram/trigram 条目）+ 1 层 2B MTP，合计约 56.8B 参数；原生 1M 上下文、文本/图像/视频输入。
- llama.cpp 需 >= `b12969`（PR #33626，架构 `qwen4exp`）；当前仓库 `b13710` 已包含完整支持（`src/models/qwen4exp.cpp`、`--spec-type draft-mtp`），无需升级源码。
- 官方 GGUF（ggml-org/Qwen4-35B-A3B-GGUF）：`Q4_K_M` 32.9 GB、`Q2_K` 27.9 GB、`Q8_0` 49.0 GB，各 3 个分片；另有 `mmproj-Qwen4-35B-A3B-Q8_0.gguf`（0.61 GB 视觉编码器）与 MTP sidecar `mtp-Qwen4-35B-A3B-Q4_0.gguf`（1.09 GB）。20B PLE n-gram 表默认由 `--lazy-mode on` 留在 SSD 按需读取，不计入常驻内存。
- 社区 Unsloth 动态量化可选：`UD-IQ4_XS` 32 GB（常驻约 22.3 GB）、`UD-IQ3_XXS` 28.7 GB（常驻约 19 GB）、`UD-IQ2_XXS` 23.4 GB（常驻约 13.7 GB）。
- 来源：https://huggingface.co/Qwen/Qwen4-35B-A3B 、https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF 、https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF 、https://www.modelscope.cn/models/ggml-org/Qwen4-35B-A3B-GGUF

### 本机硬件与适配结论

| 资源 | 实测 | 对部署的影响 |
| --- | --- | --- |
| GPU | RTX 3060 Laptop 12 GB（SM 8.6，驱动 580，CUDA 12.8） | 放不下 4-bit 全量（32.9 GB），只放非专家层 + KV cache |
| RAM | 62 GiB（可用约 53 GiB） | 承接 `--cpu-moe` 的专家权重（约 18-22 GB） |
| CPU | i9-13900HK，14 核 / 20 线程，AVX2 + AVX-VNNI（无 AVX-512） | 专家计算走 CPU，实测约 28.7 tok/s（开启 MTP 后，含 126/257 草稿接受） |
| 磁盘 | `/workspace` 剩余 87 GB | 可容纳 Q4_K_M 全部分片 + mmproj + MTP sidecar（约 34.6 GB） |
| 软件 | g++ 11.5、cmake 3.28、ninja 1.11、CUDA 12.8、conda | 已成功编译 CUDA 版 `llama-server` |

- 无法全量进显存，但 `--cpu-moe` + `-lm mmap -lzm on -ot per_layer_token_embd=CPU` 把专家放内存、PLE 表留 SSD，12 GB 显存可稳定承载。
- 上下文建议 32K-64K（默认 32K / 单槽位），不实用跑满 1M。注意 `-c` 是**每个并行槽位**的上下文长度，默认 `-np 4` 时 KV 缓存按 4 倍占用；长提示词需调大 `CTX_SIZE` 并减小 `NP`，否则会报 `request (N tokens) exceeds the available context size`。实测 `-c 65536 -np 1` 可在本机 12 GB 显存下正常加载（显存约 6.6 GB / 12.3 GB）。
- **本机上下文上限实测**（`-np 1`、独占 GPU、MTP + mmproj、f16 KV，均为加载并跑通长 prompt 请求）：`262144`（256K）起 OOM；`253952`（248K）可稳定运行、约 11.8 GB 显存；推荐留余量用 `245760`（240K，约 11.6 GB）。注意早期 96K/128K OOM 是因 64K 主服务同时占用显存，并非上限。
- 用 `-ctk q8_0 -ctv q8_0`（KV cache 量化，脚本变量 `KV_CACHE_TYPE=q8_0`）可显著降低 KV 占用：`393216`（384K）+ MTP 可稳定运行（约 11.7 GB）；关闭 MTP（`USE_MTP=0`）后 `524288`（512K）可稳定运行（约 11.9 GB、生成约 21 tok/s）。`409600`（400K）+ MTP 加载成功但长 prompt 预填充时 CUDA OOM。显存接近满载时建议保留 0.5 GB 以上余量。
- 长对话累积历史超过 `n_ctx` 时（如 `n_tokens = 65535, truncated = 1` 后继发 `request (65611 tokens) exceeds ...`），属于上下文耗尽而非性能故障：加载 `-mm` 多模态时 `ctx_shift` 会被自动禁用，无法自动滚动窗口。处理方式：客户端开新对话/裁剪历史，或调用 `POST /slots/0?action=erase`（`action` 是查询参数，不是 JSON body）清空槽位 KV 缓存，需 `--slot-save-path`，脚本已默认启用；实测返回 `{"id_slot":0,"n_erased":65535}` 且 `n_prompt_tokens` 归零。实测重要性能：生成约 30-38 tok/s（MTP 接受率 83%-92%），长提示词预填充约 225-282 tok/s；LCP 前缀缓存命中时 `f_keep` 接近 1，可大幅省去重复预填充。
- 提速可选 `-ncmoe N`（把前 N 层专家放回 GPU，用显存换速度）。
- 网络：直连 huggingface.co 超时，需代理 `http://127.0.0.1:7897`；hf-mirror.com 与 ModelScope 可用，实测约 1 MB/s，34.6 GB 约 9 小时，断点续传。

## 2. 部署脚本：`deploy-qwen4.sh`

路径：`/workspace/project/llama.cpp/deploy-qwen4.sh`（未提交到 git）。子命令 `build | download | start | check | all`。

关键默认项：
- `QUANT=Q4_K_M`，`SOURCE=hf`，`PROXY=http://127.0.0.1:7897`（设 `PROXY=none` 关闭；仅下载阶段导出代理变量并排除 localhost）；`MODEL_DIR=/workspace/models/Qwen4-35B-A3B-GGUF`。
- `build`：cmake + Ninja，`-DGGML_CUDA=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_USE_PREBUILT_UI=OFF`，产出 `build/bin/llama-server`。
- `download`：curl 断点续传（`.part`）+ 官方文件大小校验，下载 3 个分片、mmproj、MTP sidecar。
- `start`：`-m <shard1> -c 32768 -np 1 -ngl 99 -lm mmap -lzm on -ot per_layer_token_embd=CPU --cpu-moe --spec-type draft-mtp --spec-draft-n-max 2 -md <mtp> -mm <mmproj> --slot-save-path <dir> --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 -a Qwen4-35B-A3B`，可选 `API_KEY`（`--api-key`）、`HOST`、`PORT`、`CPU_MOE_LAYERS`。
- 环境变量：`QUANT`（Q2_K/Q4_K_M/Q8_0）、`SOURCE`（hf/hf-mirror/modelscope）、`PROXY`、`MODEL_ALIAS`、`API_KEY`、`CTX_SIZE`（每槽位上下文，默认 32768）、`KV_CACHE_TYPE`（如 `q8_0`，启用 `-ctk/-ctv`）、`NP`（并行槽位数，默认 1）、`CPU_MOE_LAYERS`（all/N/none）、`USE_MTP`、`USE_VISION`、`SLOT_SAVE_DIR`（默认 `$MODEL_DIR/.slots`，启用槽位 KV 清空 API）、`HOST`、`PORT`、`JOBS`。

已验证：CUDA 编译成功（5m42s，version `b13710`，识别 CUDA0）；代理下载完成全部文件；服务实测响应约 28.7 tok/s（MTP 草稿接受 126/257）。

常用命令：

```bash
cd /workspace/project/llama.cpp
./deploy-qwen4.sh download        # 代理断点续传下载
./deploy-qwen4.sh start           # 启动服务 http://127.0.0.1:8080
HOST=0.0.0.0 API_KEY=sk-your-key ./deploy-qwen4.sh start  # 局域网 + 密钥
CTX_SIZE=65536 ./deploy-qwen4.sh start   # 长文档/长对话（64K 单槽位）
CTX_SIZE=245760 ./deploy-qwen4.sh start  # 最大稳定 4-bit KV（240K，约 11.6 GB 显存）
CTX_SIZE=393216 KV_CACHE_TYPE=q8_0 ./deploy-qwen4.sh start  # 384K（q8 KV + MTP）
CTX_SIZE=524288 KV_CACHE_TYPE=q8_0 USE_MTP=0 ./deploy-qwen4.sh start  # 512K（q8 KV，无 MTP）
curl -X POST "http://127.0.0.1:8080/slots/0?action=erase"   # 清空对话缓存（action 为查询参数，非 JSON body）
```

## 3. OpenAI 格式配置

三要素：

- Base URL：`http://127.0.0.1:8080/v1`
- API Key：任意非空字符串，如 `sk-no-key-required`（未设 `API_KEY` 时服务端不校验；设了则须一致）
- Model：`Qwen4-35B-A3B`（服务端默认不校验 model 字段；加 `-a Qwen4-35B-A3B` 后 `/v1/models` 也返回该 ID）

Python SDK 示例：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="sk-no-key-required")
resp = client.chat.completions.create(
    model="Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "介绍一下 Gated DeltaNet"}],
    max_tokens=1024,
    stream=True,
)
for chunk in resp:
    delta = chunk.choices[0].delta
    if getattr(delta, "reasoning_content", None):
        print(delta.reasoning_content, end="")   # 思考过程
    if delta.content:
        print(delta.content, end="")             # 最终回答
```

curl 关闭思考模式（实测直接返回最终答案）：

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "1+1等于几"}],
    "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "off"}
  }'
```

注意事项：
- 默认思考模式（`reasoning_effort=high`），`reasoning_content` 为思考过程、`content` 为最终回答；`max_tokens` 需留足（1024+），否则全被思考消耗导致 `content` 为空。
- 思考档位 `low` / `high` / `xhigh` / `off`；`reasoning_effort=off` 必须与 `enable_thinking=false` 同时传，否则 Jinja 模板报冲突。
- 图形客户端（Cherry Studio / LobeChat / Dify / Cursor 等）选「OpenAI 兼容」，填上述 Base URL、API Key 与模型名；支持文本、图片、视频输入。