# 本地 Binder 与四 adapter 配置（实验分支）

本分支在上游 Decision、Observer、Writer 的单底座 PEFT 服务中增加可选的 Binder。
Binder 权重保持原样，SHA256 为 `afaba2f19240889c05195bbbb9ad90cb92f0a6a18f8b435b26fd70dc65b923b7`。
四个角色共享底座 fingerprint `68836f46a9b93cac47f9b11513b871a61f631150d9aa85e070b738ef7a6cbee7`。

## 启动

沿用上级目录的服务环境安装说明。在 `config/qwen35-adapters.env` 中填写底座和 Python 路径，增加：

```bash
YIGRAPH_QWEN35_ENABLE_BINDER=1
```

然后在项目根目录运行：

```bash
bash scripts/run_qwen35_adapters.sh
curl --fail http://127.0.0.1:18080/health
```

健康检查应列出 `decision`、`binder`、`observer`、`writer`。直接启动服务也可使用
`--binder-adapter /path/to/binder`。项目引擎使用
`config/engine_config.multilora-qwen35-four-adapters.yaml` 配置。
主模型请求通过 `model: binder` 选择该 LoRA；原生 Binder 提示词直接进入模型。
调用方应沿用项目的 `generate_algorithm_postprocessing`、参数映射及图转换接口。

## 当前验收状态

这份权重先前按多任务 JSON 契约训练，详情保存在 `legacy_training_contract.json`。
其中旧 projection 实现路径仅是训练溯源，不代表本分支安装了该转换层。
原始 KarateClub 五题联合评测：系统标记完成 3/5，报告满足问题要求 1/5，
同时满足流程完成和答案正确 0/5。PageRank 和度中心性原始计算正确；
主要问题包括 TopK 丢失、不存在的结果字段、错误报告及核验漏检。
这些是四模块联合成绩，不能作为 Binder 的单项正确率。

原始题目、提示词模板和权重在该轮评测中保持不变。范围为 CSV、ReAct 和真实
NetworkX MCP，不包含网页或 Neo4j 检索。报告见 `evaluation/original-benchmark/assessment.json`。
训练环境的 torch 为 2.11.0+cu128，与上级部署文档列出的构建不同；其他版本见报告。

## 本轮真实接口补训数据

`native-interface-data.zip` 包含 720 条新的原生接口训练样本、512 条旧能力回放、
108 条验证样本和 108 条测试样本，以及原始输入、可执行参考代码和清单。
训练、验证、测试按图组划分，题目提示词无跨集重复。原始 KarateClub 五题未加入训练。
参考代码已逐条通过真实执行器或 Resolver 检查；这不等于模型推理已经通过。
社区列表来自同图的独立 NetworkX 计算；截断包装是明确标记的接口边界模拟数据。

训练消息使用项目原始 Reasoner 方法生成，并按底座聊天模板处理首尾空白。
这些样本包含很长的原生提示词，需在训练前完成 token 长度和显存检查，不能沿用
4096 截断长度直接训练。本轮新权重尚未产出，后续需单独完成原生接口和旧能力回归验收。

本分支提供可复现的接入、权重、数据和失败证据，供后续补训与联合验收使用。
