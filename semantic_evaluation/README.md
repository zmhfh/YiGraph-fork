# YiGraph 三角色语义评测套件

这个目录位于 `YiGraph` 仓库内，但与应用运行代码分开，统一保存 Decision、
Observer 和 Writer 三个模块的固定状态语义评测入口。三个角色都输出同名指标
`semantic_success_rate`。

目录结构：

```text
semantic_evaluation/
├── evaluate_semantic.py       # 统一命令行入口
├── config.example.json       # 其他环境的配置模板
├── config.json               # 本地运行配置，由 .gitignore 排除
├── role_validator.py         # Observer/Writer 共用验证器
├── templates.json            # 当前提示词重投影身份
├── PROVENANCE.json           # 原始文件路径和 SHA256
├── TEST_RESULTS.json         # 三个角色的统一入口烟测结果
├── decision/
│   ├── validator.py
│   └── README.md
├── observer/
│   ├── validator.py
│   └── README.md
└── writer/
    ├── validator.py
    └── README.md
```

首次运行前，从仓库根目录复制配置并填写本机路径：

```bash
cp semantic_evaluation/config.example.json semantic_evaluation/config.json
```

统一入口的用法：

```bash
python semantic_evaluation/evaluate_semantic.py \
  --role decision \
  --predictions /path/to/epoch-3.predictions.jsonl \
  --output /path/to/epoch-3.semantic.score.json
```

将 `--role` 改成 `observer` 或 `writer` 即可评测另外两个角色。默认读取同目录
的 `config.json`；也可以使用 `--config /path/to/config.json`。还可以直接覆盖
`--runtime-root`、`--master-root`、`--tools-root`、`--project-root` 等路径。

退出后会打印简表：

```json
{
  "role": "decision",
  "semantic_success_rate": 0.8623853211009175,
  "schema_valid_rate": 0.9926605504587156,
  "reference_match_rate": 0.8605504587155963,
  "denominator": 545
}
```

`evaluate_semantic.py` 不会覆盖已经存在的评分文件，以免误写历史结果。新的评测
请使用新的输出路径。

这里的语义评测是确定性的、基于已有真实执行记录的离线验证。它不重新运行模型、
Neo4j、Milvus、嵌入模型或图算法，因此速度快；最终任务成功率仍需通过完整
ReAct 端到端执行确认。

`TEST_RESULTS.json` 记录了统一入口在当前三个已选 checkpoint 上的复现结果：
Decision 86.24%、Observer 99.38%、Writer 96.97%，三者均与各自原有评分文件一致。

本目录不包含 adapter、基础模型或训练数据。验证器读取已有的固定状态预测和
真实执行记录，用于 checkpoint 选择和离线语义核验；端到端任务成功率仍需由
ReAct 完整执行测试单独衡量。
