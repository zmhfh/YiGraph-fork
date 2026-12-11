# Observer

`validator.py` 复用总目录的 `role_validator.py`，并增加一个受审计的提示词
重投影入口。它只允许固定 Observer 提示词被当前 `templates.json` 中的版本替换；
任务目标、工具结果、artifact、目标和来源哈希仍按原始轨迹严格核验。

统一输出标签为 `semantic_success_rate`。
