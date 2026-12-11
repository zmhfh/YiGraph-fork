# Decision

`validator.py` 计算 Decision 的固定状态语义成功率。它检查：

- `completion_review` 是否与当前可见的独立目标证据一致。
- `next_action` 是否与记录中随后真实成功的执行路线兼容。
- 参数、消费 artifact、字段和 `use_as` 是否符合已执行动作。

它不会重新调用大模型、图数据库或算法执行器，评价结果中的标签统一为
`semantic_success_rate`。
