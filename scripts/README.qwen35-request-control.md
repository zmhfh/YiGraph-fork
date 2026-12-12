# 本地适配器请求控制

三个本地适配器通过配置中的 `request_control: true` 启用请求管理。
外部模型的配置及调用策略独立于这个选项。

启用后，本地请求关闭 SDK 自动重试，附带唯一请求 ID。重复提交同一个 ID
只执行一次；同一个 ID 对应不同输入会报错。

执行器取消本地调用时，会通知服务端停止生成。排队请求直接取消，正在生成的
请求在下一次生成停止检查时退出；模型锁在计算和清理结束后释放。
GPU 正在执行的一次计算不能在中途立即打断。

时间限制分为三层：

| 配置 | 范围 | 默认值 |
| --- | --- | --- |
| 服务启动参数 `--generation-timeout` | 单次模型生成的保护时限 | 3600 秒 |
| 本地适配器 `request_control.timeout_seconds` | 单次 HTTP 请求的等待保护 | 3720 秒 |
| `execution.react.timeout_seconds` | 单道题完整 ReAct 流程 | 保留原配置 |

准确率评测可以将第三项设置为 `null` 或 `0`，仍保留步数和 token 预算。
服务器上的独立评测脚本也须关闭其外层整题计时。单次请求保护失败须记为
运行异常，保存已有产物，随后补测。

需要调整本地 HTTP 等待时间时，可将布尔选项展开为：

```yaml
request_control:
  timeout_seconds: 3720
  cancel_timeout_seconds: 60
```

服务端按请求 ID 保存完整输入、状态、生成进度、输出或异常时的部分输出。
日志包含输入/输出 token 数、排队时间、首 token 时间、生成时间、所用适配器
和停止原因。默认目录为 `~/.local/state/yigraph/adapter-requests`，可通过
`--request-log-dir` 或 `YIGRAPH_QWEN35_REQUEST_LOG_DIR` 指定。

这些是传输和执行控制；Decision、Observer 的提示词、工具目录与输出结构
保持原样。
