# 能力与使用方式

InfiniCoder 提供两条执行路径。Runtime 适合日常编程、受限源码修改和可恢复会话；Native 适合需要 shell 操作的 Linux 项目，通过调用方授权的沙箱执行。二者使用同一个任务入口选择配置，不会自动互换权限或会话。

| 任务需要 | 使用方式 | 能力与边界 |
| --- | --- | --- |
| 常规实现与 debug | `profile="general"`，或默认 `auto` | 分析文件、检索源码、修改、检查反馈和独立验收 |
| 多文件项目 | 明确允许修改的范围与检查命令 | 版本化符号、静态调用、结构和 use-def；按模块及符号展开上下文。复杂动态调用可能未知 |
| 算子开发 | `profile="operator"` 或领域路由 | shape、dtype、stride、精度与测量指导；受限模式可生成候选。GPU 正确性和性能需项目实际运行环境 |
| 训练与推理框架 | `profile="framework"` 或领域路由 | 数值、状态、所有权、并发、资源生命周期及阶段检查指导；不自动提供分布式集群 |
| 小上下文模型 | 提供匹配的本地 tokenizer，设置上下文预算 | 分层选择源码；可显式选择任务历史管理。选择或压缩上下文不保证任务成功率提升 |
| 澄清、需求更新、暂停恢复 | Runtime CLI / Python API | 结构化事件、差异、累计预算及恢复配置校验。Native 是单次执行 |

`auto` 根据任务语义和有限的仓库信息选择领域流程，不会启动多智能体或切换模型。基础路径在多文件范围等条件满足时要求计划；调用方也可直接提供里程碑。领域卡、规划和记忆均需与当前代码及真实检查结合。

`infinicoder inspect` 与 Python `inspect_task` 返回选择原因。`solve` 将实际激活情况写入任务状态目录的 `capabilities.json`。选择模块、观察到模块执行、内容实际送达模型和任务验收通过是不同状态。

高级的跨任务经验、性能搜索、候选分支和协作需要额外的显式合同与配置，默认不全部开启。`automatic_workers` 是实现模式选择，不表示自动运行多智能体。静态分析不能替代运行，模型自报成功不能替代最终验收。

## InfiniLM 接入

InfiniLM 在独立环境中启动，InfiniCoder 连接其 `/v1/chat/completions` 接口：

```sh
export INFINICODER_API_BASE=http://127.0.0.1:8000/v1
export INFINICODER_MODEL=your-served-model-id
# 若服务需要认证，另设 INFINICODER_API_KEY
infinicoder --workspace examples/workspace --spec examples/task.json \
  --state-dir ../infinicoder-session --allow-commands
```

模型名称须使用服务实际加载的 ID。InfiniCoder 不安装推理引擎或下载权重；某个模型能否由 InfiniLM 加载，取决于服务版本和后端支持。

Native 使用文本动作协议，无需启用服务端工具调用解析器。它不发送 `tools` 或 `strict` JSON schema；工具调用响应和未完整结束的动作不会被执行。该版本的客户端适配经过协议与执行测试，未据此宣称完成了目标模型在真实 InfiniLM 推理后端上的能力评测。

Native 需要 Linux、可用的 bubblewrap、任务 Python 环境与匹配的 tokenizer。无法建立隔离时不会退回宿主 shell。完整参数与示例见 [API](api.md)。

### 限制单文件修复的交付范围

在 Linux Native 中，普通文本循环按模型的输入预算压缩过长的动作历史，保留系统指令、
任务和近期反馈。输入未超限时默认保留完整目录列表和操作反馈，重复操作不会触发提前停止。
超限后的恢复与普通步骤共用调用和时间预算。原始轨迹仍保存全部输出。
自定义上下文适配器继续自行管理预算。

如果只允许交付一个已有文件，可使用 `--delivery-path src/api.py` 或
`SolvePolicy(backend="native", delivery_path="src/api.py")`。智能体在临时副本中
编写实现和诊断脚本。独立终验使用仅替换目标文件的干净副本，通过后才更新原文件。
请使用独占工作区，确保有空间存放副本。目标必须是无链接、最多 1 MB 的 UTF-8
源文件。未指定 `--implementation-path` 时，公开检查会观察该交付文件。
此选项控制交付，不限制副本内的探索写入，不能与目录权限限制合用。
默认保留普通工作区的编辑行为，程序不会从任务文本猜测哪些文件可以丢弃。

单文件交付搭配同一文件的公开检查脚本和隔离报告模式时，运行时可比较恢复前后的实现。
若两份代码不同且编码时间仍有剩余，先在原始项目上以只读方式检查新实现。
只有新实现明确失败、恢复前的实现通过同一脚本、结构化结果中测试数和跳过数一致时，
才改选恢复前的实现。检查脚本须返回包含 `status`、`passed`、`failed` 的 JSON，
通过时退出码为 0，失败时为 1。未提供检查或无法判断时沿用当前实现。
`native_result.delivery.comparison` 记录选择及源码摘要。无论选中哪份实现，
都须通过独立终验才能发布。普通多文件任务没有此回选能力。

### 用公开案例验证同文件中的相似写法

在独占工作区修复一个已定位的 Python 文件时，可给 `infinicoder solve --backend native`
增加 `--verify-analogies --implementation-path impl.py --public-check-script public.py`，
另用 `--check-script final.py` 指定独立终验。Python 入口使用
`SolvePolicy(backend="native", verify_analogies=True)`。该选项默认关闭，不能与
`--baseline` 或目录权限范围合用。

实现文件使用规范化的工作区相对路径，例如 `impl.py`。两个独立脚本均由调用方提供，
每个不超过 1 MiB，放在工作区、运行状态目录和挂载的运行环境之外。
独立终验需要报告非零结构化测试数。公开脚本的标准输出应为单个 JSON 对象，
诊断信息写入标准错误。失败返回 1，全部通过返回 0。
每个案例提供稳定的标识、输入、预期值和实测值。下面的示例包含一个通过的对照和一个失败案例。

```json
{
  "status": "failed", "passed": 1, "failed": 1,
  "passed_cases": [{"case_id": "flat", "input": [1], "expected": 1, "actual": 1}],
  "witnesses": [{"case": "nested", "input": [[2]], "expected": 2, "actual": 0}]
}
```

案例转为通过时，将其移入 `passed_cases` 并把 `case` 改成同值的 `case_id`。
比较使用精确 JSON 值。近似数值检查应由脚本先转换成布尔判定。

Native 先保存指定文件的初始内容，照常执行编码。编码结束后，若初始文件中存在
可类比的切片拷贝或相同百分号格式串中同位置的属性访问，再检查模型当前的实现。
公开检查已通过或结果不确定时保留模型实现。仅处理不超过 128,000 字节的文件，
候选超过四个时放弃搜索。搜索最多使用剩余开发时间的四分之一，上限为 45 秒。

普通公开检查全部结束后，Native 在只读覆盖层中隔离 Python 字节码缓存，复验当前文件、
初始文件和候选。仅在当前实现明确失败、初始版本有正反案例、所有检查的案例集合与预期
不变、当前阶段只有一个候选全通过时写回。写回内容与受测字节一致。

候选从初始文件推导，应用到模型当前版本。行数变化或目标行存在无法合并的冲突时，
放弃对应候选。如果模型引入了新的公开失败，直接修复仍未通过或模型已做了目标修改，
可在剩余候选额度内尝试撤销一处条件或属性改动。模型批量改名时，若目标已改对，
可以一起撤销其他位置对相同接收表达式的同一字段改名。所有撤销行记录在
`reverted_lines`。同名表达式可能具有不同语义，公开脚本应覆盖需要保留的行为。
被替换的模型版本私有备份在运行目录的 `pre-repair-source.bin`。其他文件不变。
独立终验仍是唯一成功依据，终验失败时保留工作区供审查。
详见 `native-run.json` 的 `native_result.analogy_repair` 和最终验收记录。
