# API 与支持范围

本版保留顶层公共导入及 CLI 名称，内部模块迁入功能包。旧 `infinicoder.engine` 对应 `infinicoder.runtime.engine`，旧 `infinicoder.model_client` 对应 `infinicoder.models.model_client`；新代码优先使用 `from infinicoder import ...`。完整目录和维护位置见[项目代码说明](codebase.md)。旧会话的源码/配置身份不会自动改写；需要完成旧会话时使用原冻结版本。

普通 Runtime `solve(..., resume=True)` 使用稳定的原始预算验证配置，初始化时间仍计入截止；改变模型或总预算仍被拒绝。底层 `Runtime.execute` 可选 `started_at` 为本次调用开始的 Unix 时间，用于把调用方初始化纳入预算，不改变配置身份。来自不兼容版本的会话不能直接恢复；请先保留旧状态备份。

模型端点须直接返回响应；HTTP 重定向按配置错误处理，不自动把认证头或源码发送到另一个地址。调用方确认真实地址后显式修改配置。


## 任务入口

新任务可使用 `inspect_task` / `solve`，CLI 对应 `infinicoder inspect` / `solve`。`SolvePolicy` 集中选择 backend、domain、context、planning；同一选择逻辑服务预览和实际执行。Native 的 `enhancements=False` 是同工具基线，不能与显式记忆/规划选项矛盾使用。`solve` 不清空 TaskSpec 字段、不扩大权限，不自动改用另一个后端。

`inspect` 只预览任务路由与主要模块，不调用模型或检查器，也不证明外部脚本/环境可用。外部 public/final 检查绑定在 solve 校验后加入最终 capabilities.json；不要把预览中的未绑定状态当成执行时关闭。

输入、环境前提与 `capabilities.json` 字段解释见[能力说明](capabilities.md)。普通 `RuntimeConfig/create_runtime` 与旧入口继续兼容。Native 可通过 `python_environment` 选择独立于控制程序的项目虚拟环境，对应 CLI `--python-env`；该目录在沙箱中只读，并须位于可编辑工作区之外。

Runtime 新增显式的隔离检查配方：同时传入 `public_check_script` 与 `check_script`。前者在修复过程中反馈，后者只在模型循环结束后独立运行一次；脚本位于工作区外并在首次请求前固定。模型不能执行任意 shell，检查使用 Linux + bubblewrap 和 `python_environment`。这条配方要求新会话，不能与 `TaskSpec.checks`、`allow_commands=True` 或 `resume=True` 混用；需要交互恢复时使用原有 TaskSpec 检查合同。两条合同不会互相覆盖。

该配方返回原 Runtime `status`（公共检查状态）、独立 `success` 和 `independent_acceptance`。任务成功要求最终检查及非授权源码身份检查同时通过；取消、暂停或待输入时不启动 final。公共检查受任务总截止约束；独立 final 最多 180 秒，实际耗时与源码身份另行记录。CLI 退出码依据独立 success。`tokenizer_path` 也适用于 Runtime，不能与自定义 estimator 同时指定。

## 常用配置

`RuntimeConfig` 集中常用会话配置，`create_runtime` 复用原有 Runtime，不创建第二套智能体循环。

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| profile | auto | auto/general/operator/framework/legacy；领域路由会记录依据 |
| max_steps / max_model_calls | 60 / 60 | 会话动作与模型调用上限；恢复不重置 |
| time_limit | 1800 秒 | 累计运行时间上限 |
| request_timeout | 180 秒 | 单次请求上限，受剩余会话预算约束 |
| context_limit | 16384 tokens | 调用方声明的服务容量，必须按实际服务修改 |
| allow_commands | False | 是否允许执行工作区代码与命令 |
| code_memory | True | 版本绑定、分层代码记忆 |
| development_workflows | True | 算子/框架指导流程 |
| automatic_workers | True | 原有条件式实现工作器选择 |
| domain_compiler | True | 满足前提时使用领域候选生成器；仍需独立验证 |
| fusion_expert | False | 受限 linear + bias + tanh GELU 融合候选，需 operator 路由与完整模块工作器 |

默认值、条件触发、手动实验及历史模块的完整区别见[当前能力与启用状态](capabilities.md)。`automatic_workers` 不会启动协作智能体；`code_memory` 不等于 Native 的 `task_working_memory`，也不会自动建立跨任务经验库。

输出 token 来自 `ModelConfig.max_output_tokens`，默认 2048。`create_runtime` 将它与 context_limit 一起传入 `ModelProfile`，不根据模型名称猜容量。`TokenEstimator` 可接入服务所用 tokenizer；未提供时使用启发式估算，不能视作准确上界。CLI 的 `--tokenizer-path` 仅加载本地文件且禁止 remote code。

新 `infinicoder` CLI 复用 RuntimeConfig 的 16384 默认上下文。CLI 采样温度默认 0，ModelConfig 默认 None（服务端默认）；要复现相同运行，请如首页示例显式设置温度与上下文。高级 `python -m infinicoder.runtime.engine` 与旧 `run` 保留原字符预算派生行为，不等同于新 CLI 的默认值。

`Runtime` 和旧 `run` 的高级参数保持兼容。`__all__` 只列常用 API；原顶层高级属性仍可显式导入，也可改用 `infinicoder.advanced`。`from infinicoder import *` 的集合已收缩，旧 wildcard 使用者应改为显式导入。高级接口在预览阶段可能调整，跨能力组合并不都经过效果验证。

## 任务合同

`TaskSpec.task` 为需求；`allowed_paths` 是精确文件或以 `/` 结尾的目录前缀，不能使用 glob。`checks` 是调用方冻结的独立验收，`required_artifacts` 是必须存在的交付文件。

模型提出 `finish` 只会请求运行时验收。诊断 `verify` 可提供反馈，但不能代替最终验收。模型生成的测试和自己打印的 PASSED 不是成功证明。

状态目录必须位于可编辑工作区外。状态中包含任务、工具输出、历史与源码差异，按项目源代码的敏感级别保存；不要提交状态目录。

## 会话操作

`runtime.execute(spec)` 新建；`runtime.execute(spec, resume=True)` 恢复。旧 `run(..., resume=True)` 必须明确提供已有 state_dir。

通过 `runtime.store.request_control('pause')` 或 `'cancel'` 请求协作式控制；CLI 用 `infinicoder-session pause/cancel`。控制在模型或动作边界生效，不保证立即中止正在执行的远程请求。

澄清答案以 `spec.amendments` 中的用户记录追加，CLI 支持 `--answer` 与 `--interactive`。需求或验收整体修改必须调用显式 revision 流程，保留备份及累计预算。事件通过 `event_handler` 和会话 JSONL 提供，CLI progress 复用相同事件。

恢复会校验会话版本、任务合同、检查器与策略身份。新 CLI/create_runtime 另保存模型设置、上下文和常用预算限制的配置摘要，恢复前比较，防止无意更换模型或抬高上限；只保存哈希，不写入密钥，并允许 API key 轮换。调用方仍需提供原配置，系统不会从摘要还原设置。任意高级参数组合并非全部已绑定，仍须保持原配置。

旧会话缺少该摘要时，新入口明确拒绝假装已经验证；需继续使用原版本或高级 Runtime/run，不能自动给旧会话补一个新摘要。不支持的会话 schema 使用 `infinicoder-session migrate` 显式迁移，先备份；schema 迁移不会补齐原本不存在的配置证据。代码索引可重建。不要手工改写状态哈希来绕过校验。

## 两种执行后端

| 项目 | Runtime 会话 | Native 高级单次执行 |
| --- | --- | --- |
| 入口 | infinicoder / create_runtime | infinicoder-native / advanced.run_native |
| 会话恢复、任务修订、里程碑 | 支持 | 不支持；合同含不支持字段时拒绝 |
| 平台 | 核心可在 Windows/Linux 运行 | CPU 隔离执行需要 Linux + bubblewrap |
| 默认 profile | auto | cpu（代码工作台，非 plain 基线） |
| 默认输出预算 | 2048 | 4096 |
| 结果 | 详细 state dict | CoreOutcome，分别记录验收和执行退出 |
| 验收 | 冻结检查器/外部 verifier | 调用方绑定的独立 final |

二者通过已有执行分派工作，能力与合同不互换。Native 的其他运行模式见 `infinicoder-native --help`。CPU 隔离不可用时不能回退到宿主 shell。

### Native 普通循环

在低层 Python API 中，`CoreRequest.loop_policy` 接受 `NativeLoopPolicy`。

普通 Native 循环默认在执行前检查可识别的编辑。可通过
`NativeLoopPolicy(review_edits=False)` 关闭。它识别单个字面路径的
`cat` here-document 重定向和简单的 `sed -i` 替换。对从 `/tmp` 用 `cp` 或 `mv`
直接写入项目文件的操作，也检查目标文件。若同一条命令先用 here-document
写临时文件，再复制或移动该文件，则只解析结束标记后的单条转存命令。
识别到越界会退回整条命令。运行时不会改写命令或替模型操作其他文件。

目录范围沿用调用方提供的 `TaskSpec.allowed_paths`。任务中的明确文件声明也可提供提示，
例如 `Only edit lib/engine.py.` 或 `Do not modify public.py.`。显式指定的新 Python 文件无需预先存在。
可用 `./` 前缀区分文件路径与同名 Python 符号。禁止修改 `pricing/**` 或 `pricing/*` 时，按整棵子树保护。禁止修改 `pricing.total` 时，文件级审查会保守地保护 `pricing.py`。非文件类的业务描述不会单独拦截普通编辑。
例如 `Do not modify inputs.` 保护调用方传入的对象，`Do not modify ./inputs.` 保护文件。
若项目里已有同名文件且措辞有歧义，保留文件保护并暂停自动接管。单独的格式要求不会限制可编辑文件。
用逗号或 `and` 并列的保护对象会分别处理。例如 `Keep api.py and the gateway/stage adapter interfaces unchanged.`
会保护 `api.py`，同时允许在授权范围内修改实现文件。未核实的接口描述会阻止自动修复接管。
该规则只拆分保护要求。如需指定多个允许写入的位置，请使用 `TaskSpec.allowed_paths`。
文件范围冲突或使用不支持的路径模式时，编辑审查会退回可识别的写入。
当任务点名 Python
公开符号并要求保持接口时，运行时从当前源码跟踪简单的导入别名和原样参数转发。
若拟修改的位置是转发层且还有调用额度，每个路径最多退回一次并提示候选实现位置。
模型可以检查后重新提交该编辑。退回操作消耗原有模型调用额度，不产生执行结果。
同一路径因同一范围限制连续四次被退回时，循环以 `EditScopeStalled` 结束，
调用方仍独立验收当前工作区。执行其他操作后重新计数。
`native_result.edit_reviews` 记录退回原因、调用序号、路径和静态推断所用的源码摘要。

这项检查无法推断任意脚本的写入效果。未知命令仍交给原执行器。需要强制隔离时，
使用相应的沙箱与目录权限配置。单文件隔离交付和自行管理窗口的适配器沿用原流程。

#### 提交前的行为检查

普通的 `cpu-auto` 和 `cpu-plain` 内置观察器允许行为检查。使用 `--baseline` 或
`SolvePolicy(backend="native", enhancements=False)` 会同时关闭上下文压缩、
停滞检测、编辑审查和行为检查。沙箱、传输限额与独立终验仍然生效。
检查配置见 `inspect_task` 返回的 `loop_policy`。实际是否绑定行为检查见
`native_result.behavior_review_bound`，检查和修复记录见 `behavior_reviews`。

普通 Native 循环在 Linux CPU 沙箱中对明确的 Python 实现进行提交前检查。
该路径要求调用方原样提供任务、启用编辑审查、至少六次调用额度，并使用受支持的传输层。
自定义上下文、规划、目录权限或隔离交付的任务保留原流程。
通过 `NativeLoopPolicy(verify_behavior=False)` 可以关闭行为检查。

例如，保留公开接口的任务可以附带以下内容。

```text
Fix billing.total. Preserve public interfaces.
assert billing.total([1, 2]) == 3
Public tests: tests/test_total.py
```

仅提取调用方明示的字面量等式和指定测试中直接导入该入口的简单断言。
在隔离进程中按 Python 的 `==` 语义比较原始结果，保留列表与元组的区别，不额外设置浮点容差。
不执行测试文件，不让模型生成预期值。测试源码在首次编辑前固定，修改后不再使用。
断言可用 `iter([1, 2])` 表达单次遍历。明确要求不修改输入、返回新列表时，
检查器会核对嵌套列表和字典的内容、顺序及对象身份。返回新列表的要求会排除调用前后属于输入的列表，不要求深拷贝列表中的每个元素。
一组样例按顺序调用同一入口，禁止修改输入时会复核之前各次调用的输入，要求新列表时也不能复用先前的返回列表。返回类型约束同样用于自动生成的流式样例。
要求保留接口时沿用原参数种类。默认值支持字面量和同一模块中唯一、直接赋值的不可变字面量常量，静态分析无法确定签名时不根据这些样例自动修复。
对于两个参数的单次整数流和非负数量，若公开任务明确以 `min(limit, len(items))`
约束结果数量，可独立测量长度。明确要求零数量不读取时还会检查读取次数。
这些约束只覆盖可识别的英文表述，不推测结果内容、排序或其他副作用。
对于 `Allowed scope: Cart.total in cart.py.` 这样的显式函数范围，
仅核对函数体、签名和同一文件中的其他定义，不推断对象的构造方式。

只在普通循环单独提交时检查。按声明顺序检查公开样例，保留重复调用。
只有在同一源码版本的只读环境和独立可写副本中，同一位置的公开断言出现相同失败，才可推迟提交。
编辑审查和行为验证共用同一份任务约束。系统按语句区分文件范围、入口签名、兼容性要求和公开样例。`Implement billing.total(xs).` 描述函数签名，三引号字符串中的内容不作为公开断言。任务断言仅支持无附注、可无损重放的等式。无法识别完整指令时记录 `unverified_instruction`，保留样例用于诊断，自动修复不会接管提交。
按 Python 逻辑语句识别跨行调用。不会执行说明文字中的代码。缺失初始化步骤、异常断言或超出容量的样例只供参考。
任务与测试文件混合、多个测试作用域、额外导入、非空测试包初始化或名称遮蔽也只提供提示。
只读挂载导致的权限异常视为探针不可用。
最多检查三个行为版本，反馈两次，记录见 `native_result.behavior_reviews`。
未确认的结果不改变提交，最终验收仍由调用方负责。

在命令独立的临时环境中，首次推迟提交后，修复命令改在私有副本执行，继续使用原调用和时间预算。
隔离修复最多使用总请求额度的五分之一（向下取整），上限为 12 次，包含重试。
不足两次时不推迟提交。后续提示不重置额度，达到上限后以 `RepairLimit` 结束修复并复验已有修改。
运行时仅从副本提取目标文件，在原提交的干净副本上重新检查行为样例和显式修改范围。
只读和可写环境的公开复验均通过后，候选进入 `repair_pending`。工作区中的业务数据库及其日志随项目复制，副本内的符号链接必须指向对应的项目路径。业务文件的硬链接关系在副本内部重建，副本不会与原项目共享这些文件。对指向副本范围外的硬链接，在私有目录中最多重建 4096 个额外名称以保留链接计数，超过上限时停止复制。运行状态目录须独立于项目。
内置 CPU 终验在独立副本中只读挂载待交付文件，
请将构建产物和临时文件写到沙箱的 `/tmp`。验收副本内仅允许新增普通 `.log` 日志和受检的 SQLite 辅助文件，避免生成的代码或配置遮盖实际提交。内置 CPU 终验默认给 pytest 设置 `-o cache_dir=/tmp/pytest-cache`。验收核对已有文件和目录的权限。SQLite 主库及已有事务日志须保持不变。只读查询可以创建空日志。新增或刷新的共享索引需要匹配原有索引的有效内容，或能从原始主库和事务日志独立重建。新增的非空 WAL 或回滚日志会阻止发布。终验通过后，先暂存候选，再对原工作区核对版本，最后原子替换目标文件并记录 `repair_published`。请独占工作区，单文件替换无法锁定其他进程对整个项目的并发修改。
写回前，`native-run.json` 临时记录 `publishing`、路径和替换前后的 SHA-256。异常中断时若只留下此状态，请对照实际文件摘要和验收回执确认是否完成，避免重复写入。
这一保护仅覆盖隔离修复和单文件交付，普通循环在隔离修复前所做的直接编辑不会自动撤销。
诊断文件和其他修改不随修复交付。异常中断、复验失败、预算不足时保留原提交。
含链接、超过 2048 项或 16 MiB 的源码树不启动隔离修复。

Linux `CpuExecution` 的普通命令和只读样例检查默认对每个进程设置 8 GiB 虚拟地址空间上限。
子进程继承该上限，更低的宿主限制仍生效。大规模构建可在构造适配器时通过
`command_address_space_bytes` 调整。这个限制不约束进程树的内存总量，也不改变独立终验的配置。

普通循环默认保留原始历史。只有完整请求首次超过输入预算时，`compact_history` 才启动恢复，
后续请求保留任务和可容纳的近期操作。`normalize_listings` 默认关闭，显式开启后会在普通
目录列表中替换时间戳，首次超限前也生效。

`detect_stalls` 默认开启，仅在恢复阶段检测重复覆盖写入、诊断初始化失败和重复操作。
连续两次输出截断后，优先尝试聚焦近期操作的视图，装不下时仍使用普通压缩。
历史压缩后，相同命令连续四次返回相同退出码和输出时，普通循环对工作区取摘要并提醒模型。
再连续四次得到相同结果且工作区摘要一致时，循环以 `NoProgress` 结束，仍由调用方独立验收。
摘要无法取得时不会据此停止。外部状态和被忽略的缓存不在摘要内，需持续轮询时可关闭停滞检测。
这些设置仅作用于普通循环及选用普通窗口的适配器。关闭压缩后，传输层仍拒绝超出上下文的请求。
`native_result` 中的 `loop_policy` 记录配置，`plain_window_bound` 和 `stall_monitor_bound`
记录实际接入状态。普通窗口的 `recovery.first_overflow` 记录首次超限的消息数、输入 token 数及上限，
未超限时为 `null`。`recovery.projections` 记录各次恢复采用的视图。原始工具输出保留在轨迹中。

单文件交付由 `delivery_path` 单独指定。它从任务总时限中预留 20%（最多 180 秒）用于终验和发布。
请求超时、上下文无法压缩或编码时限耗尽后，只有最近已完成动作对应的文件仍然一致，才可以尝试终验。
写入命令超时留下的内容不能发布，即使随后用完调用额度或成功读取了同一文件。
单文件交付和隔离修复使用受限的前台 Bash 命令，支持管道、简单整数运算和字面量 here-document。
遇到命令替换、条件命令链等无法确认生成器退出状态的写法时，应拆成独立命令，或用带引号的分隔符传入脚本。
事务以外层命令的退出状态为准。避免使用会吞掉子进程错误的包装器。对受保护的编辑，系统按选项参数逐层解析 `env`、`timeout` 等包装器。遇到不支持的选项时请拆成独立命令。`find -exec … \;` 无法可靠传递子进程失败，受保护的编辑仅支持能传播失败的批处理形式，例如 `find . -name '*.txt' -exec cat '{}' +`。独立终验仍应覆盖必须保留的接口。
内置沙箱在每条受保护命令开始前备份私有工作副本和任务暂存区。工作台连接独立于这两个目录。失败、超时、输出超限或留下无法再次备份的文件时会回滚两处修改。
下一条命令从最近一次成功状态继续，失败生成的临时文件不会保留。普通编码命令不使用这套限制。
每次备份需要额外的临时空间和复制时间，请避免将大型构建缓存放入交付副本。
主动取消不会发布。请用 `outcome.success` 判断独立验收结果，用 `exit_reason` 查看编码停止原因。
