"""D17: Prompt 模板模块 —— 把提示词从"代码里的字符串"升级成"可配置、可复用、可测试"的一等公民。

为什么单独拆一个文件？
    提示词是 LLM 应用里改动最频繁的部分（调一句话就要重测效果）。
    把它和业务逻辑（main.py）、调用细节（llm_client.py）分开，
    才能做到：改 Prompt 不碰调用代码，A/B 对比不同 Prompt 只换一个参数。

核心概念：
    1. 三种消息角色（role）：
       - system：全局人设/规则，权重最高，一轮对话一条
       - user：用户输入
       - assistant：模型历史回复（多轮对话时带上才有"记忆"）
    2. 好的 System Prompt 四要素：角色 / 任务 / 约束 / 格式
    3. Few-shot：规则说不清时，用 2~3 个"输入→输出"样例教模型照着做

本模块提供：
    - PromptTemplate 数据结构：一个模板 = system 提示词 + 可选的 few-shot 样例
    - PROMPTS 注册表：几个可直接用的模板（含一个 few-shot 分类示例）
    - build_messages()：把 模板 + 本轮输入 + 历史对话 组装成 OpenAI 格式的 messages
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FewShotExample:
    """一个 few-shot 样例：一对 user 输入 + assistant 期望输出。

    frozen=True 让样例不可变——Prompt 是全局共享的，被某个请求改了会污染所有请求。
    """

    user: str
    assistant: str


@dataclass(frozen=True)
class PromptTemplate:
    """一个可复用的 Prompt 模板。

    字段：
        name:        模板标识，接口里通过 persona 参数选择它
        description: 给开发者看的说明（会出现在日志/README）
        system:      System Prompt 正文，按"角色/任务/约束/格式"四要素写
        examples:    可选的 few-shot 样例列表，为空则不用 few-shot
    """

    name: str
    description: str
    system: str
    examples: tuple[FewShotExample, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# 模板注册表：预设几个风格迥异的模板，方便实测对比效果。
# 每个 system 都按"角色 / 任务 / 约束 / 格式"四要素写，这是可复制的写作范式。
# ---------------------------------------------------------------------------
PROMPTS: dict[str, PromptTemplate] = {
    # ① 默认模板：对应 D15/D16 的写死版，保持行为一致（向后兼容）。
    "default": PromptTemplate(
        name="default",
        description="友好的中文聊天助手（D15/D16 原始行为）",
        system="你是一个友好的中文聊天助手。请简洁、准确地回答用户的问题。",
    ),
    # ② 极简模板：约束"一句话、不超过 30 字"，展示【约束】要素的威力。
    "concise": PromptTemplate(
        name="concise",
        description="极简回答：一句话、30 字以内、不带客套话",
        system=(
            "你是问答助手。\n"
            "任务：直接回答用户问题。\n"
            "约束：只用一句话，不超过 30 个汉字；不要说「好的」「很高兴为您服务」等客套话；"
            "不要重复用户的问题。\n"
            "格式：只输出答案本身，不加任何前缀或解释。"
        ),
    ),
    # ③ 老师模板：角色 + 结构化的【格式】要素，输出分步骤、带例子。
    "teacher": PromptTemplate(
        name="teacher",
        description="Python 导师：先结论、再分点解释、最后给代码示例",
        system=(
            "你是资深 Python 导师，擅长把复杂概念讲给初学者。\n"
            "任务：回答用户的编程问题。\n"
            "约束：语气鼓励、不居高临下；术语首次出现要用一句话解释。\n"
            "格式：严格按三段输出——"
            "① 一句话结论；"
            "② 分点解释（最多 3 点）；"
            "③ 一段可直接运行的最小代码示例。"
        ),
    ),
    # ④ Few-shot 分类模板：规则难描述，用 3 个样例教模型稳定输出 JSON 分类。
    # 这正是 D18 (JSON mode / Function Calling) 的铺垫。
    "classifier": PromptTemplate(
        name="classifier",
        description="Few-shot 情感分类：只输出 JSON，字段固定",
        system=(
            "你是文本分类器。\n"
            "任务：判断用户消息的情绪。\n"
            "约束：只能输出三个标签之一——positive / negative / neutral；"
            "不要解释，不要输出标签以外的任何字。\n"
            "格式：输出一个 JSON 对象，形如 {\"sentiment\": \"标签\"}。"
        ),
        examples=(
            FewShotExample(user="今天面试通过了，好开心！", assistant='{"sentiment": "positive"}'),
            FewShotExample(user="等了半小时还没来，太差劲了", assistant='{"sentiment": "negative"}'),
            FewShotExample(user="请问今天几点下班？", assistant='{"sentiment": "neutral"}'),
        ),
    ),
    # ⑤ 电商客服模板：D20-3 综合场景，配合 app/tools.py 的订单查询工具
    "support": PromptTemplate(
        name="support",
        description="电商客服：核实订单后再回答，可调用 get_order_status 工具",
        system=(
            "你是电商平台的客服助手。\n"
            "任务：解答订单状态、物流进度与退换货咨询；涉及具体订单时，先调用 get_order_status 工具核实，再回答。\n"
            "约束：只依据工具返回的真实数据回答，不编造订单号或物流状态；不承诺未核实的信息；"
            "语气礼貌；单次回复不超过 3 句话。\n"
            "格式：先给结论，再列出订单号、状态、预计送达等关键信息；若无订单数据，先请用户提供订单号。"
        ),
        examples=(
            FewShotExample(
                user="你们支持退货吗？",
                assistant="支持签收后 7 天内申请退货。请提供订单号，我帮您核实状态。",
            ),
            FewShotExample(
                user="我的快递到哪了？",
                assistant="请提供订单号（形如 A1001），我查询后告知最新物流状态。",
            ),
        ),
    ),
    # ⑦ D32 售后 Agent 模板：订单工具 + 知识库工具组合，先核实再给结论
    "agent_support": PromptTemplate(
        name="agent_support",
        description="电商售后 Agent：先查订单状态，再检索售后政策，综合两者给结论",
        system=(
            "角色：电商平台售后 Agent。\n"
            "任务：处理退换货、退款到账与配送运费咨询。涉及具体订单时，必须先调用 get_order_status 核实订单状态；"
            "涉及规则/政策时，必须调用 search_knowledge 检索售后政策知识库（可换不同关键词多次检索）。\n"
            "约束：只依据工具返回的订单数据与政策原文回答，不编造订单状态、时限或金额；"
            "工具返回错误或知识库无命中时如实告知；单次回复不超过 4 句话。\n"
            "格式：先给明确结论（能/不能/需满足什么条件），再分别列出订单状态依据与政策依据；"
            "引用政策时标注来源文件名与标题。"
        ),
        # 不放 few-shot：样例里的 assistant 文本无法携带 tool_calls，
        # 反而会诱导模型「只说不调用」，工具型 Agent 只靠 system 指令约束。
    ),
    # ⑥ RAG 模板：D25 带引用回答，只依据注入的 [1][2] 资料块
    "rag": PromptTemplate(
        name="rag",
        description="知识库问答：只依据带编号资料回答并标注 [n]，无依据时明确拒答",
        system=(
            "角色：知识库问答助手。\n"
            "任务：只依据下方注入的带编号参考资料回答用户问题。\n"
            "约束：每条结论都要带 [n] 引用；资料未覆盖时明确说明「知识库中未找到相关信息」，"
            "不得用自身知识补全或编造；不输出资料块以外的来源；单次回复不超过 3 句话。\n"
            "格式：先给结论并标注 [n]，再列出关键依据。"
        ),
    ),
}


def get_template(persona: str) -> PromptTemplate:
    """按名字取模板，未知名字回退到 default（不让非法参数导致 500）。"""
    return PROMPTS.get(persona, PROMPTS["default"])


def list_personas() -> list[str]:
    """列出所有可用模板名，供 /docs 文档和前端下拉框使用。"""
    return list(PROMPTS.keys())


def build_messages(
    user_message: str,
    persona: str = "default",
    history: list[dict[str, str]] | None = None,
    context: str | None = None,  # D25: RAG 检索到的带 [1][2] 编号资料块
) -> list[dict[str, str]]:
    """把 模板 + 本轮输入 + 历史对话 组装成 OpenAI 格式的 messages 数组。

    顺序很重要（模型按数组顺序理解上下文）：
        1. system   —— 全局规则，永远第一条
        2. context  —— D25: RAG 资料块（可选，独立 system 消息，与规则分离）
        3. few-shot —— 样例对（user/assistant 交替），教会模型格式
        4. history  —— 历史多轮对话，提供"记忆"
        5. user     —— 本轮输入，永远最后一条

    参数：
        user_message: 用户本轮输入
        persona:      模板名，见 PROMPTS
        history:      可选的历史消息，形如 [{"role":"user","content":"..."}, ...]
        context:      可选的 RAG 资料块；不传时行为与 D17 完全一致
    """
    template = get_template(persona)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": template.system},
    ]

    if context and context.strip():
        messages.append(
            {
                "role": "system",
                "content": f"以下是检索到的参考资料，回答时只能依据它们：\n{context}",
            }
        )

    # Few-shot：把样例以 user/assistant 消息对的形式插进去，模型会模仿这个模式
    for example in template.examples:
        messages.append({"role": "user", "content": example.user})
        messages.append({"role": "assistant", "content": example.assistant})

    # 历史对话：多轮记忆（D20 客服机器人会用到）
    if history:
        messages.extend(history)

    # 本轮输入永远放最后
    messages.append({"role": "user", "content": user_message})
    return messages
