import json
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Dict, Optional
from openai import OpenAI

# 初始化 App
app = FastAPI(title="Resume Optimizer API")

# 必须紧紧挨着 app = FastAPI()，千万不要写到后面去！
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


client = OpenAI(
    api_key="sk-6c2289faf817444a9caedf24c087a629",       # 填回你真实的 API Key
    base_url="https://api.deepseek.com" # 填回你真实的 Base URL (比如 deepseek 等)
)


# ==========================================
# 1. 定义核心状态对象 (State Models)
# ==========================================
class EvalResult(BaseModel):
    score: int
    is_pass: bool
    missing_keywords: List[str] = []
    capability_gaps: List[str] = []
    next_focus: str = ""
    reasoning_log: str = ""

class ResumeSession(BaseModel):
    session_id: str
    jd_content: str
    current_draft: str
    qa_history: List[Dict[str, str]] = []  # 记录问答历史，如 [{"q": "...", "a": "..."}]
    latest_eval: Optional[EvalResult] = None

# ==========================================
# 2. 内存数据库 (模拟持久化)
# ==========================================
# 在 Windows 本地开发时，只要服务不重启，这个字典就能记住所有对话
SESSION_DB: Dict[str, ResumeSession] = {}

# ==========================================
# 3. Request & Response 传输模型
# ==========================================
class StartRequest(BaseModel):
    jd_content: str
    initial_draft: str

class ReplyRequest(BaseModel):
    session_id: str
    user_answer: str

class ChatResponse(BaseModel):
    session_id: str
    status: str  # "asking" 或 "completed"
    message: str # 追问的问题，或者最终排版好的简历
    current_score: int

# ==========================================
# 4. 模拟的 LLM 调用节点 (你的 Prompt 将填入这里)
# ==========================================
def llm_evaluator(jd: str, draft: str) -> EvalResult:
    """评审官节点：调用大模型，严格返回 JSON 评估结果"""
    
    # 1. 组装 System Prompt
    system_prompt = """
# 角色设定
你是一位资深技术 HR 兼高级技术专家。你的目标是：以最大化候选人简历通过率为导向，深度评估用户的【经历草稿】。

# 评估双轨制
1. JD 契合度扫描
2. 能力实证检验 (STAR法则/量化指标)

# 判停与打分逻辑
综合评估给出 0-100 的评分。只有当分数 ≥ 90，且没有致命的能力缺失时，is_pass 才为 true。

# 输出格式约束
必须且只能输出合法的 JSON，绝不能包含 Markdown 标记（如 ```json）或任何多余字符。包含字段：
score(int), is_pass(bool), missing_keywords(list), capability_gaps(list), next_focus(str), reasoning_log(str)
"""
    
    # 2. 组装用户的输入
    user_prompt = f"目标岗位 JD：\n{jd}\n\n当前经历草稿：\n{draft}"
    
    try:
        # 3. 发起大模型 API 请求
        response = client.chat.completions.create(
            model="deepseek-v4-flash",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.1
        )
        
        # 4. 获取模型返回的字符串并解析为 Python 字典
        result_text = response.choices[0].message.content
        result_dict = json.loads(result_text)
        
        # 5. 将字典转换为 Pydantic 模型并返回
        return EvalResult(**result_dict)
    
    except Exception as e:
        print(f"调用大模型或解析 JSON 失败: {e}")
        # 如果报错，提供一个默认的兜底返回值
        return EvalResult(
            score=0, is_pass=False, missing_keywords=[], capability_gaps=[],
            next_focus="", reasoning_log=f"Error: {str(e)}"
        )

def llm_interviewer_stream(session_id: str, draft: str, eval_result: EvalResult):
    """面试官节点（流式版本）：一边思考，一边将文字吐给前端"""
    
    missing_points = ", ".join(eval_result.missing_keywords + eval_result.capability_gaps)
    system_prompt = f"""
你是一个专业、温和的资深技术面试官。
当前草稿：{draft}
目前缺失：{missing_points}
下一步追问方向：{eval_result.next_focus}

请向候选人提出【一个】具体、引导式的追问问题，帮助他回忆细节。
要求：语气自然，每次只问一个问题，直接输出纯文本。
"""

    try:
        # 1. 开启 stream=True
        response = client.chat.completions.create(
            model="deepseek-v4-flash", # 注意填写真实模型名
            messages=[{"role": "system", "content": system_prompt}],
            temperature=0.6,
            stream=True # <--- 核心开关
        )
        
        full_question = ""
        # 2. 循环读取大模型吐出的每一个字
        for chunk in response:
            if chunk.choices[0].delta.content:
                text = chunk.choices[0].delta.content
                full_question += text
                
                # 3. 组装成 SSE (Server-Sent Events) 格式的数据包
                data = {
                    "session_id": session_id,
                    "status": "asking",
                    "current_score": eval_result.score,
                    "chunk": text  # 这里面只有 1~2 个字
                }
                # 用 yield 把这个包推给前端，注意 \n\n 是 SSE 格式的标准结尾
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                
        # 4. 流式输出结束后，把完整的问题存入内存数据库
        session = SESSION_DB[session_id]
        session.qa_history.append({"q": full_question, "a": ""})
        SESSION_DB[session_id] = session

    except Exception as e:
        print(f"流式调用失败: {e}")
        error_data = {"session_id": session_id, "status": "asking", "current_score": eval_result.score, "chunk": "网络有点小问题，你能再详细说说你的技术难点吗？"}
        yield f"data: {json.dumps(error_data, ensure_ascii=False)}\n\n"

def llm_merger(draft: str, user_answer: str) -> str:
    """融合节点：将用户的口语化回答融入到原草稿中"""
    
    system_prompt = f"""
你是一个专业的简历精修专家。
【原简历草稿】：
{draft}

【用户刚刚补充的细节】：
{user_answer}

你的任务是：将用户补充的细节进行专业化、书面化处理，并巧妙地融合到原简历草稿中。
要求：
1. 保持原有的逻辑框架，补充新的数据和技术细节。
2. 语言必须精炼、专业，符合程序员写简历的习惯（多用动词开头，如：设计、重构、优化）。
3. 直接输出融合后的【全新简历草稿】纯文本，不要任何多余的解释或前后缀。
"""
    
    try:
        response = client.chat.completions.create(
            model="deepseek-v4-flash",
            messages=[{"role": "system", "content": system_prompt}],
            temperature=0.3
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"融合器调用失败: {e}")
        return draft + f"\n（补充细节：{user_answer}）"

# ==========================================
# 5. 核心 API 路由 (状态机调度逻辑)
# ==========================================
@app.post("/start")
async def start_optimization(req: StartRequest):
    # 1. 初始化
    session_id = str(uuid.uuid4())
    session = ResumeSession(session_id=session_id, jd_content=req.jd_content, current_draft=req.initial_draft)
    SESSION_DB[session_id] = session # 先存入内存
    
    # 2. 后台打分 (不流式)
    eval_result = llm_evaluator(session.jd_content, session.current_draft)
    session.latest_eval = eval_result
    
    # 3. 判停
    if eval_result.is_pass:
        return {"session_id": session_id, "status": "completed", "message": session.current_draft, "current_score": eval_result.score}
    
    # 4. 返回流式响应，调用我们的生成器
    return StreamingResponse(
        llm_interviewer_stream(session_id, session.current_draft, eval_result),
        media_type="text/event-stream" # 声明这是流式事件类型
    )

@app.post("/reply")
async def user_reply(req: ReplyRequest):
    session = SESSION_DB.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
        
    session.qa_history[-1]["a"] = req.user_answer
    
    # 后台融合与打分 (不流式)
    new_draft = llm_merger(session.current_draft, req.user_answer)
    session.current_draft = new_draft
    eval_result = llm_evaluator(session.jd_content, session.current_draft)
    session.latest_eval = eval_result
    
    if eval_result.is_pass:
        return {"session_id": session.session_id, "status": "completed", "message": session.current_draft, "current_score": eval_result.score}
    
    # 返回流式响应
    return StreamingResponse(
        llm_interviewer_stream(session.session_id, session.current_draft, eval_result),
        media_type="text/event-stream"
    )