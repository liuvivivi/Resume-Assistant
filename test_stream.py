import requests
import json
import sys

url = "http://127.0.0.1:8000/start"
# 在 Python 里写字典，再也不用管那些恶心的反斜杠了！
payload = {
    "jd_content": "需要有高并发和系统架构能力，熟悉Redis和MySQL调优。",
    "initial_draft": "我做过后端开发，会写Python。"
}

print("正在呼叫面试官...\n")

try:
    # 发起请求并开启流式接收
    with requests.post(url, json=payload, stream=True) as response:
        for line in response.iter_lines():
            if line:
                decoded_line = line.decode('utf-8').replace('data: ', '')
                try:
                    data = json.loads(decoded_line)
                    # 像打字机一样打印出面试官说的话
                    sys.stdout.write(data.get("chunk", ""))
                    sys.stdout.flush()
                except json.JSONDecodeError:
                    pass
    print("\n\n(流式传输结束)")
except Exception as e:
    print(f"请求失败，请确认你的 main.py 服务已经启动！错误信息：{e}")