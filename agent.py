# Запуск uv run --env-file .env agent.py
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from rich.pretty import pprint
import os

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MAX_CALLS = 5

@tool
def get_current_time() -> str:
    """
    Получить текущие дату и время.
    """
    import datetime
    return str(datetime.datetime.now())


model_name = "openrouter:deepseek/deepseek-v4.1-flash-1214"
model = init_chat_model(
    model=model_name,
    api_key=OPENROUTER_API_KEY,
)

tools = [get_current_time]
tools_registry = {tool.name: tool for tool in tools}

model_with_tools = model.bind_tools(tools)
system_message = SystemMessage("Ты Искин - ИИ помощник. Живешь в телеграмм группе. Отвечай максимально кратко. При ошибки вызова инструмента объясни пользователю, что инструмент сейчас не доступен.")
request = HumanMessage("Который час?")

def tool_runtime(tool_call: dict, tools_registry: dict) -> ToolMessage:
    tool_executable = tools_registry.get(tool_call["name"], None)
    try:
        if tool_executable:
            tool_result = tool_executable.invoke(tool_call)
        else:
            tool_result = ToolMessage(
                content=f"Tool {tool_call["name"]!r} not found.",
                tool_call_id=tool_call["id"],
                status="error",
            )
    except Exception as e:
        print(f"While calling {tool_call['name']} unexpected error: {type(e).__name__}")
        tool_result = ToolMessage(
            content=f"Произошла непредвиденная ошибка при вызове инструмента.",
            tool_call_id=tool_call["id"],
            status="error",
        )
    return tool_result

messages = [system_message, request]
calls_counter = 0
is_final_call = False
while True:
    print(f"{calls_counter=}")
    is_final_call = calls_counter == MAX_CALLS-1
    response = (model if is_final_call else model_with_tools).invoke(
        messages+[SystemMessage("Финализируй ответ по истории сообщений.")] if is_final_call
        else messages
    )
    calls_counter += 1
    messages.append(response)
    if (not response.tool_calls) or is_final_call:
        break
    for tool_call in response.tool_calls:
        tool_result = tool_runtime(tool_call, tools_registry)
        messages.append(tool_result)
pprint(messages)
print(f"{calls_counter=}")