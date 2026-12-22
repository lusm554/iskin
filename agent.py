# Запуск uv run --env-file .env agent.py
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage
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

model_with_tools = model.bind_tools([get_current_time])
system_message = SystemMessage("Ты Искин - ИИ помощник. Живешь в телеграмм группе. Отвечай максимально кратко.")
request = HumanMessage("Который час?")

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
        if tool_call["name"] == 'get_current_time':
            tool_result = get_current_time.invoke(tool_call)
            messages.append(tool_result)
pprint(messages)
print(f"{calls_counter=}")