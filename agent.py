# Запуск uv run --env-file .env agent.py
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage
from langchain.tools import tool
from rich.pretty import pprint
import os

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")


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

# print("Тестовый вызов тула get_current_time:", get_current_time.invoke({}))

# messages = [system_message, HumanMessage("Кто ты?")]
# response = model_with_tools.invoke(messages)
# pprint(response)

# messages = [system_message, HumanMessage("Который час?")]
# response = model_with_tools.invoke(messages)
# pprint(response)

messages = [system_message, HumanMessage("Который час?")]
response = model_with_tools.invoke(messages)
while response.tool_calls:
    messages.append(response)
    for tool_call in response.tool_calls:
        if tool_call["name"] == 'get_current_time':
            tool_result = get_current_time.invoke(tool_call)
            messages.append(tool_result)
    response = model_with_tools.invoke(messages)
messages.append(response)
pprint(messages)

