from openai import OpenAI
import json

messages = [
{
    'role': 'user',
    'content': "Given the following product, please provide possible reactants.\n[C][N][C][=C][C][=C][Branch1][P][O][Si][Branch1][C][C][Branch1][C][C][C][Branch1][C][C][Branch1][C][C][C][C][=C][Ring1][=C]"
}]

openai_api_key = "EMPTY"
openai_api_base = "http://10.1.0.232:8005/v1"
client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)
model_name = client.models.list().data[0].id

response = client.chat.completions.create(
    model=model_name,
    messages=messages,
    temperature=0.8,
    top_p=0.95,
    max_tokens=1024,
    extra_body={
        "chat_template_kwargs": {"enable_thinking": False}
    }
)
print(json.dumps(response.model_dump(), indent=2, ensure_ascii=False))