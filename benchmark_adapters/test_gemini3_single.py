from litellm import completion
import os

os.environ['GEMINI_API_KEY'] = os.getenv('GEMINI_API_KEY')
response = completion(
    model="gemini/gemini-3-pro-preview", 
    messages=[{"role": "user", "content": "write code for saying hi from LiteLLM"}]
)
print(response.choices[0].message['content'])