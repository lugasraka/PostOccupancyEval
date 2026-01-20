"""
Quick test script to verify HuggingFace provider setup
"""
import requests
from config import Config
from llm_providers import HuggingFaceProvider

print("=== Configuration Check ===")
print(f"HF_API_TOKEN loaded: {Config.HF_API_TOKEN[:20] if Config.HF_API_TOKEN else 'None'}...")
print(f"DEFAULT_PROVIDER: {Config.DEFAULT_PROVIDER}")

print("\n=== Provider Initialization ===")
provider = HuggingFaceProvider(api_token=Config.HF_API_TOKEN)
print(f"Provider name: {provider.get_provider_name()}")
print(f"Token in provider: {provider.api_token[:20] if provider.api_token else 'None'}...")

print("\n=== Availability Check ===")
is_available, models = provider.is_available()
print(f"Is available: {is_available}")
print(f"Models: {models}")

print("\n=== Direct API Test (OpenAI-compatible format) ===")
print("Testing OpenAI-compatible chat completions endpoint...")

url = "https://router.huggingface.co/v1/chat/completions"
headers = {
    "Authorization": f"Bearer {Config.HF_API_TOKEN}",
    "Content-Type": "application/json"
}
payload = {
    "model": models[0],
    "messages": [{"role": "user", "content": "Hello"}],
    "temperature": 0.7,
    "max_tokens": 50
}

print(f"\nTrying: {url}")
try:
    response = requests.post(url, headers=headers, json=payload, timeout=30)
    print(f"  Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        content = result.get("choices", [{}])[0].get("message", {}).get("content", "No content")
        print(f"  SUCCESS: {content[:100]}...")
    else:
        print(f"  Error: {response.text[:200]}")
except Exception as e:
    print(f"  Exception: {str(e)[:100]}")

print("\n=== Test Generation with Provider ===")
print("Testing with provider.generate()...")
result = provider.generate(
    "Say hello in one sentence",
    model=models[0],
    temperature=0.7,
    max_tokens=50
)
print(f"Result: {result}")
