import httpx, os
from dotenv import load_dotenv
load_dotenv()

token = os.getenv("HF_API_TOKEN")
print(f"Using token: {token[:10]}...")

r = httpx.post(
    "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell",
    headers={"Authorization": f"Bearer {token}", "Accept": "image/png"},
    json={"inputs": "a beautiful sunset over mountains"},
    timeout=120,
)

print(f"Status: {r.status_code}")
content_type = r.headers.get("content-type", "unknown")
print(f"Content-Type: {content_type}")
print(f"Size: {len(r.content)} bytes")

if "image" in content_type:
    with open("test.png", "wb") as f:
        f.write(r.content)
    print("SUCCESS - saved test.png! Open it to verify.")
else:
    print(f"Error: {r.text[:500]}")