import requests

# ========== API Key ==========
API_KEY = "AQ.Ab8RN6LFKXJIs8O9Fdl30Y9vhqAacraDExbS61UwfI_6URML8A"  

def ask_gemini(question):
    # ✅ Gemini 2.0 Flash ব্যবহার করুন
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={API_KEY}"
    headers = {"Content-Type": "application/json"}
    prompt = f"Give a SHORT and CONCISE answer (2-3 sentences) to this farming question: {question}"
    data = {"contents": [{"parts": [{"text": prompt}]}]}
    
    try:
        response = requests.post(url, headers=headers, json=data)
        result = response.json()
        if 'candidates' in result:
            return result['candidates'][0]['content']['parts'][0]['text']
        else:
            return f"Error: {result}"
    except Exception as e:
        return f"Error: {e}"

print("="*60)
print("🌾 BANGLADESH AGRICULTURAL ASSISTANT 🌾")
print("Powered by Gemini 2.0 Flash")
print("="*60)

print("\n" + "="*60)
print("💬 INTERACTIVE MODE - Ask anything about farming!")
print("Type 'quit' to exit")
print("="*60)

while True:
    user_question = input("\n👨‍🌾 Your question: ")
    
    if user_question.lower() in ['quit', 'exit', 'bye']:
        print("\n👋 Happy farming! Stay safe!")
        break
    
    if user_question.strip():
        print("\n🤖 Thinking...")
        answer = ask_gemini(user_question)
        print(f"\n🤖 Answer: {answer}")
    else:
        print("Please ask a question!")