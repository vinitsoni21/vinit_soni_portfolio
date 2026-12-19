"""Search locally, optionally generate using a local Ollama model. Python 3.10+."""
import argparse, json, math, re
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

docs = [['LLM chatbot', 'Gemini requests go through LiteLLM. A backup API key allows a retry after a failed request. I log latency, model and token usage to diagnose failures.', 'AI LLM fallback retries error cost monitoring'], ['Conversation history', 'FastAPI handles POST /chat. SQLite stores messages by session so the app can reload a conversation using GET /sessions/{session_id}/messages.', 'chatbot chat memory database API sessions'], ['Churn prediction', 'POST /predict accepts tenure, monthly charges, contract and internet service. FastAPI validates the input with Pydantic. The model returns a churn probability and a flag above 0.5.', 'machine learning ML API telecom prediction'], ['City expansion', 'Surat leads the ten-city quick-commerce model at ₹645.9 crore per year. The model assumes six orders per month per adopting household. I would validate local demand before opening a store.', 'grocery market sizing growth cities excel'], ['Product experiment', 'Moving the first game gate from level 30 to 40 lowered day 7 retention by 0.82 percentage points in the A/B test. The day 1 difference was inconclusive.', 'testing players cookie cats'], ['Fulfilment audit', 'I grouped 128,975 Amazon line items into 120,378 orders in SQL. Merchant fulfilment had a 4.68 percentage point higher cancellation rate.', 'retail cancellations business analytics'], ['Retrieval demo', 'TF-IDF weights words in these notes. Cosine similarity ranks matches. The optional Python RAG example sends up to two matched notes to a local language model with source IDs.', 'RAG retrieval search ranking Ollama LLM generation'], ['Marketing channels', 'Email led the full year, but Facebook fell from first to last between halves. I would test incremental profit before reallocating budget.', 'campaign growth acquisition'], ['Retention analysis', 'Among monthly subscribers with up to three months of tenure, 595 of 1,025 customers had churn flags. I would test setup support against a control group.', 'onboarding telecom churn']]

def tokens(text):
    stop = set("a an the to what how did do you i is in of on and for which my does are with about was why".split())
    return Counter(w for w in re.findall('[a-z0-9]+', text.lower()) if w not in stop)

def retrieve(question):
    rows = [tokens(" ".join(d)) for d in docs]
    def vector(counts):
        weights = {w:n*(1+math.log((len(rows)+1)/(1+sum(w in r for r in rows)))) for w,n in counts.items()}
        norm = math.sqrt(sum(x*x for x in weights.values())) or 1
        return {w:x/norm for w,x in weights.items()}
    q = vector(tokens(question))
    scores = [sum(q.get(w,0)*x for w,x in vector(r).items()) for r in rows]
    return [i for i in sorted(range(len(rows)), key=lambda i:-scores[i]) if scores[i]>0 and scores[i]>=0.6*max(scores)][:2]

def answer(question, model=None):
    ids = retrieve(question)
    if not ids:
        return "No matching notes."
    context = "\n".join(f"[{i+1}] {docs[i][0]} — {docs[i][1]}" for i in ids)
    if not model:
        return context
    payload = {"model":model,"stream":False,"messages":[
        {"role":"system","content":"Use only the supplied evidence. Cite its bracketed IDs. Say when evidence is insufficient.\n"+context},
        {"role":"user","content":question}]}
    req = Request("http://127.0.0.1:11434/api/chat",data=json.dumps(payload).encode(),
                  headers={"Content-Type":"application/json"})
    with urlopen(req, timeout=120) as response:
        result=json.load(response)["message"]["content"]
    return result+"\n\nRetrieved evidence\n"+context

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--model",help="Name of a model already installed in Ollama")
    args=parser.parse_args()
    print(answer(args.question,args.model))
