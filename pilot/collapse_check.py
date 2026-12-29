"""Is the plain-SVD perplexity collapse real? (a) A full-rank round trip must reproduce the dense perplexity; (b) compress one block type at a time."""
import os,sys,math,torch
from tnlib import *
from datasets import load_dataset; from transformers import AutoModelForCausalLM, AutoTokenizer
R="Qwen/Qwen3-1.7B"; dev="cuda:0"; tok=AutoTokenizer.from_pretrained(R); model=AutoModelForCausalLM.from_pretrained(R,dtype=torch.bfloat16).to(dev).eval()
t=tok("\n\n".join(load_dataset("Salesforce/wikitext","wikitext-2-raw-v1",split="test")["text"]),return_tensors="pt").input_ids[0]
@torch.no_grad()
def ppl(N=20,L=2048):
    s=0
    for i in range(N):
        x=t[i*L:(i+1)*L][None].to(dev); s+=float(torch.nn.functional.cross_entropy(model(x,use_cache=False).logits[0,:-1].float(),x[0,1:],reduction="sum"))
    return math.exp(s/(N*(L-1)))
lin={n:m for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and ".layers." in n}; L=lambda n:int(n.split(".layers.")[1].split(".")[0])
print("dense (20 segments)",ppl(),flush=True)
def run(tag,sel,rho):
    o={n:lin[n].weight.data.clone() for n in lin if sel(n)}
    for n in o:
        W=o[n].float(); m,k=W.shape; r=min(m,k,max(1,int(rho*m*k/(m+k)))); lin[n].weight.data.copy_(trunc(W,r).to(torch.bfloat16))
    print(tag,"rho",rho,"n",len(o),"ppl",round(ppl(),2),flush=True)
    for n in o: lin[n].weight.data.copy_(o[n])
run("full rank, layer 5",lambda n:L(n)==5,9.)
for l in (0,1,2,3,4,10): run(f"mlp layer {l}",lambda n:L(n)==l and "mlp" in n,.9)
run("attn all",lambda n:"attn" in n,.9); run("mlp layers>=4",lambda n:"mlp" in n and L(n)>=4,.9)
