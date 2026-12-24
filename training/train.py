import torch,random,json,sys,time
import torch.nn as nn,torch.nn.functional as F
from core import *; from gen import build
torch.manual_seed(0); torch.set_num_threads(2)
CH="abcdefghijklmnopqrstuvwxyz0123456789 |"; IX={c:i+1 for i,c in enumerate(CH)}; N=72
def enc(s): v=[IX[c] for c in s[:N] if c in IX]; return v+[0]*(N-len(v))
def same(c,x):
    """keep the length; the padding is explicit so that ONNX Runtime accepts it"""
    t=c.dilation[0]*(c.kernel_size[0]-1); return F.conv1d(F.pad(x,(t//2,t-t//2)),c.weight,c.bias,dilation=c.dilation)
class Net(nn.Module):
    def __init__(s,e=48,h=96):
        super().__init__(); s.emb=nn.Embedding(len(CH)+1,e,padding_idx=0); s.seg=nn.Embedding(2,e)
        s.c1=nn.ModuleList([nn.Conv1d(e,h,k,padding="same") for k in(2,3,5,7)]); s.c2=nn.Conv1d(4*h,2*h,3,padding="same"); s.c3=nn.Conv1d(2*h,2*h,5,padding="same",dilation=2)
        s.d=nn.Dropout(.3); s.f=nn.Sequential(nn.Linear(6*h,192),nn.ReLU(),nn.Dropout(.3),nn.Linear(192,len(LABELS)))
    def forward(s,x):
        leaf=(torch.cumsum((x==len(CH)).long(),1)==0)&(x>0); real=(x>0)
        z=(s.emb(x)+s.seg(leaf.long())).transpose(1,2)
        z=F.relu(torch.cat([same(c,z) for c in s.c1],1)); y=F.relu(same(s.c2,s.d(z))); y=y+F.relu(same(s.c3,s.d(y)))
        def mx(m): return torch.where(m.unsqueeze(1),y,torch.full_like(y,-1e4)).amax(2)
        m=leaf.float().unsqueeze(1); mean=(y*m).sum(2)/m.sum(2).clamp(min=1)
        par=real&~leaf; p=torch.where(par.any(1,keepdim=True),mx(par),torch.zeros_like(mean))
        return s.f(s.d(torch.cat([mx(leaf),mean,p],1)))
def predict(net,paths,bs=512):
    net.eval(); o=[]
    with torch.no_grad():
        for i in range(0,len(paths),bs): o.append(net(torch.tensor([enc(normalize(p)) for p in paths[i:i+bs]])).softmax(1))
    return torch.cat(o)
if __name__=="__main__":
    data,conf=build(int(sys.argv[1])); random.Random(1).shuffle(data); print(len(data),"unique; conflicts",len(conf),conf[:15])
    va,tr=data[:3000],data[3000:]; X=torch.tensor([enc(a) for a,_ in tr]); Y=torch.tensor([LABELS.index(b) for _,b in tr])
    net=Net(); print("params",sum(p.numel() for p in net.parameters())); EP=int(sys.argv[2]); B=128
    opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=.02); sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=EP*(len(tr)//B+1))
    A=[dict(parent="",name=x["field"],label=x["label"]) for x in map(json.loads,open("../eval/dev_test_1.jsonl"))]
    for ep in range(EP):
        net.train(); t=time.time(); pm=torch.randperm(len(X))
        for i in range(0,len(X),B):
            j=pm[i:i+B]; l=F.cross_entropy(net(X[j]),Y[j],label_smoothing=.05); opt.zero_grad(); l.backward(); opt.step(); sch.step()
        net.eval(); 
        with torch.no_grad(): v=(net(torch.tensor([enc(a) for a,_ in va])).argmax(1)==torch.tensor([LABELS.index(b) for _,b in va])).float().mean().item()
        p=[LABELS[i] for i in predict(net,[path(r) for r in A]).argmax(1)]; print(ep,round(l.item(),3),"val",round(v,4),"realA",score(A,p),round(time.time()-t),"s",flush=True)
    torch.save(net.state_dict(),"net.pt")
    print([(path(r),r["label"],q) for r,q in zip(A,p) if q!=r["label"]])
