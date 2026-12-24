import torch,json,numpy as np,random; from core import *; from train import Net,enc,predict,CH,N
net=Net(); net.load_state_dict(torch.load("net.pt")); net.eval()
class W(torch.nn.Module):
    def __init__(s): super().__init__(); s.n=net
    def forward(s,x): return torch.softmax(s.n(x),1)
torch.onnx.export(W(),(torch.ones(2,N,dtype=torch.long),),"model.onnx",input_names=["chars"],output_names=["probabilities"],dynamic_axes={"chars":{0:"batch"},"probabilities":{0:"batch"}},opset_version=17,dynamo=False)

from safetensors.torch import save_file; save_file(net.state_dict(),"model.safetensors")
json.dump(dict(model_type="char-cnn-field-labeller",labels=LABELS,alphabet=CH,max_length=N,padding_id=0,first_character_id=1,input="chars",output="probabilities"),open("config.json","w"),indent=1)
