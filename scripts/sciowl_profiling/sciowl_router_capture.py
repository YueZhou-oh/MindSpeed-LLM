#!/usr/bin/env python3
"""Optional MoE routing diagnostic for SciOWL PP1/CP1, fixed batches and no token dropping.

Put this file alongside pretrain_gpt.py and use it as the torchrun entry point for
a separate short diagnostic. Set SCIOWL_RUN to a fresh experiment directory and
SCIOWL_ROUTER_START / SCIOWL_ROUTER_END to 1-based inclusive training iterations.
The normal pretrain_gpt.main() owns training. The measurement adds overhead.
"""
import functools
import json
import os
import sys
from collections import defaultdict
from pathlib import Path


def instrument(entry, root, first=15, last=19):
    import torch
    if not 1 <= first <= last:
        raise ValueError("Set an inclusive 1-based router capture window")
    original=entry.forward_step
    state={"step":None, "count":0, "written":False}
    sums={}
    calls=defaultdict(int)
    handles=[]

    def attach(model, experts, topk):
        def count(module,inputs,output):
            if not state.get("active"):
                return
            layer=getattr(module,"layer_number",None)
            if layer is None or not isinstance(output,(tuple,list)) or len(output)<2:
                raise RuntimeError("Expected a router layer_number and (probabilities, map or indices)")
            route=output[1].detach()
            if route.dtype==torch.bool and route.shape[-1]==experts:
                v=route.reshape(-1,experts).sum(dim=0,dtype=torch.int32)
            elif route.dtype in (torch.int32,torch.int64) and route.shape[-1]==topk:
                ids=route.reshape(-1).long()
                v=torch.zeros(experts,device=route.device,dtype=torch.int32)
                v.scatter_add_(0,ids,torch.ones_like(ids,dtype=torch.int32))
            else:
                raise RuntimeError("Unsupported router output. Expected a bool map or integer top-k IDs.")
            if layer in sums:
                sums[layer].add_(v)
            else:
                sums[layer]=v
            calls[layer]+=1
        for name,module in model.named_modules():
            if name.split(".")[-1]=="router" or type(module).__name__=="TopKRouter":
                handles.append(module.register_forward_hook(count))
        if not handles:
            raise RuntimeError("Could not locate TopKRouter modules in this model")

    @functools.wraps(original)
    def wrapped(data_iterator,model,*args,**kwargs):
        cfg=entry.get_args()
        step=1+int(cfg.consumed_train_samples)//int(cfg.global_batch_size)
        if not model.training or not first<=step<=last:
            return original(data_iterator,model,*args,**kwargs)
        if cfg.pipeline_model_parallel_size!=1 or getattr(cfg,"context_parallel_size",1)!=1:
            raise RuntimeError("This collector supports PP=CP=1 only")
        dist=torch.distributed
        rank=dist.get_rank()
        world=dist.get_world_size()
        tp=cfg.tensor_model_parallel_size
        mb=cfg.micro_batch_size
        gbs=cfg.global_batch_size
        experts=cfg.num_experts
        topk=cfg.moe_router_topk
        if world%tp or gbs%((world//tp)*mb) or (tp>1 and not cfg.sequence_parallel):
            raise RuntimeError("Require fixed integral microbatches and sequence parallelism for TP > 1")
        micro=gbs//((world//tp)*mb)
        out=Path(root)/"router_counts"
        file=out/f"rank_{rank}.jsonl"
        if not handles:
            out.mkdir(parents=True,exist_ok=True)
            if file.exists():
                raise FileExistsError(f"Use an empty diagnostic directory, found {file}")
            attach(model,experts,topk)
        if state["step"]!=step:
            if state["step"] is not None and state["count"]!=micro:
                raise RuntimeError("Incomplete previous update. Check the batch schedule.")
            state.update(step=step,count=0)
            sums.clear()
            calls.clear()
        # Only the training forward is active. Backward recomputation fires outside this interval.
        state["active"]=True
        try:
            result=original(data_iterator,model,*args,**kwargs)
        finally:
            state["active"]=False
        state["count"]+=1
        if state["count"]>micro:
            raise RuntimeError("Duplicate forward updates. Check consumed_train_samples and the batch schedule.")
        if state["count"]==micro:
            if not sums or len(sums)!=len(handles) or any(n!=micro for n in calls.values()):
                raise RuntimeError("Router invocation count mismatch. No layer histogram can be trusted.")
            layers=sorted(sums)
            hist=torch.stack([sums[k] for k in layers]).cpu().tolist()
            expected=gbs*cfg.seq_length*topk
            if any(sum(v)*world!=expected for v in hist):
                raise RuntimeError("Unexpected assignment count. Check replicated TP routing, dropped tokens or padding.")
            record=dict(rank=rank,world=world,step=step,experts=experts,topk=topk,gbs=gbs,
                        seq=cfg.seq_length,tp=tp,mbs=mb,layers=dict(zip(layers,hist)))
            with file.open("a" if state["written"] else "x",encoding="utf-8") as f:
                f.write(json.dumps(record,separators=(",",":"))+"\n")
            state["written"]=True
            if rank==0:
                print(f"Saved router counts for training iteration {step} in {out}",flush=True)
            if step==last:
                for h in handles:
                    h.remove()
        return result
    entry.forward_step=wrapped


if __name__=="__main__":
    if not os.environ.get("SCIOWL_RUN"):
        sys.exit("Set SCIOWL_RUN to the directory for this diagnostic before torchrun.")
    import pretrain_gpt
    instrument(pretrain_gpt,os.environ["SCIOWL_RUN"],int(os.getenv("SCIOWL_ROUTER_START","15")),
               int(os.getenv("SCIOWL_ROUTER_END","19")))
    pretrain_gpt.main()
