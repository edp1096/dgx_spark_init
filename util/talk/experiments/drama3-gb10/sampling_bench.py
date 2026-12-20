import os, statistics, torch
from sglang_omni.models.fishaudio_drama3 import sampling as s,sampling_kernels as sk
os.environ['DRAMA3_SM121_SAMPLING']='1'
assert sk.triton_sampling_unsupported_reason(torch.device('cuda'),4096,4097) is None
torch.manual_seed(42)
stream=torch.cuda.Stream()
with torch.cuda.stream(stream):
    N=1
    temp=torch.ones(N,device='cuda')
    k=torch.ones(N,dtype=torch.long,device='cuda')
    p=temp*.9
    logits=torch.randn(N,4097,dtype=torch.bfloat16,device='cuda')
    codes=torch.randn(9,N,4096,dtype=torch.bfloat16,device='cuda')
    candidates=torch.tensor([248046]+list(range(248099,252195)),device='cuda')
    prev=torch.full((N,16),-1,dtype=torch.long,device='cuda')
    sampler=sk.CodebookSampler(step=torch.zeros((),dtype=torch.long,device='cuda'),seed=42)
    out=torch.empty((N,11),dtype=torch.long,device='cuda')
    label=torch.empty(N,dtype=torch.bool,device='cuda')
    def draw(fused):
        if fused:
            sampler.step.add_(1)
            sk.sample_semantic_candidates(logits,candidates,prev,temp,k,p,248099,4096,sampler,minimum_temperature=s.MINIMUM_TEMPERATURE,ras_temperature=s.RAS_TEMPERATURE,ras_top_k=s.RAS_TOP_K,ras_top_p=s.RAS_TOP_P,main_tokens_out=out[:,0],codebook_zero_out=out[:,1],label_is_semantic_out=label,semantic_end_id=252194)
            for i in range(9):
                sk.sample_codebook_head(codes[i],temp,k,p,sampler,sk.FIRST_CODEBOOK_HEAD_STREAM+i,s.MINIMUM_TEMPERATURE,top_k_limit=30,out=out[:,2+i])
        else:
            main,c0=s.sample_semantic_with_ras(logits,candidates,prev,temp,k,p,248099,4096,None)
            out[:,0].copy_(main)
            out[:,1].copy_(c0)
            label.copy_((main>=248099)&(main<=252194))
            cap=k.clamp(max=30)
            for i in range(9):out[:,2+i].copy_(s.sample_top_k_top_p(codes[i],temp,cap,p,None,sk.FIRST_CODEBOOK_HEAD_STREAM+i))
        return out
    for i in range(100):
        logits.normal_();codes.normal_()
        ref=draw(False).clone()
        expected=label.clone()
        assert torch.equal(draw(True),ref) and torch.equal(expected,label)
    print('greedy OK')
    k.fill_(2**31-1)
    for fused in (False,True):
        for _ in range(8):draw(fused)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):draw(fused)
        events=[]
        for _ in range(101):
            e=torch.cuda.Event(enable_timing=True)
            e.record()
            events.append(e)
            for _ in range(20):g.replay()
        stream.synchronize()
        us=[a.elapsed_time(b)*50 for a,b in zip(events,events[1:])]
        print('standalone sampling us/frame',fused,min(us),statistics.median(us),statistics.mean(us),max(us))
