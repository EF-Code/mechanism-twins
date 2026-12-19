"""Toy check only: a Country logit-margin objective with explicit isolation cost."""
import torch
import torch.nn.functional as F

def top_competitor_margin(logits,target):
    if logits.ndim!=2 or target.ndim!=1 or len(logits)!=len(target) or logits.shape[1]<2:
        raise ValueError("Expected [cases,vocab] logits and [cases] target IDs")
    target=target.to(logits.device)
    if not ((0<=target)&(target<logits.shape[1])).all():
        raise ValueError('Target IDs must exclude padding and lie in vocabulary')
    whole=logits.float()
    selected=whole.gather(-1,target[:,None]).squeeze(-1)
    competitors=whole.masked_fill(F.one_hot(target,num_classes=whole.shape[1]).bool(),-torch.inf)
    return selected-competitors.max(-1).values

def cause_loss(logits,target,required_margin=0.25,temperature=1.0):
    if temperature<=0:raise ValueError("Positive temperature required")
    residual=(required_margin-top_competitor_margin(logits,target))/temperature
    return (F.softplus(residual)*temperature).mean()

def isolation_cost(edited,original,base_target,tolerance=0.25):
    if tolerance<0:raise ValueError("Nonnegative allowed margin drop required")
    reference=top_competitor_margin(original.detach(),base_target)
    margin=top_competitor_margin(edited,base_target)
    return F.relu(reference-tolerance-margin).square().mean()

def main():
    torch.manual_seed(585)
    cause=torch.tensor([[4.,1.,0.]],requires_grad=True)
    isolate=torch.tensor([[1.2,2.,0.]],requires_grad=True)
    native=torch.tensor([[3.,1.,0.]],requires_grad=True)
    source_id=torch.tensor([1]); recipient_id=torch.tensor([0])
    before_c=float(top_competitor_margin(cause.detach(),source_id))
    before_i=float(top_competitor_margin(isolate.detach(),recipient_id))
    # Explicit competing work: maximize donor success, don't harm recipient margin.
    c=cause_loss(cause,source_id)
    g,=torch.autograd.grad(c,cause,retain_graph=True)
    assert g[0,1]<0 and g[0,0]>0 and g[0,2]==0
    i=isolation_cost(isolate,native,recipient_id)
    g,ng=torch.autograd.grad(i,(isolate,native),allow_unused=True)
    assert g[0,0]<0 and g[0,1]>0 and g[0,2]==0 and ng is None
    near=torch.tensor([[2.95,1.,0.]],requires_grad=True)
    safe=isolation_cost(near,native,recipient_id)
    safe_g,=torch.autograd.grad(safe,near)
    assert float(safe.detach())==0 and torch.count_nonzero(safe_g)==0
    opt=torch.optim.SGD([cause,isolate],lr=.25)
    for _ in range(16):
        opt.zero_grad()
        (cause_loss(cause,source_id)+isolation_cost(isolate,native,recipient_id)).backward()
        opt.step()
    c_after=float(top_competitor_margin(cause.detach(),source_id))
    i_after=float(top_competitor_margin(isolate.detach(),recipient_id))
    assert c_after>0 and i_after>0
    assert cause.detach().argmax().item()==source_id.item()
    assert isolate.detach().argmax().item()==recipient_id.item()
    # Unselected padding cannot silently label an arbitrary token.
    try: top_competitor_margin(cause,torch.tensor([-100]))
    except ValueError: pass
    else: raise AssertionError('Padding was not rejected')
    print(f'Toy only: target margin {before_c:.3f} -> {c_after:.3f}; isolated label {before_i:.3f} -> {i_after:.3f}; gradients, detached no-op and zero safe-region penalty verified.')
if __name__=='__main__':main()
