"""PyTorch loss and optimisation objective for PRISM-GNN. Batches first."""
import torch
from torch.nn import functional as F
import math


def objective(out, batch, labels, class_weights, cfg):
    # Calculate in FP32 even during mixed-precision training.
    logits = out["logits"].float()
    target = F.log_softmax(logits, dim=1).gather(1, labels[:, None]).squeeze(1)
    gamma = cfg["training"]["gamma"]
    eps = 1e-8
    # Eq. classification_loss: log(p+eps). Keep Scan exactly cross-entropy.
    logp = torch.logaddexp(target, target.new_tensor(math.log(eps))) if gamma > 0 and cfg["kind"]=="prism" else target
    focal = -class_weights[labels] * (1.0-target.exp()).pow(gamma) * logp
    terms = {"cls":focal.mean()}
    if cfg["kind"] != "prism":
        return terms["cls"],terms
    prm = cfg["model_settings"]
    order = ("aux","pri","assign","graph","smooth","evi","pred")
    if tuple(prm["lambda_order"]) != order or len(prm["lambda"]) != len(order):
        raise ValueError("Need all seven lambda weights in the order of Eq. overall_loss")
    S=out["S"].float()
    A=out["adjacency"].float()
    r=out["region_features"].float()
    ap=out["point_evidence"].float()
    ar=out["region_evidence"].float()
    pl,rl=out["point_logits"].float(),out["region_logits"].float()
    terms["aux"]=F.cross_entropy(pl,labels)+F.cross_entropy(rl,labels)
    if prm["external_prior"]:
        prior=batch["prior"].float()
        row_sum=prior.sum(-1,keepdim=True)
        if (row_sum<=0).any() or (prior<0).any():
            raise ValueError("nonnegative point prior with positive row sum required")
        terms["pri"]=-(prior/row_sum*(S+eps).log()).sum(-1).mean()
    else:
        terms["pri"]=S.new_zeros(())
    entropy = -(S*(S+eps).log()).sum(-1).mean()
    balance = (S.mean(1)-1/S.shape[-1]).square().sum(-1).mean()
    terms["assign"]=entropy+prm["lambda_bal"]*balance
    terms["graph"]=-(A*(A+eps).log()).sum(-1).mean()
    dist2=(r[:,:,None,:]-r[:,None,:,:]).square().sum(-1)
    terms["smooth"]=(A*dist2).sum(-1).mean()
    projected=(S*ap.unsqueeze(-1)).sum(1)/(S.sum(1)+eps)
    projected=projected/(projected.sum(-1,keepdim=True)+eps)
    terms["evi"]=(ar-projected).square().mean()
    teacher=logits.softmax(-1).detach()
    terms["pred"]=sum(0.5*F.kl_div(head.log_softmax(-1),teacher,reduction="batchmean")
                      for head in (pl,rl))
    loss=terms["cls"]+sum(w*terms[name] for name,w in zip(prm["lambda_order"],prm["lambda"]))
    return loss,terms
