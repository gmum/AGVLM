"""The SigLIP objective as the paper states it."""

from __future__ import annotations

import torch
import torch.distributed as dist

from spectre.ssl.losses import SigLIPLoss

__all__ = ["PaperSigLIPLoss"]


class PaperSigLIPLoss(SigLIPLoss):
    """Upstream SigLIP with the paper's per-direction normalisation."""

    def forward(
        self,
        zimg: torch.Tensor,
        ztxt: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        if self.normalize:
            zimg = torch.nn.functional.normalize(zimg, p=2, dim=-1)
            ztxt = torch.nn.functional.normalize(ztxt, p=2, dim=-1)

        if not dist.is_initialized():
            logits = zimg @ ztxt.t()
            logits = logits * torch.exp(self.t) + self.b
            pos_ll, neg_ll = self.slice_loglik(logits, include_pos=True)
            count = zimg.size(0)
            pos_loss = -pos_ll.mean()
            neg_loss = (
                -neg_ll.sum() / (count * (count - 1)) if count > 1 else logits.new_zeros(())
            )
            loss = pos_loss + neg_loss
            if return_details:
                return loss, {
                    "pos_loss": float(pos_loss.detach()),
                    "neg_loss": float(neg_loss.detach()),
                }
            return loss

        world_size = dist.get_world_size()
        rank = dist.get_rank()

        count = torch.tensor(zimg.size(0), device=zimg.device, dtype=torch.float32)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        total = int(count.item())

        pos_sum = torch.zeros((), device=zimg.device, dtype=torch.float32)
        neg_sum = torch.zeros((), device=zimg.device, dtype=torch.float32)
        for source in range(world_size):
            ztxt_rot = ztxt.clone()
            dist.barrier()
            dist.broadcast(ztxt_rot, src=source)

            logits = zimg @ ztxt_rot.t()
            logits = logits * torch.exp(self.t) + self.b
            pos_ll, neg_ll = self.slice_loglik(
                logits, include_pos=source == rank
            )
            pos_sum += pos_ll.float().sum()
            neg_sum += neg_ll.float().sum()

        dist.all_reduce(pos_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(neg_sum, op=dist.ReduceOp.SUM)

        pos_loss = -pos_sum / total
        neg_loss = (
            -neg_sum / (total * (total - 1))
            if total > 1
            else torch.zeros((), device=zimg.device, dtype=torch.float32)
        )
        loss = pos_loss + neg_loss
        if return_details:
            return loss, {
                "pos_loss": float(pos_loss.detach()),
                "neg_loss": float(neg_loss.detach()),
            }
        return loss
