"""Helpers shared by the training and the evaluation scripts.

    in_batches      apply a model to a whole split, batch by batch, without gradients
    top_k_accuracy  share of queries whose match is among the first k results
"""

import torch

import config


@torch.no_grad()
def in_batches(model, device, *inputs):
    """Apply `model`, in evaluation mode, to whole tensors and return the output on the CPU.

    inputs: the tensors the model takes (points, or points and image embeddings), one
    row per patch. With several outputs (the two embeddings) a tuple is returned.
    """
    model.eval()
    outputs = [model(*(tensor[start:start + config.BATCH_SIZE].to(device) for tensor in inputs))
               for start in range(0, len(inputs[0]), config.BATCH_SIZE)]
    if isinstance(outputs[0], tuple):
        return tuple(torch.cat(parts).cpu() for parts in zip(*outputs))
    return torch.cat(outputs).cpu()


def top_k_accuracy(queries, gallery, ks=(1, 5, 10)):
    """Return {k: share of queries whose match is among the k most similar gallery rows}.

    Row i of `queries` and row i of `gallery` belong to the same patch; both hold unit
    vectors, so the dot product is the cosine similarity. In the retrieval literature
    this top-k accuracy is called Recall@k.
    """
    similarity = queries @ gallery.T
    rank = (similarity > similarity.diag()[:, None]).sum(dim=1)  # 0 = the match is first
    return {k: (rank < k).float().mean().item() for k in ks}
