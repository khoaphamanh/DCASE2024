"""Cosine-softmax classification losses: ArcFace and AdaCos."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

EPS = 1e-7  # keeps acos away from +-1


class CosineLoss(nn.Module):
    """Base class for losses on the cosine between embeddings and class weights.

    Subclasses implement :meth:`logits`.

    Args:
        num_classes (int): Number of attribute classes.
        emb_size (int): Embedding size.
        class_weights (torch.Tensor, optional): Class weights for the cross entropy.
    """

    def __init__(self, num_classes, emb_size, class_weights=None):
        super().__init__()
        self.num_classes = num_classes
        self.emb_size = emb_size
        self.w = nn.Parameter(torch.randn(num_classes, emb_size))
        self.register_buffer("class_weights", class_weights, persistent=False)

    def logits(self, embedding, y_true=None):
        """Return the scaled logits, shape ``(B, num_classes)``."""
        raise NotImplementedError

    def forward(self, embedding, y_true):
        """Return the cross entropy of the logits.

        Args:
            embedding (torch.Tensor): Embeddings, shape ``(B, emb_size)``.
            y_true (torch.Tensor): Training class labels, shape ``(B,)``.
        """
        logits = self.logits(embedding, y_true)
        return F.cross_entropy(logits, y_true, weight=self.class_weights)

    def cosine_logits(self, embedding):
        """Return the cosine between each embedding and each class weight, shape ``(B, num_classes)``."""
        return F.linear(F.normalize(embedding), F.normalize(self.w))

    def onehot_true_label(self, y_true):
        """One-hot encode ``y_true``.

        Labels that are not training classes (test-only attributes) are
        replaced by random classes so the encoding stays valid.

        Args:
            y_true (torch.Tensor): Class labels, shape ``(B,)``.

        Returns:
            torch.Tensor: Float one-hot matrix, shape ``(B, num_classes)``.
        """
        y_true = y_true.clone()
        unseen = y_true >= self.num_classes
        y_true[unseen] = torch.randint(0, self.num_classes, (int(unseen.sum()),)).to(y_true.device)
        return F.one_hot(y_true, self.num_classes).float()

    @torch.no_grad()
    def pred_labels(self, embedding, y_true=None):
        """Return the predicted class (argmax of the logits) of each embedding.

        Args:
            embedding (torch.Tensor | np.ndarray): Embeddings, shape ``(B, emb_size)``.
            y_true (torch.Tensor, optional): True labels, needed by losses whose
                logits depend on them (ArcFace).

        Returns:
            torch.Tensor: Predicted labels, shape ``(B,)``.
        """
        if isinstance(embedding, np.ndarray):
            embedding = torch.as_tensor(embedding, dtype=torch.float32, device=self.w.device)
        return self.logits(embedding, y_true).argmax(dim=1)


class ArcFaceLoss(CosineLoss):
    """ArcFace loss with an additive angular margin (Deng et al., 2019).

    Args:
        num_classes (int): Number of attribute classes.
        emb_size (int): Embedding size.
        margin (float): Angular margin added to the true class, in radians.
        scale (float): Logit scale.
        class_weights (torch.Tensor, optional): Class weights for the cross entropy.
    """

    def __init__(self, num_classes, emb_size, margin=0.5, scale=64, class_weights=None):
        super().__init__(num_classes, emb_size, class_weights)
        self.margin = margin
        self.scale = scale

    def logits(self, embedding, y_true=None):
        """Return ``scale * cos(theta)`` with ``cos(theta + margin)`` for the true class."""
        cosine = self.cosine_logits(embedding)
        onehot = self.onehot_true_label(y_true)

        cosine_target = cosine[onehot == 1]
        angle_target = torch.acos(torch.clamp(cosine_target, -1 + EPS, 1 - EPS))
        cosine_phi = torch.cos(angle_target + self.margin)

        return self.scale * (cosine + onehot * (cosine_phi - cosine_target).unsqueeze(1))


class AdaCosLoss(CosineLoss):
    """AdaCos loss with an adaptive logit scale (Zhang et al., 2019).

    The scale starts at ``sqrt(2) * log(num_classes - 1)`` and is updated from
    every training batch; it is not trained by the optimizer.

    Args:
        num_classes (int): Number of attribute classes.
        emb_size (int): Embedding size.
        class_weights (torch.Tensor, optional): Class weights for the cross entropy.
    """

    def __init__(self, num_classes, emb_size, class_weights=None):
        super().__init__(num_classes, emb_size, class_weights)
        scale = torch.sqrt(torch.tensor(2.0)) * torch.log(torch.tensor(num_classes - 1))
        self.register_buffer("scale", scale)

    def logits(self, embedding, y_true=None):
        """Return ``scale * cos(theta)``; in training mode the scale is updated first."""
        cosine = self.cosine_logits(embedding)
        if self.training:
            self.update_scale(cosine, y_true)
        return self.scale * cosine

    @torch.no_grad()
    def update_scale(self, cosine, y_true):
        """Set the scale from the batch statistics (dynamic AdaCos).

        Args:
            cosine (torch.Tensor): Cosine logits, shape ``(B, num_classes)``.
            y_true (torch.Tensor): Class labels, shape ``(B,)``.
        """
        onehot = self.onehot_true_label(y_true)

        # average sum of exp logits of the non-target classes
        b_avg = torch.where(onehot < 1, torch.exp(self.scale * cosine), torch.zeros_like(cosine))
        b_avg = b_avg.sum() / y_true.shape[0]

        # median angle to the target class, capped at pi / 4
        angle = torch.acos(torch.clamp(cosine, -1 + EPS, 1 - EPS))
        angle_median = torch.median(angle[onehot == 1]).clamp(max=torch.pi / 4)

        self.scale = torch.log(b_avg) / torch.cos(angle_median)
