"""Class memory on a frozen image encoder: a class-agnostic detector finds the boxes, this memory names them.

Memory     per class the mean and the number of its unit crop features and up to K weighted rays (k-means centres); one pooled
           within-class scatter. When a class returns, means and scatter are merged and old and new rays are clustered again.
Readout    mean   shrunk LDA on the class means
           cones  the same discriminant with each ray in turn as the mean, maximum over the rays of a class
           fused  sum of both after standardising each over the classes
"""
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import KMeans

from utils.toolkit import DEVICE

SHRINKAGE = .3


class CropEncoder:
    def __init__(self, name, padding):
        self.net, self.padding = timm.create_model(name, pretrained=True, num_classes=0).to(DEVICE).eval(), padding
        self.dim = self.net.num_features

    @torch.no_grad()
    def __call__(self, items):
        """features of every box of [(path, boxes (n, 4) relative)], in order"""
        out, batch = [], []

        def flush():
            if batch:
                out.append(self.net((torch.stack(batch).to(DEVICE) - .5) / .5).double().cpu())
                batch.clear()
        for path, boxes in items:
            if not len(boxes):
                continue
            with Image.open(path) as im:
                im = im.convert('RGB')
            W, H = im.size
            for x1, y1, x2, y2 in boxes:
                dx, dy = self.padding * (x2 - x1), self.padding * (y2 - y1)
                x1, y1, x2, y2 = max(0, x1 - dx), max(0, y1 - dy), min(1, x2 + dx), min(1, y2 + dy)
                left, top = int(x1 * W), int(y1 * H)
                crop = im.crop((left, top, max(int(x2 * W), left + 2), max(int(y2 * H), top + 2))).resize((224, 224))
                batch.append(torch.from_numpy(np.array(crop)).permute(2, 0, 1).float() / 255)
                if len(batch) == 128:
                    flush()
        flush()
        return torch.cat(out) if out else torch.zeros(0, self.dim, dtype=torch.double)


def weighted_rays(x, weight, k):
    k = min(k, len(x))
    if k <= 1:
        return (x * weight[:, None]).sum(0, keepdims=True) / weight.sum(), np.array([weight.sum()])
    km = KMeans(k, n_init=4, random_state=0).fit(x, sample_weight=weight)
    return km.cluster_centers_, np.bincount(km.labels_, weights=weight, minlength=k)


class CropMemory:
    def __init__(self, dim, n_rays):
        self.k, self.means, self.counts, self.rays, self.weights = n_rays, {}, {}, {}, {}
        self.scatter = torch.zeros(dim, dim, dtype=torch.double)

    def write(self, features, labels):
        x = F.normalize(features.double(), dim=1)
        for c in np.unique(labels).tolist():
            z = x[torch.from_numpy(labels == c)]
            mean, n = z.mean(0), len(z)
            rays, weight = weighted_rays(z.numpy(), np.ones(n), self.k)
            self.scatter += (z - mean).T @ (z - mean)
            if c in self.means:
                m0, n0 = self.means[c], self.counts[c]
                self.scatter += n0 * n / (n0 + n) * torch.outer(mean - m0, mean - m0)
                mean, n = (n0 * m0 + n * mean) / (n0 + n), n0 + n
                rays, weight = weighted_rays(np.r_[self.rays[c], rays], np.r_[self.weights[c], weight], self.k)
            self.means[c], self.counts[c], self.rays[c], self.weights[c] = mean, n, rays, weight

    def probabilities(self, features, classes):
        """{readout: (n, classes)}"""
        q = F.normalize(features.double(), dim=1)
        S = self.scatter / sum(self.counts[c] for c in classes)
        P = torch.linalg.inv((1 - SHRINKAGE) * S + SHRINKAGE * S.trace() / len(S) * torch.eye(len(S), dtype=S.dtype))

        def discriminant(m):
            w = m @ P
            return q @ w.T - .5 * (w * m).sum(1)

        def standardised(s):
            return (s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True, correction=0) + 1e-9)
        mean = discriminant(torch.stack([self.means[c] for c in classes]))
        cones = torch.stack([discriminant(torch.from_numpy(self.rays[c])).max(1).values for c in classes], 1)
        return {k: torch.softmax(s, 1).numpy() for k, s in (('mean', mean), ('cones', cones), ('fused', standardised(mean) + standardised(cones)))}


def name_boxes(boxes, probabilities, classes, top=3):
    """class-agnostic detections -> detections of the `top` most probable classes, score = box score x class probability"""
    out, j = [], 0
    for b in boxes:
        rows = []
        for r in b:
            p = probabilities[j]
            rows += [[classes[c], *r[1:5], r[5] * p[c]] for c in np.argsort(-p)[:top]]
            j += 1
        out.append(np.array(rows).reshape(-1, 6))
    return out
