"""Cone memory of the old classes, in the box-head feature space (fc7, 1024-d).

A class is written once, after the task that teaches it, from that task's images:
  rays       K unit rays (k-means centres of its unit features); the class is the set of their non-negative combinations
  radius     95th percentile of the cone distance of its own features
  replay     K unit rays, and the mean and standard deviation of the feature norm, for feature replay
No image and no feature of a single object is kept.
"""
import math

import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

from utils.toolkit import DEVICE

LAMBDA = .01   # ridge term of the non-negative least squares


def cone_distance(rays, q, iters=40):
    """rays (C, K, d), q (n, d), all unit -> (n, C) squared distance to each cone, min_{a >= 0} |q - a R|^2 + lambda |a|^2 (FISTA)"""
    gram = rays @ rays.transpose(1, 2)
    A = gram + LAMBDA * torch.eye(rays.shape[1], device=rays.device)
    b = rays @ q.T
    step = 1 / torch.linalg.eigvalsh(A)[:, -1].view(-1, 1, 1)
    a = torch.zeros_like(b)
    y, t = a, 1.
    for _ in range(iters):
        a2 = (y - step * (A @ y - b)).clamp_min(0)
        t2 = (1 + math.sqrt(1 + 4 * t * t)) / 2
        y = a2 + (t - 1) / t2 * (a2 - a)
        a, t = a2, t2
    return (1 - 2 * (a * b).sum(1) + (a * (gram @ a)).sum(1) + LAMBDA * a.pow(2).sum(1)).T


def batched(f, x, size=8192):
    return torch.cat([f(x[k:k + size].to(DEVICE)).cpu() for k in range(0, len(x), size)])


def kmeans_rays(u, k):
    """k unit rays from unit features u; a class with fewer than k objects repeats its first ray"""
    n = min(k, len(u))
    centres = u.mean(0, keepdim=True) if n == 1 else torch.from_numpy(KMeans(n, n_init=2, random_state=0).fit(u.numpy()).cluster_centers_).float()
    centres = F.normalize(centres, dim=1)
    return torch.cat([centres, centres[:1].expand(k - n, -1)])


def spherical_rays(u, k, generator):
    """k unit rays by spherical k-means (cosine assignment)"""
    n = min(k, len(u))
    c = u[torch.randperm(len(u), generator=generator)[:n]].clone()
    for _ in range(20):
        a = (u @ c.T).argmax(1)
        for q in range(n):
            if (a == q).any():
                c[q] = F.normalize(u[a == q].mean(0), dim=0)
    return torch.cat([c, c[torch.randint(0, n, (k - n,), generator=generator)]]) if n < k else c


class ConeMemory:
    def __init__(self, n_rays):
        self.k, self.generator = n_rays, torch.Generator().manual_seed(0)
        self.rays, self.radius, self.replay_rays, self.norms = [], [], [], []

    def __len__(self):
        return len(self.rays)

    def write(self, features, labels, classes):
        """adds the classes just learned, in order"""
        for c in classes:
            x = features[labels == c].float()
            if len(x) < 2:
                x = (x if len(x) else features.float().mean(0, keepdim=True)).repeat(2, 1)
            u = F.normalize(x, dim=1)
            subset = u[torch.randperm(len(u), generator=torch.Generator().manual_seed(0))[:20000]]
            rays = kmeans_rays(subset, self.k)
            distance = batched(lambda q: cone_distance(rays[None].to(DEVICE), q)[:, 0], u)
            self.rays.append(rays)
            self.radius.append(float(torch.quantile(distance, .95)))
            self.replay_rays.append(spherical_rays(u, self.k, self.generator))
            norm = x.norm(dim=1)
            self.norms.append([float(norm.mean()), float(norm.std())])

    def inside(self, features):
        """(n, C) bool: the feature lies within the radius of the cone of class c"""
        rays, radius = torch.stack(self.rays).to(DEVICE), torch.tensor(self.radius)
        return batched(lambda q: cone_distance(rays, q), F.normalize(features.float(), dim=1)) <= radius[None]

    def sampler(self, weights=None):
        """n -> (synthetic old-class features, detector labels): Dirichlet mixtures of the rays, scaled by a sampled norm.
        weights: probability of every old class; None = uniform"""
        g = torch.Generator().manual_seed(0)
        rays, norms, C = torch.stack(self.replay_rays), torch.tensor(self.norms), len(self)
        dirichlet = torch.distributions.Dirichlet(torch.full((self.k,), .5))

        def sample(n):
            c = torch.randint(0, C, (n,), generator=g) if weights is None else torch.multinomial(weights, n, replacement=True, generator=g)
            w = dirichlet.sample((n,))
            z = F.normalize(torch.einsum('nk,nkd->nd', w, rays[c]), dim=1)
            return z * (norms[c, 0] + norms[c, 1] * torch.randn(n, generator=g)).clamp(min=1e-3)[:, None], c + 1
        return sample
