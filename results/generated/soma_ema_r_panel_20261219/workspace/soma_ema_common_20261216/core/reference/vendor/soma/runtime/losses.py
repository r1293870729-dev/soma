from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.distributions import Independent, MultivariateNormal, Normal, kl_divergence
from torch import Tensor

from ..config import ObjectiveConfig
from ..models.networks import SOMAModel
from ..topology.transforms import SymmetryTransform


def reconstruction_loss(observation: Tensor, reconstruction_mean: Tensor, config: ObjectiveConfig) -> Tensor:
    if config.likelihood == "bernoulli":
        per_element = F.binary_cross_entropy_with_logits(reconstruction_mean, observation, reduction="none")
        return _mean_per_sample_sum(per_element)
    if config.likelihood == "gaussian":
        variance = reconstruction_mean.new_full(reconstruction_mean.shape, config.observation_sigma**2)
        per_element = F.gaussian_nll_loss(
            reconstruction_mean,
            observation,
            variance,
            full=True,
            reduction="none",
        )
        return _mean_per_sample_sum(per_element)
    if config.likelihood == "mse":
        scale = 0.5 / max(float(config.observation_sigma) ** 2, 1e-12)
        per_element = scale * (reconstruction_mean - observation).square()
        return _mean_per_sample_sum(per_element)
    raise ValueError(f"Unsupported likelihood: {config.likelihood}")


def _mean_per_sample_sum(per_element_loss: Tensor) -> Tensor:
    return per_element_loss.flatten(start_dim=1).sum(dim=1).mean()


def kl_to_structured_prior(
    common_sample: Tensor,
    common_mean: Tensor,
    common_logvar: Tensor,
    side_mean: Tensor,
    side_logvar: Tensor,
    node_embeddings: Tensor,
    sigma_node: float,
    side_prior_variance: float,
) -> Tensor:
    common_kl = _gaussian_kl_mixture_prior(common_sample, common_mean, common_logvar, node_embeddings, sigma_node)
    side_kl = _gaussian_kl_isotropic_prior(side_mean, side_logvar, side_prior_variance)
    return common_kl + side_kl


def posterior_block_regularization(
    common_mean: Tensor,
    side_mean: Tensor,
    responsibilities: Tensor,
    rho_use: float,
    epsilon: float,
) -> tuple[Tensor, Tensor]:
    centered_common = common_mean - common_mean.mean(dim=0, keepdim=True)
    centered_side = side_mean - side_mean.mean(dim=0, keepdim=True)
    denom = float(max(1, common_mean.shape[0] - 1))
    cov_cc = centered_common.transpose(0, 1) @ centered_common / denom
    cov_rr = centered_side.transpose(0, 1) @ centered_side / denom
    cov_cr = centered_common.transpose(0, 1) @ centered_side / denom
    sep_denominator = (torch.trace(cov_cc) + epsilon) * (torch.trace(cov_rr) + epsilon)
    r_sep = cov_cr.pow(2).sum() / sep_denominator.clamp_min(epsilon)
    mean_responsibility = responsibilities.mean(dim=0)
    k = max(1, int(mean_responsibility.numel()))
    target = float(rho_use) / float(k)
    r_use = (torch.relu(mean_responsibility.new_tensor(target) - mean_responsibility) / max(target, epsilon)).square().mean()
    return r_sep, r_use


def component_disentanglement_loss(
    common_mean: Tensor,
    common_logvar: Tensor,
    common_sample: Tensor,
    side_mean: Tensor,
    side_logvar: Tensor,
    side_sample: Tensor,
    dataset_size: int | None = None,
    clip_value: float | None = None,
) -> Tensor:
    total = torch.zeros((), device=common_mean.device)
    if common_mean.shape[-1] > 0:
        total = total + _total_correlation(common_sample, common_mean, common_logvar, dataset_size)
    if side_mean.shape[-1] > 0:
        total = total + _total_correlation(side_sample, side_mean, side_logvar, dataset_size)
    total = total + _joint_mutual_information(
        common_sample,
        common_mean,
        common_logvar,
        side_sample,
        side_mean,
        side_logvar,
        dataset_size,
    )
    if clip_value is None:
        return torch.nan_to_num(total, nan=0.0, posinf=0.0, neginf=0.0)
    limit = float(clip_value)
    return torch.nan_to_num(total, nan=0.0, posinf=limit, neginf=-limit).clamp(min=-limit, max=limit)


def _gaussian_kl_mixture_prior(
    sample: Tensor,
    mean: Tensor,
    logvar: Tensor,
    node_embeddings: Tensor,
    sigma_node: float,
) -> Tensor:
    variance = logvar.exp()
    log_q = -0.5 * (
        (sample - mean).square() / variance.clamp_min(1e-12)
        + logvar
        + torch.log(sample.new_tensor(2.0 * torch.pi))
    ).sum(dim=-1)
    centered_nodes = node_embeddings - node_embeddings.mean(dim=0, keepdim=True)
    sigma2 = max(float(sigma_node) ** 2, 1e-12)
    squared_distances = (sample[:,None,:] - centered_nodes[None,:,:]).square().sum(-1)
    log_components = -0.5 * (
        squared_distances / sigma2
        + sample.shape[-1] * torch.log(sample.new_tensor(2.0 * torch.pi * sigma2))
    )
    log_prior = torch.logsumexp(log_components, dim=-1) - torch.log(sample.new_tensor(float(centered_nodes.shape[0])))
    return (log_q - log_prior).mean()


def local_geometric_orthogonality(model: SOMAModel, observation: Tensor, config: ObjectiveConfig) -> Tensor:
    batch = observation[: config.jacobian_batch_limit].detach().clone()
    penalties: list[Tensor] = []
    for sample in batch:
        sample = sample.unsqueeze(0).requires_grad_(True)
        _, common_mean, _, side_mean, _ = model.encoder(sample)
        jacobian_c = _jacobian_matrix(common_mean.squeeze(0), sample)
        jacobian_r = _jacobian_matrix(side_mean.squeeze(0), sample)
        cross_gram = jacobian_c @ jacobian_r.transpose(0, 1)
        penalties.append(cross_gram.pow(2).sum())
    if not penalties:
        return observation.new_tensor(0.0)
    return torch.stack(penalties).mean()


def symmetry_loss(model: SOMAModel, observation: Tensor, transforms: list[SymmetryTransform]) -> Tensor:
    if not transforms:
        return observation.new_tensor(0.0)
    penalties: list[Tensor] = []
    base = model(observation)
    for transform in transforms:
        transformed = transform.apply(observation)
        transformed_out = model(transformed)
        common_penalty = (transformed_out.common_mean - base.common_mean).pow(2).sum(dim=-1)
        mapped_side = base.side_mean @ transform.representation.transpose(0, 1)
        side_penalty = (transformed_out.side_mean - mapped_side).pow(2).sum(dim=-1)
        penalties.append(common_penalty.mean() + side_penalty.mean())
    return torch.stack(penalties).mean()


def _gaussian_kl_full_prior(mean: Tensor, logvar: Tensor, covariance: Tensor) -> Tensor:
    covariance = covariance.to(mean.device, mean.dtype)
    posterior = MultivariateNormal(mean, scale_tril=torch.diag_embed(torch.exp(0.5 * logvar)))
    scale_tril = _stable_cholesky(covariance)
    prior = MultivariateNormal(
        torch.zeros(mean.shape[-1], device=mean.device, dtype=mean.dtype),
        scale_tril=scale_tril,
    )
    return kl_divergence(posterior, prior).mean()


def _stable_cholesky(covariance: Tensor) -> Tensor:
    symmetric = 0.5 * (covariance + covariance.transpose(-2, -1))
    symmetric = torch.nan_to_num(symmetric, nan=0.0, posinf=1e6, neginf=-1e6)
    eye = torch.eye(symmetric.shape[-1], device=symmetric.device, dtype=symmetric.dtype)
    scale = symmetric.diagonal().abs().max().clamp_min(1.0)
    jitter = scale * torch.finfo(symmetric.dtype).eps * symmetric.shape[-1] * 16.0
    for multiplier in (1.0, 10.0, 100.0, 1000.0, 10000.0):
        candidate = symmetric + eye * jitter * multiplier
        cholesky, info = torch.linalg.cholesky_ex(candidate)
        if int(info.max().item()) == 0:
            return cholesky
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric.to(torch.float64))
    floor = torch.maximum(
        eigenvalues.abs().max().clamp_min(1.0) * symmetric.shape[-1] * torch.finfo(symmetric.dtype).eps * 16.0,
        eigenvalues.new_tensor(1e-6),
    )
    stabilized = (eigenvectors * eigenvalues.clamp_min(floor).unsqueeze(0)) @ eigenvectors.transpose(-2, -1)
    stabilized = stabilized.to(symmetric.dtype)
    stabilized = 0.5 * (stabilized + stabilized.transpose(-2, -1)) + eye * floor.to(symmetric.dtype)
    return torch.linalg.cholesky(stabilized)


def _gaussian_kl_isotropic_prior(mean: Tensor, logvar: Tensor, variance: float) -> Tensor:
    posterior = Independent(Normal(mean, torch.exp(0.5 * logvar)), 1)
    prior = Independent(
        Normal(
            torch.zeros_like(mean),
            mean.new_full(mean.shape, math.sqrt(variance)),
        ),
        1,
    )
    return kl_divergence(posterior, prior).mean()


def _jacobian_matrix(output: Tensor, input_tensor: Tensor) -> Tensor:
    rows: list[Tensor] = []
    flat_dim = input_tensor[0].numel()
    for component in output:
        grads = torch.autograd.grad(component, input_tensor, retain_graph=True, create_graph=True)[0]
        rows.append(grads.reshape(flat_dim))
    return torch.stack(rows, dim=0)


def _log_density_gaussian(sample: Tensor, mean: Tensor, logvar: Tensor) -> Tensor:
    return -0.5 * (math.log(2.0 * math.pi) + logvar + ((sample - mean).pow(2) / torch.exp(logvar)))


def _matrix_log_density_gaussian(sample: Tensor, mean: Tensor, logvar: Tensor) -> Tensor:
    sample = sample.unsqueeze(1)
    mean = mean.unsqueeze(0)
    logvar = logvar.unsqueeze(0)
    return _log_density_gaussian(sample, mean, logvar)


def _log_importance_weight_matrix(batch_size: int, dataset_size: int, device: torch.device) -> Tensor:
    if batch_size <= 1:
        return torch.zeros((1, 1), device=device)
    # Minibatch-weighted sampling assumes the dataset is larger than the minibatch.
    # Small smoke subsets can violate this, which would make strat_weight <= 0.
    n = max(int(dataset_size), int(batch_size))
    m = batch_size - 1
    strat_weight = (n - m) / (n * m)
    weight_matrix = torch.full((batch_size, batch_size), 1.0 / m, device=device)
    weight_matrix.view(-1)[:: batch_size + 1] = 1.0 / n
    if batch_size > 1:
        weight_matrix[1:, 0] = strat_weight
    return weight_matrix.clamp_min(torch.finfo(weight_matrix.dtype).tiny).log()


def _estimate_log_q(sample: Tensor, mean: Tensor, logvar: Tensor, dataset_size: int | None) -> tuple[Tensor, Tensor]:
    batch_size = sample.shape[0]
    dataset_size = max(int(dataset_size or batch_size), int(batch_size))
    mat_log_qz = _matrix_log_density_gaussian(sample, mean, logvar)
    logiw = _log_importance_weight_matrix(batch_size, dataset_size, sample.device)
    log_qz = torch.logsumexp(logiw + mat_log_qz.sum(dim=-1), dim=1)
    log_prod_qzi = torch.logsumexp(logiw.unsqueeze(-1) + mat_log_qz, dim=1).sum(dim=-1)
    return log_qz, log_prod_qzi


def _total_correlation(sample: Tensor, mean: Tensor, logvar: Tensor, dataset_size: int | None) -> Tensor:
    log_qz, log_prod_qzi = _estimate_log_q(sample, mean, logvar, dataset_size)
    return (log_qz - log_prod_qzi).mean()


def _joint_mutual_information(
    common_sample: Tensor,
    common_mean: Tensor,
    common_logvar: Tensor,
    side_sample: Tensor,
    side_mean: Tensor,
    side_logvar: Tensor,
    dataset_size: int | None,
) -> Tensor:
    joint_sample = torch.cat([common_sample, side_sample], dim=-1)
    joint_mean = torch.cat([common_mean, side_mean], dim=-1)
    joint_logvar = torch.cat([common_logvar, side_logvar], dim=-1)
    log_qcr, _ = _estimate_log_q(joint_sample, joint_mean, joint_logvar, dataset_size)
    log_qc, _ = _estimate_log_q(common_sample, common_mean, common_logvar, dataset_size)
    log_qr, _ = _estimate_log_q(side_sample, side_mean, side_logvar, dataset_size)
    return (log_qcr - log_qc - log_qr).mean()
