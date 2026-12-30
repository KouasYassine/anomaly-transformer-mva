import torch
import torch.nn.functional as F


def symmetric_kl(P, S, eps=1e-4):
    log_ratio = torch.log(P + eps) - torch.log(S + eps)
    divergence = (P - S) * log_ratio
    return divergence.sum(dim=-1)


def association_discrepancy(series, priors, detach=None):
    discrepancies = []

    for S, P in zip(series, priors):
        if detach == "series":
            S = S.detach()
        elif detach == "prior":
            P = P.detach()

        # Shape: (B, H, T)
        discrepancy = symmetric_kl(P, S)

        # Average over attention heads
        # Shape: (B, T)
        discrepancy = discrepancy.mean(dim=1)
        discrepancies.append(discrepancy)

    # Shape: (L, B, T)
    discrepancies = torch.stack(discrepancies, dim=0)

    # Average over encoder layers
    # Shape: (B, T)
    return discrepancies.mean(dim=0)


def minimax_loss(x, x_hat, series, priors, lam=3.0):
    # Reconstruction loss
    rec_loss = F.mse_loss(x_hat, x)

    # Minimize phase
    # P learns to approximate S
    prior_discrepancy = association_discrepancy(
        series,
        priors,
        detach="series"
    ).mean()

    loss_min = rec_loss + lam * prior_discrepancy

    # Maximize phase
    # S learns to move away from P
    series_discrepancy = association_discrepancy(
        series,
        priors,
        detach="prior"
    ).mean()

    loss_max = rec_loss - lam * series_discrepancy

    # Combined objective
    total_loss = loss_min + loss_max

    # Metrics for monitoring training
    metrics = {
        "mse": rec_loss.detach(),
        "discrepancy": prior_discrepancy.detach(),
        "loss_min": loss_min.detach(),
        "loss_max": loss_max.detach()
    }

    return total_loss, metrics



@torch.no_grad()
def anomaly_score(x, x_hat, series, priors):

    reconstruction_error = (
        (x - x_hat).square().mean(dim=-1)
    )

    discrepancy = association_discrepancy(
        series,
        priors
    )

    weights = torch.softmax(
        -discrepancy,
        dim=-1
    )

    scores = weights * reconstruction_error

    return scores