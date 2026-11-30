"""Training objectives of the five compared methods.

KD terms follow Hinton et al. (2015): KL(teacher_T || student_T) * T^2, where the cached teacher
probabilities are re-tempered as softmax(log p / T). alpha and T follow the cosine schedule in
`distillation_schedule`.

    ce           CE(x, y)
    kd_original  CE(x, y) + alpha * KD(x)
    cda_ce       mean over originals and variants of CE(x, y)
    cda_kd       mean over originals and variants of [CE(x, y) + alpha * KD(x)]
    esd          CE(x, y) + alpha * mean_pairs[ w * 0.5 * (KD(x) + KD(x~)) ],   w = 1 + gamma * JSD(x, x~)
"""
import math

import torch.nn.functional as F

EPS = 1e-8


def kd_per_example(student_logits, teacher_probs, temperature):
    """KL(teacher_T || student_T) per example (without the T^2 factor)."""
    student_log = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_t = F.softmax(teacher_probs.clamp_min(EPS).log() / temperature, dim=-1)
    return F.kl_div(student_log, teacher_t, reduction="none").sum(dim=-1)


def ce_loss(logits, labels):
    return F.cross_entropy(logits.float(), labels)


def kd_original_loss(logits, labels, teacher, alpha, temperature):
    logits, teacher = logits.float(), teacher.float()
    teacher = teacher / teacher.sum(dim=-1, keepdim=True)
    kd = kd_per_example(logits, teacher, temperature).mean() * temperature ** 2
    return F.cross_entropy(logits, labels) + alpha * kd


def cda_ce_loss(logits, labels):
    return F.cross_entropy(logits.float(), labels, reduction="none").mean()


def cda_kd_loss(logits, labels, teacher, alpha, temperature):
    logits, teacher = logits.float(), teacher.float()
    teacher = teacher / teacher.sum(dim=-1, keepdim=True)
    ce = F.cross_entropy(logits, labels, reduction="none")
    kd = kd_per_example(logits, teacher, temperature) * temperature ** 2
    return (ce + alpha * kd).mean()


def esd_loss(original_logits, variant_logits, labels, teacher, teacher_variant, jsd,
             alpha, temperature, gamma):
    """Pairwise distillation over (original, variant) pairs, weighted by the teacher's JSD."""
    original_logits, variant_logits = original_logits.float(), variant_logits.float()
    ce = F.cross_entropy(original_logits, labels)
    pairwise_kd = 0.5 * (kd_per_example(original_logits, teacher.float(), temperature)
                         + kd_per_example(variant_logits, teacher_variant.float(), temperature))
    weights = 1.0 + gamma * jsd.float()
    esd = (weights * pairwise_kd * temperature ** 2).mean()
    return ce + alpha * esd


def distillation_schedule(epoch, total_epochs, alpha_init, temperature_init):
    """Cosine decay of (alpha, T) from (alpha_init, T_init) at the first epoch to (0, 1) at the last."""
    if total_epochs == 1:
        return alpha_init, temperature_init
    factor = 0.5 * (1.0 + math.cos(math.pi * epoch / (total_epochs - 1)))
    return alpha_init * factor, 1.0 + (temperature_init - 1.0) * factor
