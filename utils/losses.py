import torch.nn.functional as F

def distillation_loss(student_feat, teacher_feat, logits, labels, alpha):
    ce = F.cross_entropy(logits, labels)
    kd = F.mse_loss(
        F.normalize(student_feat, dim=-1),
        F.normalize(teacher_feat, dim=-1)
    )
    return ce + alpha * kd
