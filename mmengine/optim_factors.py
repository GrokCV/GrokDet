"""Multipliers shared by chainable parameter schedulers."""


def constant_factor(step, last, factor):
    if step == 0:
        return factor
    if step == last:
        return 1.0 / factor
    return 1.0


def milestone_factor(step, milestones, gamma):
    return gamma ** milestones[step]
