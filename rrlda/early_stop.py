"""Validation-only checkpoint selection. Patience counts validation events."""
import math


class EarlyStopping:
    def __init__(self, mode, patience, min_delta):
        assert mode in ('min', 'max') and patience > 0 and min_delta >= 0
        self.mode, self.patience, self.min_delta = mode, patience, min_delta
        self.best = math.inf if mode == 'min' else -math.inf
        self.best_step = None
        self.bad_checks = 0

    def observe(self, value, step):
        if not math.isfinite(value):
            raise FloatingPointError('Nonfinite validation metric')
        improved = (value < self.best - self.min_delta if self.mode == 'min'
                    else value > self.best + self.min_delta)
        if improved:
            self.best, self.best_step, self.bad_checks = value, step, 0
        else:
            self.bad_checks += 1
        return improved, self.bad_checks >= self.patience

    def record(self, last_step):
        return dict(best_value=self.best, selected_updates=self.best_step,
                    executed_updates=last_step, bad_checks=self.bad_checks,
                    patience=self.patience, min_delta=self.min_delta,
                    stopping_unit='validation events', mode=self.mode)
