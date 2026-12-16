"""Smooth binary classification losses and composite objectives."""

from dataclasses import dataclass
from math import log, pi, sqrt
from typing import Protocol

import numpy as np
from scipy.special import erfcx, expit, log_ndtr


@dataclass(frozen=True)
class WeightedGramCurvature:
    features: object
    weights: np.ndarray

    def matvec(self, vector):
        return self.features.T @ (self.weights * (self.features @ vector))


class SmoothLoss(Protocol):
    def value(self, x): ...
    def grad(self, x): ...
    def hess_vec(self, x, vector): ...
    def curvature_at(self, x): ...


class Penalty(Protocol):
    def value(self, x): ...
    def prox(self, vector, step): ...


def proximal_gradient_mapping(x, gradient, penalty):
    """Return the unit-step proximal-gradient mapping."""
    return x - penalty.prox(x - gradient, step=1.0)


@dataclass(frozen=True)
class LogisticLoss:
    """Mean negative log-likelihood with a logistic link."""

    features: object
    labels: np.ndarray

    def _margin(self, x):
        return self.labels * (self.features @ x)

    def value(self, x):
        return float(np.logaddexp(0.0, -self._margin(x)).mean())

    def grad(self, x):
        sample_gradient = -self.labels * expit(-self._margin(x)) / len(self.labels)
        return self.features.T @ sample_gradient

    def hess_vec(self, x, vector):
        return self.curvature_at(x).matvec(vector)

    def curvature_at(self, x):
        margin = self._margin(x)
        weights = expit(margin) * expit(-margin) / len(self.labels)
        return WeightedGramCurvature(self.features, weights)


@dataclass(frozen=True)
class ProbitLoss:
    """Mean negative log-likelihood with a probit link."""

    features: object
    labels: np.ndarray

    def _margin(self, x):
        return self.labels * (self.features @ x)

    def value(self, x):
        return float(-log_ndtr(self._margin(x)).mean())

    @staticmethod
    def _inverse_mills_ratio(margin):
        """Evaluate phi(margin) / Phi(margin) without a tiny CDF."""
        negative = margin < 0.0
        ratio = np.empty_like(margin, dtype=np.float64)

        ratio[negative] = sqrt(2.0 / pi) / erfcx(-margin[negative] / sqrt(2.0))

        upper = margin[~negative]
        with np.errstate(over="ignore"):
            ratio[~negative] = np.exp(
                -0.5 * upper**2 - 0.5 * log(2.0 * pi) - log_ndtr(upper)
            )

        return ratio

    def grad(self, x):
        ratio = self._inverse_mills_ratio(self._margin(x))
        sample_gradient = -self.labels * ratio / len(self.labels)
        return self.features.T @ sample_gradient

    def hess_vec(self, x, vector):
        return self.curvature_at(x).matvec(vector)

    def curvature_at(self, x):
        margin = self._margin(x)
        ratio = self._inverse_mills_ratio(margin)

        far_left = margin < -64.0
        weights = np.empty_like(margin, dtype=np.float64)

        weights[~far_left] = ratio[~far_left] * (margin[~far_left] + ratio[~far_left])

        # Differentiating the inverse Mills expansion
        # avoids cancellation when ratio and margin
        # are large and nearly opposite.
        inverse_square = (1.0 / margin[far_left]) ** 2

        weights[far_left] = 1.0 + inverse_square * (
            -1.0
            + inverse_square * (6.0 + inverse_square * (-50.0 + 518.0 * inverse_square))
        )

        return WeightedGramCurvature(self.features, weights / len(self.labels))


@dataclass(frozen=True)
class L1Penalty:
    """L1 regularization and its proximal mapping."""

    weight: float

    def value(self, x):
        return float(self.weight * np.abs(x).sum())

    def prox(self, vector, step):
        return np.sign(vector) * np.maximum(np.abs(vector) - step * self.weight, 0.0)


@dataclass(frozen=True)
class CompositeProblem:
    loss: SmoothLoss
    penalty: Penalty

    def value(self, x):
        return self.loss.value(x) + self.penalty.value(x)

    def residual(self, x, gradient=None):
        """Return the Euclidean norm of the mapping in Eq. (4)."""
        if gradient is None:
            gradient = self.loss.grad(x)

        return float(
            np.linalg.norm(proximal_gradient_mapping(x, gradient, self.penalty))
        )
