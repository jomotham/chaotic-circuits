import numpy as np
from numpy.typing import ArrayLike


def logistic_map(x: ArrayLike, alpha1: ArrayLike, alpha2: ArrayLike) -> np.ndarray:
    """One step of the logistic map: alpha1*x - alpha2*x**2."""
    x, alpha1, alpha2 = (np.asarray(v) for v in (x, alpha1, alpha2))
    return alpha1 * x - alpha2 * x**2


def logistic_simulation(
    alpha1: ArrayLike,
    alpha2: ArrayLike,
    ngens: int,
    x0: ArrayLike,
) -> np.ndarray:
    """Iterate the logistic map for `ngens` generations from `x0`.

    Scalar alphas give shape (ngens,).

    Arrays of alphas are run together, giving shape (ngens, len(alpha1)).
    Row n is generation n for every alpha
    """
    a1, a2 = np.broadcast_arrays(np.asarray(alpha1), np.asarray(alpha2))
    output = np.empty((ngens, *a1.shape))
    output[0] = x0
    for n in range(ngens - 1):
        output[n + 1] = logistic_map(output[n], a1, a2)
    return output


def settled_logistic_pops(
    alpha1: ArrayLike,
    alpha2: ArrayLike,
    ngens: int,
    nkeep: int,
    x0: ArrayLike,
) -> np.ndarray:
    """The last `nkeep` of `ngens` generations.

    Arrays of alphas give shape (nkeep, len(alpha1)).
    """
    return logistic_simulation(alpha1, alpha2, ngens, x0)[-nkeep:]


def prey_map(
    x: ArrayLike, y: ArrayLike, a1: ArrayLike, a2: ArrayLike, b: ArrayLike
) -> np.ndarray:
    """One step of the prey population: a1*x - a2*x**2 - b*x*y."""
    x, y, a1, a2, b = (np.asarray(v) for v in (x, y, a1, a2, b))
    return a1 * x - a2 * x**2 - b * x * y


def predator_map(x: ArrayLike, y: ArrayLike, c: ArrayLike, d: ArrayLike) -> np.ndarray:
    """One step of the predator population: -c*y + d*x*y."""
    x, y, c, d = (np.asarray(v) for v in (x, y, c, d))
    return -c * y + d * x * y


def pred_prey_simulation(
    a1: ArrayLike,
    a2: ArrayLike,
    b: ArrayLike,
    c: ArrayLike,
    d: ArrayLike,
    ngens: int,
    x0: tuple[ArrayLike, ArrayLike],
) -> np.ndarray:
    """Iterate the predator-prey map for `ngens` generations from `x0` = (prey, pred).

    Scalar parameters give shape (2, ngens): row 0 is prey, row 1 is predator.

    Arrays of parameters are run together, giving shape (2, ngens, len(d)).
    output[:, n] is generation n for every parameter set.
    """
    a1, a2, b, c, d = np.broadcast_arrays(*(np.asarray(v) for v in (a1, a2, b, c, d)))
    output = np.empty((2, ngens, *d.shape))
    output[0, 0], output[1, 0] = x0
    for n in range(ngens - 1):
        x, y = output[:, n]
        output[0, n + 1] = prey_map(x, y, a1, a2, b)
        output[1, n + 1] = predator_map(x, y, c, d)
    return output


def settled_predprey_pops(
    a1: ArrayLike,
    a2: ArrayLike,
    b: ArrayLike,
    c: ArrayLike,
    d: ArrayLike,
    ngens: int,
    nkeep: int,
    x0: tuple[ArrayLike, ArrayLike],
) -> np.ndarray:
    """The last `nkeep` of `ngens` generations.

    Arrays of parameters give shape (2, nkeep, len(d)): prey, then predator.
    """
    return pred_prey_simulation(a1, a2, b, c, d, ngens, x0)[:, -nkeep:]
