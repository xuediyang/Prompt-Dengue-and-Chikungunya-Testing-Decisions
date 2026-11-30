"""Class-balanced, optionally source-weighted, L2 logistic regression."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def weights(y, factors=None):
    y = np.asarray(y, bool)
    factor = np.ones(len(y)) if factors is None else np.asarray(factors, float)
    assert factor.shape == y.shape and np.isfinite(factor).all() and (factor > 0).all()
    result = np.zeros(len(y))
    for m in (y, ~y):
        assert m.any(), "Training group has no examples for one class"
        result[m] = .5*factor[m]/factor[m].sum()
    return result


def fit(xt, yt, xs=None, ys=None, alpha=0., factors=None):
    """Match the original joint LR objective with a weak intercept penalty."""
    penalty = 1e-5
    blocks = [(xt, np.asarray(yt, float), (1-alpha)*weights(yt))]
    if alpha:
        blocks.append((xs, np.asarray(ys, float), alpha*weights(ys, factors)))
    assert np.isclose(sum(w.sum() for x,y,w in blocks), 1)
    # The fit and prediction share the same coefficients, regardless of source.
    def objective(theta):
        b, offset = theta[:-1], theta[-1]
        loss = .5*penalty*(np.dot(b,b) + offset**2/10000)
        grad = penalty*b
        bias_grad = penalty*offset/10000
        for x,y,w in blocks:
            z = x@b + offset
            residual = w*(expit(z)-y)
            loss += np.dot(w, np.logaddexp(0,z)-y*z)
            grad += x.T@residual
            bias_grad += residual.sum()
        return float(loss), np.r_[grad,bias_grad]
    opts = {"maxiter":600,"gtol":1e-6,"ftol":1e-10,"maxls":40}
    result = minimize(objective, np.zeros(xt.shape[1]+1), jac=True, method="L-BFGS-B", options=opts)
    if not result.success and np.max(np.abs(result.jac)) >= 1e-5:
        result = minimize(objective, result.x, jac=True, method="L-BFGS-B", options=opts | {"maxiter":1200})
    grad = float(np.max(np.abs(result.jac)))
    if not (result.success or grad < 1e-5):
        raise RuntimeError(f"LR optimizer did not converge: loss={result.fun}, gradient={grad}")
    return result.x[:-1], float(result.x[-1]), {"梯度最大绝对值":grad, "迭代":int(result.nit)}


def score(params, x):
    return expit(x@params[0] + params[1])
