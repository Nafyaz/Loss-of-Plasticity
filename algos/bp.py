from collections.abc import Callable

import equinox as eqx
import jax
import optax


class Backprop:
    net: eqx.Module
    opt: optax.GradientTransformation
    opt_state: optax.OptState
    loss_fn: Callable

    def __init__(
        self,
        net: eqx.Module,
        step_size: float = 0.001,
        loss_name: str = "mse",
        opt_name: str = "sgd",
        beta_1: float = 0.9,
        beta_2: float = 0.999,
        weight_decay: float = 0.0,
        momentum: float = 0,
    ):
        self.net = net

        if opt_name == "sgd":
            self.opt = optax.sgd(learning_rate=step_size, momentum=momentum)
        elif opt_name == "adam":
            self.opt = optax.adam(learning_rate=step_size, b1=beta_1, b2=beta_2)
        elif opt_name == "adamW":
            self.opt = optax.adamw(
                learning_rate=step_size, b1=beta_1, b2=beta_2, weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {opt_name}")

        self.opt_state = self.opt.init(eqx.filter(self.net, eqx.is_array))

        if loss_name == "mse":
            self.loss_fn = lambda predictions, targets: optax.squared_error(
                predictions, targets
            ).mean()
        elif loss_name == "nll":
            self.loss_fn = lambda predictions, targets: optax.softmax_cross_entropy(
                predictions, targets
            ).mean()
        else:
            raise ValueError(f"Unknown loss function: {loss_name}")

    def learn(self, x, target):
        pred = jax.vmap(self.net)(x)
        loss = self.loss_fn(pred, target)

        grads = eqx.filter_grad(self.loss_fn)(
            self.net,
        )

        updates, self.opt_state = self.opt.update(grads, self.opt_state, self.net)
        self.net = eqx.apply_updates(self.net, updates)
