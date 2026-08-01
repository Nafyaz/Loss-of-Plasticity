import optax


class Backprop:
    def __init__(
        self, net, lr=0.001, loss="mse", opt="adam", weight_decay=0.0, momentum=0
    ):
        if opt == "sgd":
            self.opt = optax.sgd(lr)
